import os
import csv
import json
import time
import requests
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import List, Dict, Any
from fpdf import FPDF
import feedparser

import torch
from transformers import pipeline

# =================== CONFIG ===================
LOGFILE = "6g_local_log.txt"
OUT_DIR = "reports"
os.makedirs(OUT_DIR, exist_ok=True)

# Put a Unicode TTF font (e.g., DejaVuSans.ttf) next to the script
FONT_PATH = "DejaVuSans.ttf"

# 6G-related keywords for searching
KEYWORDS = [
    "6G",
    "Beyond 5G",
    "Terahertz communication",
    "THz communication",
    "6G networks",
    "cell-free massive MIMO",
    "reconfigurable intelligent surface",
    "integrated sensing and communication",
    "semantic communication",
]

# --- arXiv (summarize locally) ---
MAX_RESULTS_PER_TOPIC = 5
SUMMARIZE_TOP_N = 3   # summarize top N arXiv per topic

# --- Crossref IEEE (list-only; free) ---
IEEE_ROWS_PER_TOPIC = 5    # how many IEEE items via Crossref per keyword

# --- 3GPP News RSS (list-only; free) ---
THREEGPP_RSS = "https://www.3gpp.org/news-events/rss.xml"
THREEGPP_MAX_ITEMS = 10    # global cap after keyword-filtering

# Output filenames
STAMP = datetime.now().strftime("%Y_%m_%d")
PDF_FILENAME = f"6G_Research_Report_{STAMP}.pdf"
CSV_FILENAME = f"6G_Research_Report_{STAMP}.csv"
JSON_FILENAME = f"6G_Research_Report_{STAMP}.json"

# Summarizer models
SUMMARIZER_MODEL_PRIMARY = "facebook/bart-large-cnn"
SUMMARIZER_MODEL_FALLBACK = "sshleifer/distilbart-cnn-12-6"

# Longer summaries
SUM_MAX_LEN_LONG = 220
SUM_MIN_LEN_LONG = 110

# Chunking / safety
MAX_ABSTRACT_CHARS = 6000
CHUNK_CHAR_LIMIT = 1800
SLEEP_BETWEEN_ITEMS = 0.0

INCLUDE_ABSTRACT_IN_PDF = False

# =================== LOGGING ===================
def log(msg: str) -> None:
    ts = datetime.now().isoformat(sep=" ", timespec="seconds")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# =================== HELPERS ===================
def _ascii_safe(s: str) -> str:
    return (s or "").replace("•", "-").replace("—", "-").replace("–", "-")

def dedupe(items: List[Dict[str, Any]], keys: List[str]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for it in items:
        key = tuple((it.get(k, "") or "").strip().lower() for k in keys)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out

# =================== ARXIV ===================
def fetch_arxiv_xml(keyword: str, max_results: int = 3) -> str:
    base = "http://export.arxiv.org/api/query"
    query = f"all:{keyword}"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    try:
        r = requests.get(base, params=params, timeout=20)
        r.raise_for_status()
        return r.text
    except Exception as e:
        log(f"ERROR fetching arXiv for '{keyword}': {e}")
        return ""

def parse_arxiv_xml(xml_text: str) -> List[Dict[str, Any]]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results = []
    try:
        root = ET.fromstring(xml_text)
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip().replace("\n", " ")
            abstract = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip().replace("\n", " ")
            if len(abstract) > MAX_ABSTRACT_CHARS:
                abstract = abstract[:MAX_ABSTRACT_CHARS] + " ... [truncated]"
            link = ""
            for l in entry.findall("atom:link", ns):
                if l.attrib.get("type") == "text/html":
                    link = l.attrib.get("href") or ""
                    break
            authors = []
            for a in entry.findall("atom:author", ns):
                name = a.findtext("atom:name", default="", namespaces=ns)
                if name:
                    authors.append(name.strip())
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
            results.append({
                "source": "arxiv",
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "link": link,
                "published": published
            })
    except Exception as e:
        log(f"ERROR parsing arXiv XML: {e}\n{traceback.format_exc()}")
    return results

# =================== SUMMARIZER (LOCAL) ===================
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1
    try:
        log(f"Loading summarizer: {SUMMARIZER_MODEL_PRIMARY}")
        return pipeline("summarization", model=SUMMARIZER_MODEL_PRIMARY, device=device)
    except Exception as e1:
        log(f"WARNING primary summarizer failed: {e1}")
        try:
            log(f"Loading fallback summarizer: {SUMMARIZER_MODEL_FALLBACK}")
            return pipeline("summarization", model=SUMMARIZER_MODEL_FALLBACK, device=device)
        except Exception as e2:
            log(f"ERROR loading summarizer models: {e2}")
            raise

def _dyn_lengths(char_len: int, min_len=80, max_len=220):
    est_tokens = max(20, int(char_len / 4))
    dyn_max = min(max_len, max(min_len + 10, int(est_tokens * 0.9)))
    dyn_min = min(dyn_max - 10, max(50, int(dyn_max * 0.55)))
    return dyn_min, dyn_max

def chunk_text(text: str, max_chars: int = CHUNK_CHAR_LIMIT) -> List[str]:
    t = (text or "").strip()
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]
    chunks, start = [], 0
    while start < len(t):
        end = min(start + max_chars, len(t))
        cut = t.rfind(". ", start, end)
        if cut == -1 or (cut - start) < int(max_chars * 0.5):
            cut = end
        chunks.append(t[start:cut].strip())
        start = cut + 1
    return chunks

def summarize_long(summarizer, text: str) -> str:
    try:
        if not text:
            return "[No abstract provided]"
        parts = []
        for ch in chunk_text(text):
            mn, mx = _dyn_lengths(len(ch), min_len=SUM_MIN_LEN_LONG, max_len=SUM_MAX_LEN_LONG)
            out = summarizer(ch, max_length=mx, min_length=mn, do_sample=False)
            parts.append(out[0]["summary_text"])
        merged = " ".join(parts) if len(parts) > 1 else parts[0]
        mn2, mx2 = _dyn_lengths(len(merged), min_len=SUM_MIN_LEN_LONG, max_len=SUM_MAX_LEN_LONG)
        out2 = summarizer(merged, max_length=mx2, min_length=mn2, do_sample=False)
        return out2[0]["summary_text"]
    except Exception as e:
        log(f"ERROR summarizing: {e}\n{traceback.format_exc()}")
        return "[Summary error]"

# =================== IEEE via CROSSREF (FREE) ===================
def fetch_ieee_via_crossref(keyword: str, rows: int = 5) -> List[Dict[str, Any]]:
    """
    Use Crossref free REST API to search for recent IEEE items.
    We return title/authors/venue/subjects/URL. No abstracts (often not provided).
    """
    url = "https://api.crossref.org/works"
    params = {
        "query": keyword,
        "rows": rows,
        "select": "title,author,container-title,URL,subject,published-print,published-online,publisher",
        "sort": "published",
        "order": "desc"
    }
    try:
        r = requests.get(url, params=params, timeout=20, headers={"User-Agent":"6g-local-report/1.0"})
        r.raise_for_status()
        items = r.json().get("message", {}).get("items", [])
        out = []
        for it in items:
            # keep only IEEE publisher items
            publisher = (it.get("publisher") or "").lower()
            if "ieee" not in publisher:
                continue
            title = (it.get("title") or [""])[0]
            authors = []
            for a in it.get("author", []) or []:
                name = " ".join([str(a.get("given","")).strip(), str(a.get("family","")).strip()]).strip()
                if name:
                    authors.append(name)
            venue = (it.get("container-title") or [""])[0]
            subjects = ", ".join(it.get("subject") or [])
            url_item = it.get("URL") or ""
            published = ""
            if it.get("published-print", {}).get("date-parts"):
                y = it["published-print"]["date-parts"][0]
                published = "-".join(str(x) for x in y)
            elif it.get("published-online", {}).get("date-parts"):
                y = it["published-online"]["date-parts"][0]
                published = "-".join(str(x) for x in y)

            out.append({
                "source": "ieee-crossref",
                "title": title,
                "authors": authors,
                "venue": venue,
                "subjects": subjects,
                "link": url_item,
                "published": published
            })
        return out
    except Exception as e:
        log(f"ERROR Crossref IEEE for '{keyword}': {e}")
        return []

# =================== 3GPP NEWS RSS (FREE) ===================
def fetch_3gpp_news_filtered(keywords: List[str], rss_url: str, max_items: int) -> List[Dict[str, Any]]:
    """
    Pull 3GPP news RSS and keep entries whose title or summary contains any keyword.
    """
    out = []
    try:
        feed = feedparser.parse(rss_url)
        entries = feed.entries or []
        for e in entries:
            title = (e.get("title") or "").strip()
            summary = (e.get("summary") or e.get("description") or "").strip()
            link = (e.get("link") or "").strip()
            published = (e.get("published") or e.get("updated") or "").strip()
            blob = f"{title}\n{summary}".lower()
            if any(kw.lower() in blob for kw in keywords):
                out.append({
                    "source": "3gpp",
                    "title": title,
                    "link": link,
                    "published": published
                })
            if len(out) >= max_items:
                break
    except Exception as e:
        log(f"ERROR fetching 3GPP RSS: {e}")
    return out

# =================== PDF ===================
def build_pdf(all_sections: Dict[str, Any], out_path: str) -> None:
    """
    all_sections = {
      "arxiv": {topic: [papers...]},
      "ieee":  {topic: [items...]},
      "3gpp":  [items...]
    }
    """
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Font setup
        if os.path.exists(FONT_PATH):
            pdf.add_font("DejaVu", "", FONT_PATH, uni=True)
            pdf.add_font("DejaVu", "B", FONT_PATH, uni=True)
            heading_font = ("DejaVu", "B")
            text_font = ("DejaVu", "")
        else:
            log(f"WARNING: {FONT_PATH} not found. Falling back to core fonts (limited charset).")
            heading_font = ("Arial", "B")
            text_font = ("Arial", "")

        # Header
        pdf.set_font(*heading_font, size=16)
        pdf.cell(0, 10, _ascii_safe("6G Research Weekly Report"), ln=True, align="C")
        pdf.ln(6)

        pdf.set_font(*text_font, size=10)
        pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.ln(8)

        # ========= arXiv section (with summaries) =========
        pdf.set_font(*heading_font, size=14)
        pdf.cell(0, 8, _ascii_safe("arXiv (with extended local summaries)"), ln=True)
        pdf.ln(2)

        for topic, papers in all_sections.get("arxiv", {}).items():
            if not papers:
                continue
            pdf.set_font(*heading_font, size=12)
            pdf.multi_cell(0, 6, _ascii_safe(f"Topic: {topic}"))
            pdf.ln(1)

            pdf.set_font(*text_font, size=10)
            pdf.multi_cell(0, 6, _ascii_safe("Recent Articles (title - authors):"))
            for i, p in enumerate(papers, start=1):
                authors = ", ".join(p.get("authors", [])) or "Unknown"
                pdf.multi_cell(0, 6, _ascii_safe(f"{i}. {p.get('title','(no title)')} - {authors}"))
            pdf.ln(4)

            top_n = min(len(papers), SUMMARIZE_TOP_N)
            if top_n > 0:
                pdf.set_font(*heading_font, size=11)
                pdf.multi_cell(0, 6, _ascii_safe(f"Extended Summaries (top {top_n}):"))
                pdf.ln(1)

            for i, p in enumerate(papers[:top_n], start=1):
                pdf.set_font(*heading_font, size=11)
                pdf.multi_cell(0, 6, _ascii_safe(f"{i}. {p.get('title','(no title)')}"))
                pdf.set_font("DejaVu" if heading_font[0]=="DejaVu" else "Arial", "", 9)
                link_line = f"Link: {p.get('link','')}"
                if p.get("published"):
                    link_line += f" | Published: {p['published']}"
                pdf.multi_cell(0, 6, _ascii_safe(link_line))
                pdf.ln(1)

                if INCLUDE_ABSTRACT_IN_PDF:
                    pdf.set_font(*heading_font, size=10)
                    pdf.multi_cell(0, 6, _ascii_safe("Abstract:"))
                    pdf.set_font(*text_font, size=9)
                    pdf.multi_cell(0, 6, _ascii_safe(p.get("abstract", "[No abstract]")))
                    pdf.ln(1)

                pdf.set_font(*heading_font, size=10)
                pdf.multi_cell(0, 6, _ascii_safe("Extended Summary:"))
                pdf.set_font(*text_font, size=9)
                pdf.multi_cell(0, 6, _ascii_safe(p.get("summary_en", "[No summary]")))
                pdf.ln(8)

            pdf.ln(4)

        # ========= IEEE (Crossref list-only) =========
        pdf.set_font(*heading_font, size=14)
        pdf.cell(0, 8, _ascii_safe("IEEE (via Crossref, list-only)"), ln=True)
        pdf.ln(2)

        for topic, items in all_sections.get("ieee", {}).items():
            if not items:
                continue
            pdf.set_font(*heading_font, size=12)
            pdf.multi_cell(0, 6, _ascii_safe(f"Topic: {topic}"))
            pdf.set_font(*text_font, size=10)
            for i, it in enumerate(items, start=1):
                authors = ", ".join(it.get("authors", [])) or "Unknown"
                venue = it.get("venue", "")
                subjects = it.get("subjects", "")
                line1 = f"{i}. {it.get('title','(no title)')}"
                line2 = f"   Authors: {authors}"
                line3 = f"   Venue: {venue} | Subjects: {subjects}"
                line4 = f"   Link: {it.get('link','')} | Published: {it.get('published','')}"
                pdf.multi_cell(0, 6, _ascii_safe(line1))
                pdf.multi_cell(0, 6, _ascii_safe(line2))
                pdf.multi_cell(0, 6, _ascii_safe(line3))
                pdf.multi_cell(0, 6, _ascii_safe(line4))
                pdf.ln(1)
            pdf.ln(4)

        # ========= 3GPP News (list-only) =========
        pdf.set_font(*heading_font, size=14)
        pdf.cell(0, 8, _ascii_safe("3GPP News (filtered by keywords)"), ln=True)
        pdf.ln(2)

        pdf.set_font(*text_font, size=10)
        for i, it in enumerate(all_sections.get("3gpp", []), start=1):
            line1 = f"{i}. {it.get('title','(no title)')}"
            line2 = f"   Link: {it.get('link','')} | Published: {it.get('published','')}"
            pdf.multi_cell(0, 6, _ascii_safe(line1))
            pdf.multi_cell(0, 6, _ascii_safe(line2))
            pdf.ln(1)

        pdf.output(out_path)
        log(f"PDF saved: {out_path}")
    except Exception as e:
        log(f"ERROR building PDF: {e}\n{traceback.format_exc()}")

# =================== CSV / JSON ===================
def save_csv(all_sections: Dict[str, Any], out_path: str) -> None:
    try:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source","topic","title","authors","venue","subjects","link","published","summary"])
            # arXiv
            for topic, papers in all_sections.get("arxiv", {}).items():
                for p in papers:
                    w.writerow(["arxiv", topic, p.get("title",""),
                                "; ".join(p.get("authors",[])),
                                "", "", p.get("link",""),
                                p.get("published",""), p.get("summary_en","")])
            # IEEE
            for topic, items in all_sections.get("ieee", {}).items():
                for it in items:
                    w.writerow(["ieee", topic, it.get("title",""),
                                "; ".join(it.get("authors",[])),
                                it.get("venue",""), it.get("subjects",""),
                                it.get("link",""), it.get("published",""), ""])
            # 3GPP
            for it in all_sections.get("3gpp", []):
                w.writerow(["3gpp", "", it.get("title",""), "", "", "", it.get("link",""), it.get("published",""), ""])
        log(f"CSV saved: {out_path}")
    except Exception as e:
        log(f"ERROR saving CSV: {e}\n{traceback.format_exc()}")

def save_json(all_sections: Dict[str, Any], out_path: str) -> None:
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_sections, f, ensure_ascii=False, indent=2)
        log(f"JSON saved: {out_path}")
    except Exception as e:
        log(f"ERROR saving JSON: {e}\n{traceback.format_exc()}")

# =================== MAIN ===================
def main() -> None:
    log("===== START (Local Summaries + IEEE/3GPP list-only) =====")
    # Load summarizer once (for arXiv only)
    summarizer = load_summarizer()

    # ---- arXiv by topic ----
    arxiv_sections: Dict[str, List[Dict[str, Any]]] = {}
    for kw in KEYWORDS:
        log(f"arXiv query: {kw}")
        xml = fetch_arxiv_xml(kw, max_results=MAX_RESULTS_PER_TOPIC)
        if not xml:
            continue
        papers = parse_arxiv_xml(xml)
        if not papers:
            continue

        # summarize top N
        for i, p in enumerate(papers[:SUMMARIZE_TOP_N], start=1):
            log(f"Summarize [{kw}] #{i}: {p['title']}")
            p["summary_en"] = summarize_long(summarizer, p.get("abstract", ""))
            time.sleep(SLEEP_BETWEEN_ITEMS)

        arxiv_sections[kw] = papers

    # ---- IEEE via Crossref by topic (list-only) ----
    ieee_sections: Dict[str, List[Dict[str, Any]]] = {}
    for kw in KEYWORDS:
        log(f"IEEE (Crossref) query: {kw}")
        ieee_items = fetch_ieee_via_crossref(kw, rows=IEEE_ROWS_PER_TOPIC)
        # Deduplicate within topic by (title, link)
        ieee_items = dedupe(ieee_items, keys=["title","link"])
        ieee_sections[kw] = ieee_items

    # ---- 3GPP News RSS (filtered) ----
    log("3GPP RSS: filtering by keywords")
    gpp_items = fetch_3gpp_news_filtered(KEYWORDS, THREEGPP_RSS, THREEGPP_MAX_ITEMS)

    # Build output structures
    all_sections = {
        "arxiv": arxiv_sections,
        "ieee": ieee_sections,
        "3gpp": gpp_items
    }

    if not any([arxiv_sections, ieee_sections, gpp_items]):
        log("No data collected. Exiting.")
        return

    # Outputs
    pdf_path = os.path.join(OUT_DIR, PDF_FILENAME)
    csv_path = os.path.join(OUT_DIR, CSV_FILENAME)
    json_path = os.path.join(OUT_DIR, JSON_FILENAME)

    build_pdf(all_sections, pdf_path)
    save_csv(all_sections, csv_path)
    save_json(all_sections, json_path)
    log("===== DONE =====")

if __name__ == "__main__":
    main()
