import os
import csv
import json
import time
import requests
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime
from fpdf import FPDF
import torch
from transformers import pipeline

# ---------- CONFIG ----------
LOGFILE = "6g_local_log.txt"
OUT_DIR = "reports"
os.makedirs(OUT_DIR, exist_ok=True)

FONT_PATH = "DejaVuSans.ttf"  # download from https://dejavu-fonts.github.io/ and put next to script

KEYWORDS = [
    "6G",
    "Beyond 5G",
    "Terahertz communication",
    "THz communication",
    "6G networks",
    "cell-free massive MIMO",
    "reconfigurable intelligent surface",
    "integrated sensing and communication",
    "semantic communication"
]

MAX_RESULTS_PER_TOPIC = 5
SUMMARIZE_TOP_N = 3
SUM_MAX_LEN_LONG = 220
SUM_MIN_LEN_LONG = 110
MAX_ABSTRACT_CHARS = 6000
CHUNK_CHAR_LIMIT = 1800
SLEEP_BETWEEN_ITEMS = 0.0
INCLUDE_ABSTRACT_IN_PDF = False

STAMP = datetime.now().strftime("%Y_%m_%d")
PDF_FILENAME = f"6G_Research_Report_{STAMP}.pdf"
CSV_FILENAME = f"6G_Research_Report_{STAMP}.csv"
JSON_FILENAME = f"6G_Research_Report_{STAMP}.json"

# ---------- LOG ----------
def log(msg: str) -> None:
    ts = datetime.now().isoformat(sep=" ", timespec="seconds")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# ---------- FETCH ----------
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

def parse_arxiv_xml(xml_text: str):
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
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "link": link,
                "published": published
            })
    except Exception as e:
        log(f"ERROR parsing arXiv XML: {e}\n{traceback.format_exc()}")
    return results

# ---------- SUMMARIZER ----------
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1
    try:
        log("Loading summarizer model: facebook/bart-large-cnn")
        return pipeline("summarization", model="facebook/bart-large-cnn", device=device)
    except Exception as e1:
        log(f"WARNING primary summarizer failed: {e1}")
        log("Loading fallback summarizer: sshleifer/distilbart-cnn-12-6")
        return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=device)

def _dyn_lengths(char_len: int, min_len=80, max_len=220):
    est_tokens = max(20, int(char_len / 4))
    dyn_max = min(max_len, max(min_len + 10, int(est_tokens * 0.9)))
    dyn_min = min(dyn_max - 10, max(50, int(dyn_max * 0.55)))
    return dyn_min, dyn_max

def chunk_text(text: str, max_chars: int = CHUNK_CHAR_LIMIT):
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

# ---------- PDF ----------
def _ascii_safe(s: str) -> str:
    return (s or "").replace("•", "-").replace("—", "-").replace("–", "-")

def build_pdf(report_data: dict, out_path: str) -> None:
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        if os.path.exists(FONT_PATH):
            pdf.add_font("DejaVu", "", FONT_PATH, uni=True)
            pdf.add_font("DejaVu", "B", FONT_PATH, uni=True)
            pdf.set_font("DejaVu", "B", 16)
        else:
            pdf.set_font("Arial", "B", 16)

        pdf.cell(0, 10, _ascii_safe("6G Research Weekly Report (Local Summaries)"), ln=True, align="C")
        pdf.ln(6)

        if os.path.exists(FONT_PATH):
            pdf.set_font("DejaVu", "", 10)
        else:
            pdf.set_font("Arial", "", 10)
        pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.ln(8)

        for topic, papers in report_data.items():
            if not papers:
                continue
            if os.path.exists(FONT_PATH):
                pdf.set_font("DejaVu", "B", 14)
            else:
                pdf.set_font("Arial", "B", 14)
            pdf.multi_cell(0, 8, _ascii_safe(f"Topic: {topic}"))
            pdf.ln(2)

            if os.path.exists(FONT_PATH):
                pdf.set_font("DejaVu", "I", 11)
            else:
                pdf.set_font("Arial", "I", 11)
            pdf.multi_cell(0, 6, _ascii_safe("Recent Articles (title - authors):"))

            if os.path.exists(FONT_PATH):
                pdf.set_font("DejaVu", "", 10)
            else:
                pdf.set_font("Arial", "", 10)

            for i, p in enumerate(papers, start=1):
                authors = ", ".join(p.get("authors", [])) or "Unknown"
                pdf.multi_cell(0, 6, _ascii_safe(f"{i}. {p.get('title','(no title)')} - {authors}"))
            pdf.ln(6)

            top_n = min(len(papers), SUMMARIZE_TOP_N)
            if top_n > 0:
                if os.path.exists(FONT_PATH):
                    pdf.set_font("DejaVu", "B", 12)
                else:
                    pdf.set_font("Arial", "B", 12)
                pdf.multi_cell(0, 6, _ascii_safe(f"Extended Summaries (top {top_n}):"))
                pdf.ln(2)

            for i, p in enumerate(papers[:top_n], start=1):
                if os.path.exists(FONT_PATH):
                    pdf.set_font("DejaVu", "B", 11)
                else:
                    pdf.set_font("Arial", "B", 11)
                pdf.multi_cell(0, 6, _ascii_safe(f"{i}. {p.get('title','(no title)')}"))

                if os.path.exists(FONT_PATH):
                    pdf.set_font("DejaVu", "I", 10)
                else:
                    pdf.set_font("Arial", "I", 10)
                link_line = f"Link: {p.get('link','')}"
                if p.get("published"):
                    link_line += f" | Published: {p['published']}"
                pdf.multi_cell(0, 6, _ascii_safe(link_line))
                pdf.ln(1)

                if INCLUDE_ABSTRACT_IN_PDF:
                    if os.path.exists(FONT_PATH):
                        pdf.set_font("DejaVu", "B", 10)
                    else:
                        pdf.set_font("Arial", "B", 10)
                    pdf.multi_cell(0, 6, _ascii_safe("Abstract:"))
                    if os.path.exists(FONT_PATH):
                        pdf.set_font("DejaVu", "", 9)
                    else:
                        pdf.set_font("Arial", "", 9)
                    pdf.multi_cell(0, 6, _ascii_safe(p.get("abstract", "[No abstract]")))
                    pdf.ln(1)

                if os.path.exists(FONT_PATH):
                    pdf.set_font("DejaVu", "B", 10)
                else:
                    pdf.set_font("Arial", "B", 10)
                pdf.multi_cell(0, 6, _ascii_safe("Extended Summary:"))
                if os.path.exists(FONT_PATH):
                    pdf.set_font("DejaVu", "", 9)
                else:
                    pdf.set_font("Arial", "", 9)
                pdf.multi_cell(0, 6, _ascii_safe(p.get("summary_en", "[No summary]")))
                pdf.ln(10)
            pdf.ln(4)

        pdf.output(out_path)
        log(f"PDF saved: {out_path}")
    except Exception as e:
        log(f"ERROR building PDF: {e}\n{traceback.format_exc()}")

# ---------- SAVE ----------
def save_csv(report_data: dict, out_path: str) -> None:
    try:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["topic", "title", "authors", "link", "published", "summary"])
            for topic, papers in report_data.items():
                for p in papers:
                    w.writerow([
                        topic,
                        p.get("title", ""),
                        "; ".join(p.get("authors", [])),
                        p.get("link", ""),
                        p.get("published", ""),
                        p.get("summary_en", "")
                    ])
        log(f"CSV saved: {out_path}")
    except Exception as e:
        log(f"ERROR saving CSV: {e}\n{traceback.format_exc()}")

def save_json(report_data: dict, out_path: str) -> None:
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        log(f"JSON saved: {out_path}")
    except Exception as e:
        log(f"ERROR saving JSON: {e}\n{traceback.format_exc()}")

# ---------- MAIN ----------
def main() -> None:
    log("===== START (Local Summaries, PDF enabled) =====")
    summarizer = load_summarizer()
    report_data = {}

    for kw in KEYWORDS:
        log(f"Query arXiv: {kw}")
        xml = fetch_arxiv_xml(kw, max_results=MAX_RESULTS_PER_TOPIC)
        if not xml:
            continue
        papers = parse_arxiv_xml(xml)
        if not papers:
            continue
        for i, p in enumerate(papers[:SUMMARIZE_TOP_N], start=1):
            log(f"Summarize [{kw}] #{i}: {p['title']}")
            p["summary_en"] = summarize_long(summarizer, p.get("abstract", ""))
            time.sleep(SLEEP_BETWEEN_ITEMS)
        report_data[kw] = papers

    if not report_data:
        log("No data collected. Exiting.")
        return

    build_pdf(report_data, os.path.join(OUT_DIR, PDF_FILENAME))
    save_csv(report_data, os.path.join(OUT_DIR, CSV_FILENAME))
    save_json(report_data, os.path.join(OUT_DIR, JSON_FILENAME))
    log("===== DONE =====")

if __name__ == "__main__":
    main()
