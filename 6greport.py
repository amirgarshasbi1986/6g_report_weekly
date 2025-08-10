import os
import time
import requests
import xml.etree.ElementTree as ET
from fpdf import FPDF
from datetime import datetime
from dotenv import load_dotenv
import openai
import traceback
from openai import OpenAI

# Load OpenAI key from environment or .env
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    print("ERROR: Set OPENAI_API_KEY in environment or .env")
    exit(1)

openai.api_key = OPENAI_API_KEY
client = OpenAI()

LOGFILE = "6g_arxiv_log.txt"
PDF_DIR = "reports"
os.makedirs(PDF_DIR, exist_ok=True)

# Keywords for 6G topics - you can add more
KEYWORDS = [
    "6G",
    "Beyond 5G",
    "Terahertz communication",
    "THz communication",
    "6G networks",
    "6G wireless",
    "6G MIMO",
    "6G AI",
    "6G machine learning",
]

MAX_RESULTS_PER_TOPIC = 3  # fetch 3 newest per keyword
SUMMARIZE_TOP_N = 2        # summarize first 2 per topic

PDF_FILENAME_TEMPLATE = "6G_Research_Report_{date}.pdf"

def log(msg):
    ts = datetime.now().isoformat(sep=" ", timespec="seconds")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def fetch_arxiv_papers(keyword, max_results=3):
    """Fetch newest arXiv papers for a keyword"""
    base_url = "http://export.arxiv.org/api/query"
    query = f"all:{keyword}"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending"
    }
    try:
        response = requests.get(base_url, params=params, timeout=15)
        response.raise_for_status()
        return response.text
    except Exception as e:
        log(f"ERROR fetching arXiv for keyword '{keyword}': {e}")
        return ""

def parse_arxiv_response(xml_text):
    """Parse arXiv API XML response, return list of dicts with title, authors, abstract, link"""
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    papers = []
    try:
        root = ET.fromstring(xml_text)
        for entry in root.findall('atom:entry', ns):
            title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
            abstract = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
            link = None
            for link_elem in entry.findall('atom:link', ns):
                if link_elem.attrib.get('type') == 'text/html':
                    link = link_elem.attrib.get('href')
                    break
            authors = [author.find('atom:name', ns).text.strip() for author in entry.findall('atom:author', ns)]
            papers.append({
                "title": title,
                "abstract": abstract,
                "link": link or "",
                "authors": authors
            })
    except Exception as e:
        log(f"ERROR parsing arXiv XML: {e}\n{traceback.format_exc()}")
    return papers

def summarize_text(text):
    try:
        prompt = (
            "You are a helpful technical assistant. Summarize the following research abstract into a concise paragraph focusing on main idea and contribution:\n\n"
            f"{text}\n\nSummary:"
        )
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        log(f"ERROR summarizing text: {e}")
        return "[Summary error]"

def translate_to_persian(text):
    try:
        prompt = (
            "Translate the following technical English text to Persian, keeping technical terms clear:\n\n"
            f"{text}\n\nTranslation:"
        )
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        log(f"ERROR translating text: {e}")
        return "[Translation error]"

def create_pdf_report(data, out_path):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "6G Research Weekly Report", ln=True, align="C")
    pdf.ln(8)
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 8, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(10)

    for topic, papers in data.items():
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, f"Topic: {topic}", ln=True)
        pdf.ln(2)
        pdf.set_font("Arial", "I", 11)
        pdf.cell(0, 8, "Recent Articles (title and authors):", ln=True)
        pdf.ln(2)

        # List all article titles and authors only
        pdf.set_font("Arial", size=10)
        for i, paper in enumerate(papers):
            authors_str = ", ".join(paper["authors"])
            pdf.multi_cell(0, 6, f"{i+1}. {paper['title']} - {authors_str}")
        pdf.ln(8)

        # Summaries section for first N papers
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, f"Summaries for top {min(len(papers), 2)} articles:", ln=True)
        pdf.ln(4)

        for i, paper in enumerate(papers[:2]):
            pdf.set_font("Arial", "B", 11)
            pdf.multi_cell(0, 7, f"{i+1}. {paper['title']}")
            pdf.set_font("Arial", "I", 10)
            pdf.cell(0, 6, f"Link: {paper['link']}", ln=True)
            pdf.ln(1)
            pdf.set_font("Arial", size=10)
            pdf.multi_cell(0, 6, "Summary (English):")
            pdf.set_font("Arial", size=9)
            pdf.multi_cell(0, 6, paper.get("summary_en", "[No summary]"))
            pdf.ln(2)
            pdf.set_font("Arial", size=10)
            pdf.multi_cell(0, 6, "خلاصه (فارسی):")
            pdf.set_font("Arial", size=9)
            pdf.multi_cell(0, 6, paper.get("summary_fa", "[No translation]"))
            pdf.ln(10)

        pdf.ln(10)

    pdf.output(out_path)
    log(f"PDF report saved to: {out_path}")

def main():
    log("===== STARTING 6G RESEARCH REPORT GENERATION =====")

    report_data = {}

    for kw in KEYWORDS:
        log(f"Fetching papers for keyword: '{kw}'")
        xml_data = fetch_arxiv_papers(kw, max_results=MAX_RESULTS_PER_TOPIC)
        if not xml_data:
            log(f"No data returned for keyword: {kw}")
            continue

        papers = parse_arxiv_response(xml_data)
        if not papers:
            log(f"No papers parsed for keyword: {kw}")
            continue

        # Summarize + translate top N papers
        for i, paper in enumerate(papers[:SUMMARIZE_TOP_N]):
            log(f"Summarizing paper {i+1} for keyword '{kw}': {paper['title']}")
            paper["summary_en"] = summarize_text(paper["abstract"])
            time.sleep(0.5)
            paper["summary_fa"] = translate_to_persian(paper["summary_en"])
            time.sleep(0.5)

        report_data[kw] = papers

    if not report_data:
        log("No papers found for any keyword. Exiting.")
        return

    out_file = os.path.join(PDF_DIR, PDF_FILENAME_TEMPLATE.format(date=datetime.now().strftime("%Y_%m_%d")))
    create_pdf_report(report_data, out_file)
    log("===== REPORT GENERATION COMPLETE =====")

if __name__ == "__main__":
    main()
