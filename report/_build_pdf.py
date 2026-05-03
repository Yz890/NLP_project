"""One-shot script to convert project_report.md -> project_report.pdf."""
from pathlib import Path

from markdown_pdf import MarkdownPdf, Section

HERE = Path(__file__).resolve().parent
md_path = HERE / "project_report.md"
pdf_path = HERE / "project_report.pdf"

md_text = md_path.read_text(encoding="utf-8")

CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 11pt; line-height: 1.4; }
h1 { font-size: 18pt; margin-top: 1.2em; }
h2 { font-size: 14pt; margin-top: 1.1em; border-bottom: 1px solid #ccc; padding-bottom: 4px; }
h3 { font-size: 12pt; margin-top: 1.0em; }
table { border-collapse: collapse; margin: 0.6em 0; }
th, td { border: 1px solid #999; padding: 4px 8px; }
th { background: #eee; }
code, pre { font-family: 'Consolas', monospace; font-size: 10pt; background: #f4f4f4; }
pre { padding: 8px; border: 1px solid #ddd; }
"""

pdf = MarkdownPdf(toc_level=2)
pdf.add_section(Section(md_text), user_css=CSS)
pdf.meta["title"] = "BIM432 NLP Project — AI vs Human Text Detection"
pdf.meta["author"] = "Yahya SHALABI, Imad ALSHEIKH BAKRI, Abdurakhman Kaıbalıev"
pdf.save(str(pdf_path))
print(f"saved {pdf_path}")
