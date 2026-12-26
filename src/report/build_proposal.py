"""build_proposal.py

Convert deliverables/proposal/BME1323_Pilot_Proposal_{EN,ZH}.md into
standard white-background academic HTML (10.5 pt body, KaTeX math) and
<=4-page A4 PDFs via headless Chrome, then verify page counts with PyMuPDF.
"""

from __future__ import annotations

import html
import os
import shutil
import re
import subprocess
import sys
from pathlib import Path

import fitz

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
PROP_DIR = ROOT / "deliverables" / "proposal"
CHROME = os.environ.get("CHROME_PATH") or shutil.which("chrome") or shutil.which("google-chrome")

CSS = """
@page {
  size: A4;
  margin: 11mm 13mm 11mm 13mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.43;
  color: #111827;
  background: #ffffff;
  margin: 0;
  padding: 0;
}
.container {
  max-width: 800px;
  margin: 0 auto;
  background: #ffffff;
}
@media screen {
  .container {
    margin: 22px auto;
    padding: 20px 28px;
  }
}
h1.doc-title {
  font-size: 14.5pt;
  line-height: 1.28;
  color: #0f172a;
  margin: 0 0 4px 0;
  border-bottom: 1.8px solid #0072b2;
  padding-bottom: 5px;
}
.meta-line {
  font-size: 9.0pt;
  color: #475569;
  margin: 0 0 8px 0;
}
h2 {
  font-size: 11.6pt;
  color: #0f172a;
  margin: 10px 0 4px 0;
  border-left: 3.5px solid #0072b2;
  padding-left: 7px;
  break-after: avoid;
}
p {
  margin: 0 0 5px 0;
  text-align: justify;
}
ul, ol {
  margin: 3px 0 5.5px 0;
  padding-left: 18px;
}
li {
  margin: 2px 0;
}
hr {
  border: none;
  border-top: 1px solid #cbd5e1;
  margin: 6px 0;
}
.math-block {
  margin: 4px 0 5px 0;
  text-align: center;
  break-inside: avoid;
}
.katex { font-size: 0.96em; }
.table-caption {
  font-size: 9.2pt;
  font-weight: 600;
  color: #0f172a;
  margin: 6px 0 2.5px 0;
  text-align: left;
  break-after: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 0 0 7px 0;
  font-size: 8.6pt;
  line-height: 1.30;
  border-top: 1.5px solid #1e293b;
  border-bottom: 1.5px solid #1e293b;
  break-inside: avoid;
}
th, td {
  border-bottom: 1px solid #e2e8f0;
  padding: 3.8px 6px;
  text-align: left;
}
th {
  background: #f8fafc;
  color: #0f172a;
  font-weight: 600;
  border-bottom: 1.2px solid #475569;
}
figure.prop-fig {
  margin: 5px 0 6px 0;
  padding: 2px 0;
  background: #ffffff;
  text-align: center;
  break-inside: avoid;
}
figure.prop-fig img {
  max-width: 96%;
  max-height: 46mm;
  width: auto;
  height: auto;
  display: block;
  margin: 0 auto 3px auto;
}
figure.prop-fig figcaption {
  font-size: 8.5pt;
  line-height: 1.34;
  color: #334155;
  text-align: left;
  padding: 0 2px;
}
.refs {
  font-size: 8.5pt;
  line-height: 1.34;
  color: #334155;
  margin-top: 6px;
}
"""

KATEX_HEAD = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});"></script>
"""


def format_inline(text: str) -> str:
    math_tokens: list[str] = []

    def _save_math(m):
        math_tokens.append(html.escape(m.group(0), quote=False))
        return f"\x00MATH{len(math_tokens) - 1}\x00"

    protected = re.sub(r"\$\$[^$]+\$\$|\$[^$\n]+\$", _save_math, text)
    escaped = html.escape(protected, quote=False)

    code_tokens: list[str] = []

    def _save_code(m):
        code_tokens.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    escaped = re.sub(r"`([^`]+)`", _save_code, escaped)
    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    for i, tok in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00CODE{i}\x00", tok)
    for i, tok in enumerate(math_tokens):
        escaped = escaped.replace(f"\x00MATH{i}\x00", tok)
    return escaped


def is_table_sep(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and bool(re.match(r"^\|[\s:\-|]+\|$", s))


def parse_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def md_to_html_body(md_text: str) -> tuple[str, str]:
    lines = md_text.splitlines()
    out: list[str] = []
    title = "BME1323 Proposal"
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s in ("---", "***", "___"):
            out.append("<hr>")
            i += 1
            continue
        hm = re.match(r"^(#{1,3})\s+(.+)$", s)
        if hm:
            lvl = len(hm.group(1))
            txt = hm.group(2).strip()
            if lvl == 1:
                title = txt
                out.append(f'<h1 class="doc-title">{format_inline(txt)}</h1>')
            else:
                out.append(f"<h{lvl}>{format_inline(txt)}</h{lvl}>")
            i += 1
            continue

        if s.startswith("$$"):
            if s.endswith("$$") and len(s) > 4:
                out.append(f'<div class="math-block">{html.escape(s, quote=False)}</div>')
                i += 1
                continue
            math_lines = [s]
            i += 1
            while i < n:
                math_lines.append(lines[i].strip())
                if lines[i].strip().endswith("$$"):
                    i += 1
                    break
                i += 1
            out.append(f'<div class="math-block">{html.escape(" ".join(math_lines), quote=False)}</div>')
            continue

        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if im:
            alt = html.escape(im.group(1).strip())
            src = html.escape(im.group(2).strip())
            caption = im.group(1).strip()
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n:
                nxt = lines[j].strip()
                cm = re.match(r"^\*(.+)\*$", nxt)
                if cm and not nxt.startswith("**"):
                    caption = cm.group(1).strip()
                    i = j
            out.append(
                f'<figure class="prop-fig">'
                f'<img src="{src}" alt="{alt}">'
                f'<figcaption>{format_inline(caption)}</figcaption>'
                f"</figure>"
            )
            i += 1
            continue

        if s.startswith("|") and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = parse_row(lines[i])
            sep_cells = parse_row(lines[i + 1])
            aligns = []
            for sc in sep_cells:
                if sc.endswith(":") and sc.startswith(":"):
                    aligns.append("center")
                elif sc.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(parse_row(lines[i]))
                i += 1
            tbl = ["<table><thead><tr>"] + [
                f'<th style="text-align:{aligns[k] if k < len(aligns) else "left"}">{format_inline(h)}</th>'
                for k, h in enumerate(headers)
            ] + ["</tr></thead><tbody>"]
            for r in rows:
                tbl.append(
                    "<tr>"
                    + "".join(
                        f'<td style="text-align:{aligns[k] if k < len(aligns) else "left"}">{format_inline(r[k] if k < len(r) else "")}</td>'
                        for k in range(len(headers))
                    )
                    + "</tr>"
                )
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            out.append("<ol>" + "".join(f"<li>{format_inline(it)}</li>" for it in items) + "</ol>")
            continue

        if re.match(r"^[-*]\s+", s):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            out.append("<ul>" + "".join(f"<li>{format_inline(it)}</li>" for it in items) + "</ul>")
            continue

        para = [s]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt in ("---", "***", "___")
                or nxt.startswith("$$")
                or re.match(r"^(#{1,3})\s+", nxt)
                or re.match(r"^!\[", nxt)
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or (nxt.startswith("|") and i + 1 < n and is_table_sep(lines[i + 1]))
            ):
                break
            para.append(nxt)
            i += 1
        joined = " ".join(para)
        cls = ""
        if joined.startswith("**Author:**") or joined.startswith("**作者**"):
            cls = ' class="meta-line"'
        elif re.match(r"^\*\*(Table \d+|表 \d+)", joined):
            cls = ' class="table-caption"'
        elif joined.startswith("**References") or joined.startswith("**参考文献"):
            cls = ' class="refs"'
        out.append(f"<p{cls}>{format_inline(joined)}</p>")
    return title, "\n".join(out)


def render_one(md_name: str, scratch_dir: Path | None = None) -> int:
    md_path = PROP_DIR / md_name
    stem = md_path.stem
    html_path = PROP_DIR / f"{stem}.html"
    pdf_path = PROP_DIR / f"{stem}.pdf"

    md_text = md_path.read_text(encoding="utf-8")
    title, body = md_to_html_body(md_text)
    doc = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>{KATEX_HEAD}<style>{CSS}</style></head>"
        f"<body><div class='container'>{body}</div></body></html>"
    )
    html_path.write_text(doc, encoding="utf-8")

    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--virtual-time-budget=5000",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome failed for {stem}: {res.stderr}")

    pdf_doc = fitz.open(pdf_path)
    pages = len(pdf_doc)
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"Built {pdf_path.relative_to(ROOT)}: {pages} page(s), {size_kb:.1f} KB")
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        for old in scratch_dir.glob(f"{stem}_p*.png"):
            old.unlink()
        for pno in range(pages):
            pix = pdf_doc[pno].get_pixmap(dpi=150)
            out_png = scratch_dir / f"{stem}_p{pno + 1}.png"
            pix.save(str(out_png))
    pdf_doc.close()
    return pages


def main() -> int:
    if not CHROME or not Path(CHROME).is_file():
        raise FileNotFoundError("Set CHROME_PATH to the Chrome executable.")
    scratch = ROOT / "cache" / "proposal_pages"
    en_pages = render_one("BME1323_Pilot_Proposal_EN.md", scratch)
    zh_pages = render_one("BME1323_Pilot_Proposal_ZH.md", scratch)
    assert en_pages <= 4 and zh_pages <= 4, f"Exceeded 4-page limit: EN={en_pages}, ZH={zh_pages}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
