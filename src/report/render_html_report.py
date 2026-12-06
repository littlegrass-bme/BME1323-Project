"""render_html_report.py

Convert reports/BME1323_项目研究报告.md into a standalone, browser-ready
HTML report (reports/BME1323_项目研究报告.html) with sticky TOC, clean
academic styling, responsive tables, and figure cards.

Images are referenced via relative paths (../outputs/report_figures/*.png)
to keep the HTML lightweight and Git-compliant (<5 MB).
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
MD_PATH = ROOT / "reports" / "BME1323_项目研究报告.md"
HTML_PATH = ROOT / "reports" / "BME1323_项目研究报告.html"


def format_inline(text: str) -> str:
    escaped = html.escape(text, quote=False)
    # Inline code first (protect content inside backticks)
    code_tokens: list[str] = []

    def _save_code(m):
        code_tokens.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    escaped = re.sub(r"`([^`]+)`", _save_code, escaped)
    # Links [label](url)
    escaped = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        escaped,
    )
    # Bold **...**
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    # Italic *...*
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    for i, tok in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00CODE{i}\x00", tok)
    return escaped


def is_table_sep(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and bool(re.match(r"^\|[\s:\-|]+\|$", s))


def parse_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def md_to_html(md_text: str) -> tuple[str, str, list[tuple[int, str, str]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    title = "BME1323 课程研究报告"
    sec_counter = 0

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            out.append("<hr>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            level = len(hm.group(1))
            raw_txt = hm.group(2).strip()
            if level == 1 and title == "BME1323 课程研究报告":
                title = raw_txt
                out.append(f'<h1 class="doc-title">{format_inline(raw_txt)}</h1>')
            else:
                sec_counter += 1
                sec_id = f"sec-{sec_counter}"
                if level in (2, 3):
                    toc.append((level, sec_id, raw_txt))
                out.append(f'<h{level} id="{sec_id}">{format_inline(raw_txt)}</h{level}>')
            i += 1
            continue

        # Image block ![alt](src)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im:
            alt = html.escape(im.group(1).strip())
            src = html.escape(im.group(2).strip())
            out.append(
                f'<figure class="report-fig">'
                f'<img src="{src}" alt="{alt}">'
                f'<figcaption>{format_inline(im.group(1).strip())}</figcaption>'
                f"</figure>"
            )
            i += 1
            continue

        # Blockquote (callout)
        if stripped.startswith(">"):
            bq_lines = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            inner = "<br>".join(format_inline(x) for x in bq_lines if x)
            out.append(f'<blockquote class="callout">{inner}</blockquote>')
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = parse_table_row(lines[i])
            sep_cells = parse_table_row(lines[i + 1])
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
                rows.append(parse_table_row(lines[i]))
                i += 1

            tbl = ['<div class="table-wrap"><table><thead><tr>']
            for idx, hcell in enumerate(headers):
                al = aligns[idx] if idx < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{format_inline(hcell)}</th>')
            tbl.append("</tr></thead><tbody>")
            for row in rows:
                tbl.append("<tr>")
                for idx in range(len(headers)):
                    val = row[idx] if idx < len(row) else ""
                    al = aligns[idx] if idx < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{format_inline(val)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            lis = "".join(f"<li>{format_inline(it)}</li>" for it in items)
            out.append(f"<ul>{lis}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            lis = "".join(f"<li>{format_inline(it)}</li>" for it in items)
            out.append(f"<ol>{lis}</ol>")
            continue

        # Paragraph
        para = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith(">")
                    or nxt.startswith("|") or nxt.startswith("![")
                    or nxt in ("---", "***", "___")
                    or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s+", nxt)):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{format_inline(' '.join(para))}</p>")

    return title, "\n".join(out), toc


CSS = """
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --text: #1e293b;
  --muted: #64748b;
  --border: #e2e8f0;
  --accent: #0072b2;
  --accent-soft: #eff6ff;
  --warn-bg: #fffbeb;
  --warn-border: #f59e0b;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", system-ui, -apple-system, sans-serif;
  line-height: 1.78;
  font-size: 16px;
}
.layout {
  display: flex;
  max-width: 1320px;
  margin: 0 auto;
  padding: 24px 20px 64px;
  gap: 28px;
}
.toc {
  width: 265px;
  flex-shrink: 0;
  position: sticky;
  top: 20px;
  align-self: flex-start;
  max-height: calc(100vh - 40px);
  overflow-y: auto;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.toc-title {
  font-size: 13px;
  font-weight: 700;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin: 0 0 10px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--border);
}
.toc a {
  display: block;
  color: var(--text);
  text-decoration: none;
  font-size: 13.5px;
  line-height: 1.45;
  padding: 4px 6px;
  border-radius: 6px;
}
.toc a:hover { background: var(--accent-soft); color: var(--accent); }
.toc a.lvl3 { padding-left: 18px; font-size: 12.6px; color: var(--muted); }
.main {
  flex: 1;
  min-width: 0;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 36px 44px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.doc-title {
  margin: 0 0 18px;
  font-size: 27px;
  line-height: 1.32;
  color: #0f172a;
  border-bottom: 2px solid var(--accent);
  padding-bottom: 14px;
}
h2 {
  margin: 34px 0 14px;
  font-size: 21px;
  color: #0f172a;
  padding-left: 12px;
  border-left: 4px solid var(--accent);
}
h3 {
  margin: 22px 0 10px;
  font-size: 17px;
  color: #1e3a5f;
}
h4 {
  margin: 16px 0 8px;
  font-size: 15.5px;
  color: #334155;
}
p { margin: 0 0 13px; text-align: justify; }
ul, ol { margin: 8px 0 14px; padding-left: 24px; }
li { margin-bottom: 6px; }
code {
  background: #f1f5f9;
  color: #0f172a;
  padding: 1px 6px;
  border-radius: 4px;
  font-family: Consolas, "Courier New", monospace;
  font-size: 0.88em;
}
blockquote.callout {
  margin: 16px 0;
  padding: 13px 16px;
  background: var(--accent-soft);
  border-left: 4px solid var(--accent);
  border-radius: 0 8px 8px 0;
  color: #0f172a;
  font-size: 15px;
}
figure.report-fig {
  margin: 20px 0 22px;
  padding: 12px;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 10px;
  text-align: center;
}
figure.report-fig img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
  border-radius: 4px;
}
figure.report-fig figcaption {
  margin-top: 10px;
  font-size: 13.5px;
  color: var(--muted);
  line-height: 1.5;
  text-align: left;
  padding: 0 6px;
}
.table-wrap {
  overflow-x: auto;
  margin: 16px 0 20px;
  border: 1px solid var(--border);
  border-radius: 8px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.8px;
  line-height: 1.45;
}
th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  padding: 9px 11px;
  border-bottom: 2px solid #cbd5e1;
  white-space: nowrap;
}
td {
  padding: 8px 11px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
tbody tr:nth-child(even) { background: #fafbfc; }
tbody tr:hover { background: #f0f9ff; }
hr { border: none; border-top: 1px solid var(--border); margin: 28px 0; }
.footer {
  margin-top: 36px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  font-size: 13px;
  color: var(--muted);
}
@media (max-width: 980px) {
  .layout { flex-direction: column; padding: 12px; }
  .toc { position: static; width: 100%; max-height: none; }
  .main { padding: 22px 18px; }
}
@media print {
  body { background: #fff; font-size: 12pt; }
  .toc { display: none; }
  .main { border: none; box-shadow: none; padding: 0; }
  figure.report-fig { break-inside: avoid; }
}
"""


def main() -> int:
    if not MD_PATH.exists():
        raise FileNotFoundError(f"Markdown report not found: {MD_PATH}")
    md_text = MD_PATH.read_text(encoding="utf-8")
    title, body_html, toc = md_to_html(md_text)

    toc_links = []
    for lvl, sid, txt in toc:
        cls = "lvl3" if lvl == 3 else "lvl2"
        toc_links.append(f'<a class="{cls}" href="#{sid}">{html.escape(txt)}</a>')

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html.escape(title)}</title>
  <style>{CSS}</style>
</head>
<body>
  <div class="layout">
    <nav class="toc" aria-label="报告目录">
      <div class="toc-title">研究报告目录</div>
      {"".join(toc_links)}
    </nav>
    <main class="main">
      {body_html}
      <div class="footer">
        上海科技大学 BME1323 医学统计与数据分析课程项目研究报告 · 可复现统计结果自动生成
      </div>
    </main>
  </div>
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    size_kb = HTML_PATH.stat().st_size / 1024.0
    print(f"written: {HTML_PATH.relative_to(ROOT)} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
