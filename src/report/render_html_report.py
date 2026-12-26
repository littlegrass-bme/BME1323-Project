"""Generate the local Chinese reports from their Markdown sources.

A horizontal rule marks a deliberate page break. Workflows are embedded as
vector graphics, so the reading copies remain usable away from the project.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
DOCS = {
    "style": ("ieee/BME1323_IEEE制图与英文写作指南_ZH", "写作与制图", "从实测栏宽到结果表述"),
    "review": ("ieee/BME1323_复审与复现实验_ZH", "独立复核", "验证单位、统计推断与复现"),
    "study": ("ieee/BME1323_研究报告_ZH", "中文论文", "皮肤分型、年龄与分类错误"),
    "primer": ("ieee/BME1323_读懂实验_ZH", "本科生读本", "从一张良性病灶表读起"),
    "defense": ("ieee/BME1323_答辩手册_ZH", "演讲与答疑", "八分钟答辩"),

    "paper": ("BME1323_项目总览与论文底稿_ZH", "研究报告", "肤色、年龄与分类错误"),
    "reader": ("BME1323_本科生项目读本_ZH", "项目读本", "从误报数读懂模型与统计"),
    "audit": ("BME1323_全库审计与收尾建议_ZH", "审计记录", "数据、代码与结果核对"),
    "talk": ("presentation/BME1323_汇报排练_ZH", "汇报排练", "主讲节奏与答疑"),
}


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

            if any(len(row) != len(headers) for row in rows):
                raise ValueError(f"Table cell count mismatch near line {i}")
            tbl = [f'<div class="table-wrap"><table class="cols-{len(headers)}"><thead><tr>']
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


CSS = r"""
* { box-sizing:border-box; }
:root { --ink:#122f48; --muted:#536a7d; --water:#00668d; --green:#006d5a; --line:#bed1db; }
html { scroll-behavior:smooth; }
body { margin:0; background:#edf2f5; color:var(--ink); -webkit-print-color-adjust:exact; print-color-adjust:exact; }
nav, header, footer, h1, h2, h3, h4, blockquote, th, figcaption {
  font-family:"Times New Roman","Microsoft YaHei",sans-serif;
}
main { margin:18px auto 18px max(calc(50vw - 294px), 294px); width:210mm; }
nav { position:fixed; left:0; top:0; width:268px; height:100vh; padding:25px 20px 36px 22px;
  overflow-y:auto; background:#f9fbfd; border-right:1px solid #ccdae2; font-size:14px; line-height:1.6; }
nav strong { font-size:19px; color:var(--ink); }
nav a { display:block; text-decoration:none; margin-top:11px; }
nav a.sub { color:#51687a; font-size:13px; margin:6px 0 0 12px; }
a { color:#006496; text-underline-offset:3px; }
a:hover { color:#a7480b; }
.sheet { --k:1; position:relative; width:210mm; height:296.8mm; padding:0 16mm; background:white;
   margin:0 auto 18px; box-shadow:0 2px 12px #142c3e16; }
header,footer { display:flex; justify-content:space-between; align-items:center; font-size:12.5px;
   color:var(--muted); font-weight:500; letter-spacing:.3px; }
header { height:17.5mm; padding-top:4.3mm; border-bottom:1.55px solid var(--water); }
footer { position:absolute; left:16mm; right:16mm; bottom:0; height:15.3mm; padding-bottom:3.4mm;
   border-top:1px solid var(--line); }
header b { font-size:14px; color:var(--water); }
footer b { font-size:14px; }
article { font:calc(16.6px * var(--k))/1.7 "Times New Roman","SimSun",serif; color:#172f40;
   padding-top:1.23em; display:flow-root; overflow-wrap:break-word; }
.reader article, .talk article, .primer article, .defense article {font-family:"Times New Roman","Microsoft YaHei",sans-serif; line-height:1.79;}
.audit article, .review article, .style article {line-height:1.65;}
h1,h2,h3,h4,p,blockquote,table,figure,ol,ul { margin:0; }
h1,h2,h3,h4 { letter-spacing:.016em; color:var(--ink); line-height:1.38; }
h1 {font-size:1.88em; margin-bottom:.35em; font-weight:700; }
h1 + p { font: .9em/1.6 "Times New Roman","Microsoft YaHei",sans-serif; color:var(--muted); margin-top:.23em;}
h2 {font-size:1.47em; margin:1em 0 .59em;}
h3 {font-size:1.14em; color:var(--water); margin:1.08em 0 .46em;}
h4 {font-size:1em; margin-top:.8em;}
article > :first-child { margin-top:0; }
article > h3:first-child {font-size:1.4em; color:var(--ink); margin:0 0 .63em;}
h2+h3 {margin-top:.6em;}
p {margin:.7em 0; text-align:justify; text-justify:inter-ideograph; orphans:3; widows:3;}
article > :last-child {margin-bottom:0;}
strong { color:#124467; font-weight:700; }
p strong {font-family:"Times New Roman","Microsoft YaHei",sans-serif; font-size:.97em;}
ol,ul {padding-left:1.65em; margin:.48em 0;}
li {margin:.26em 0;}
li::marker {color:var(--water);font-weight:700}
blockquote { padding:.68em 1em; background:#edf7f5; color:#174a48; border-left:3px solid #128374;
   font-size:.94em; margin:1em 0; line-height:1.65; }
code {font:.82em/1.45 Consolas,"Microsoft YaHei",monospace; color:#234e67; overflow-wrap:anywhere;}
figure {margin:1em auto .77em; text-align:center; }
figure img {width:100%; display:block; max-height:84mm; object-fit:contain; }
figcaption {color:var(--muted); font-size:.79em; line-height:1.55; margin-top:.4em; text-align:left; }
.table-wrap {margin:.8em 0 .96em;}
table {border-collapse:collapse; width:100%; border-top:1.4px solid var(--water);
   border-bottom:1.1px solid var(--water); font-size:.91em; line-height:1.49; font-variant-numeric:tabular-nums; }
td,th {padding:.37em .55em; vertical-align:middle; overflow-wrap:break-word;}
th {background:#e8f2f7; font-size:.97em; color:#123c59; border-bottom:1px solid var(--line);}
td {border-top:1px solid #d8e3e8;}
tr:nth-child(even) td {background:#f7fafb;}
td:first-child {color:#193955;}
table:is(.cols-6,.cols-7,.cols-8) {font-size:.867em;}
table:is(.cols-7,.cols-8) :is(th,td) {padding:.34em .41em;}
table :is(th,td)[style="text-align:right"] {white-space:nowrap;}
table :is(th,td)[style="text-align:right"]:has(code){white-space:normal;}
@media screen and (max-width:1110px) {
  nav {position:static; width:100%;height:auto;max-height:210px;border-bottom:1px solid var(--line);}
  main { margin:12px auto; }
}
@media screen and (max-width:804px) {
  main,.sheet { width:100%; }
  header, footer {font-size:11px;}
  .sheet {height:auto; padding:0 5vw 6px;}
  footer {position:static; margin-top:18px;}
  article {font-size:16px!important;}
  .table-wrap {overflow-x:auto;}
  table:not(.cols-2) {min-width:540px;}
  header span:last-child {display:none;}
}
@page {size:A4; margin:0;}
@media print {
  nav {display:none;}
  body {background:white;}
  main {margin:0;}
  .sheet {box-shadow:none; margin:0; break-after:page;}
  .sheet:last-child {break-after:auto;}
  a[href]:not([href^="https:"]) {color:inherit; text-decoration:none;}
}
"""
FIT = """
async function arrange(){
 await document.fonts.ready;
 await Promise.all([...document.images].map(im=>im.decode()));
 const result=[];
 for(const sheet of document.querySelectorAll(".sheet")){
   let a=sheet.querySelector("article"), f=sheet.querySelector("footer");
   const freeroom=()=>f.getBoundingClientRect().top-a.getBoundingClientRect().bottom;
   let k=105;
   for(; k>=80; k--){
     sheet.style.setProperty("--k",k/100);
     if(freeroom()>=14 && a.scrollWidth<=a.clientWidth+1)break;
   }
   result.push({page:result.length+1, scale:k/100, free:Math.round(freeroom()), over:a.scrollWidth-a.clientWidth});
 }
 window.pageFit=result;
}
arrange().catch(e=>window.fitError=String(e));
"""


def embed_image(match, base):
    name = html.unescape(match[1])
    path = (base / name).resolve()
    if ROOT not in path.parents or not path.is_file():
        raise FileNotFoundError(name)
    if path.with_suffix(".svg").is_file():
        path = path.with_suffix(".svg")
    fmt = {".svg": "svg+xml", ".png": "png"}[path.suffix]
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/{fmt};base64,{data}"'


def reader_practice():
    """Embed only aggregate counts and the 50,000-draw intervals for this edition."""
    source = json.loads((ROOT / "outputs/ieee/results.json").read_bytes())
    result = {}
    for cohort, acc, j in (("ddi", "0.70", "0.12"), ("pad", "0.75", "0.50")):
        a = source[cohort]
        totals = a["eligible"]
        rules = ["spec=0.80", "sens=0.80", "acc=" + acc, "tau=0.50", "youden_max", "youden_aligned_J" + j]
        models = {}
        for model in ("M1", "M2", "M3a", "M3b", "M4a", "M4b"):
            models[model] = []
            for rule in rules:
                raw = a["rules"][rule][model]
                gap = a["policies"][rule][model]
                ok = raw["group_tp" if cohort == "ddi" else "group_tn"]
                if abs(ok[2]/totals[2] - ok[0]/totals[0] - gap["point"]) > 1e-12 or gap["valid"] != 50000:
                    raise ValueError(f"Check exercise counts or interval: {cohort} {model} {rule}")
                models[model].append(dict(correct=ok, ci=gap["ci95"], p=gap["p_holm"],
                                          sens=raw["sens"], spec=raw["spec"]))
        result[cohort] = dict(n=totals, rows=models)
    fragment = Path(__file__).with_name("reader_practice.html").read_text(encoding="utf-8")
    return fragment.replace("__PRACTICE_RECORDS__", json.dumps(result, allow_nan=False, separators=(",", ":")))


def render(key):
    stem, label, short_title = DOCS[key]
    md = ROOT / "deliverables" / (stem + ".md")
    title, body, toc = md_to_html(md.read_text(encoding="utf-8"))
    body = re.sub(r'<img src="([^"]+)"', lambda m: embed_image(m, md.parent), body)
    parts = [block.strip() for block in body.split("<hr>")]
    sheets = []
    for k, content in enumerate(parts, 1):
        if not content:
            raise ValueError(f"Empty page in {md.name}")
        sheets.append(f"""<section class="sheet" id="p{k}">
<header><b>BME1323　/　{label}</b><span>上海科技大学　医学统计与数据分析</span></header>
<article>{content}</article>
<footer><span>{short_title}</span><b>{k:02d}　/　{len(parts):02d}</b></footer></section>""")
    menu = "".join(f'<a class="{"sub" if level>2 else "main"}" href="#{hashid}">{html.escape(text)}</a>'
                   for level, hashid, text in toc)
    if key == "primer":
        page, = [i for i, part in enumerate(parts) if re.match(r'<h2 [^>]+>5　', part)]
        sheets.insert(page + 1, reader_practice().replace("__NEXT_PAGE__", f"p{page + 2}"))
        menu = '<a href="#practice">动手算一次分组差值</a>' + menu
    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body class="{key}"><nav aria-label="目录"><strong>{label}</strong><a href="#p1">从头阅读</a>{menu}</nav>
<main>{"".join(sheets)}</main><script>{FIT}</script></body></html>
"""
    md.with_suffix(".html").write_text(doc, encoding="utf-8")
    print(key, md.name, len(parts), "pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", nargs="*", help="Document keys: " + ", ".join(DOCS))
    args = parser.parse_args()
    for doc in args.documents or ("style", "study", "review", "primer", "defense"):
        render(doc)
