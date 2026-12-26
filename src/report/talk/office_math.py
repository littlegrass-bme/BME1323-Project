"""Add native Office Math, preserve numeric formatting, and verify photos.

Native text, slide masters, tables, notes, photos and charts are authored in
build.mjs. PowerPoint's inline DrawingML math uses Office-specific XML.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import csv
import json
import re
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "cache/second_review/talk"
TNR, MATH = "Times New Roman", "Cambria Math"
NS = {"p":"http://schemas.openxmlformats.org/presentationml/2006/main",
      "a":"http://schemas.openxmlformats.org/drawingml/2006/main",
      "m":"http://schemas.openxmlformats.org/officeDocument/2006/math",
      "a14":"http://schemas.microsoft.com/office/drawing/2010/main",
      "mc":"http://schemas.openxmlformats.org/markup-compatibility/2006",
      "c":"http://schemas.openxmlformats.org/drawingml/2006/chart"}


def photo(index):
    from PIL import Image
    base = ROOT / "cache/padufes"
    with (base / "final_locked_analysis.csv").open(encoding="utf-8-sig") as fh:
        r = list(csv.DictReader(fh))[index]
    if r["diagnostic"] != {0:"NEV",6:"BCC"}[index]:
        raise ValueError("The selected clinical examples have changed")
    filename = base / "images" / r["img_id"]
    with Image.open(filename) as im:
        if im.getexif() or im.format != "PNG" or im.width != im.height:
            raise ValueError("Review image format and metadata first")
        if any(key.lower() in ("description","author","comment") for key in im.info):
            raise ValueError("Image contains annotations. Review before including.")
    sys.stdout.buffer.write(filename.read_bytes())


def tag(name):
    pre, local = name.split(":")
    return E.QName(NS[pre], local).text


def child(obj, name, **kwargs):
    return E.SubElement(obj, tag(name), **kwargs)


def nodes(el, expression):
    return el.xpath(expression, namespaces=NS)


def equation(shape, conf):
    # MS-ODRAWXML, inline math in DrawingML. An older viewer can still show
    # a linear, editable fallback in the same position.
    tree = shape.getparent()
    idx = tree.index(shape)
    both = E.Element(tag("mc:AlternateContent"), nsmap={"mc":NS["mc"]})
    advanced = E.SubElement(both, tag("mc:Choice"), Requires="a14",
                             nsmap={k:NS[k] for k in ["a14","m","a"]})
    simple = child(both, "mc:Fallback")
    simple.append(deepcopy(shape))
    advanced.append(shape)
    tree.insert(idx,both)
    para = nodes(shape, "./p:txBody/a:p")[0]
    for item in nodes(para,"./a:r"):
        para.remove(item)
    holder = child(para,"a14:m")
    opara = child(holder,"m:oMathPara")
    settings = child(opara,"m:oMathParaPr")
    child(settings,"m:jc").set(tag("m:val"),"center")
    math = child(opara,"m:oMath")
    def run(t,parent=math):
        r=child(parent,"m:r")
        props=child(r,"m:rPr")
        child(props,"m:sty").set(tag("m:val"),"p")
        a=child(r,"a:rPr",lang="en-US",sz=str(round(100*conf["pt"])))
        child(child(a,"a:solidFill"),"a:srgbClr",val=conf["color"][1:])
        child(a,"a:latin",typeface=MATH)
        token=child(r,"m:t")
        token.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
        token.text=t

    def frac(a,b):
        q=child(math,"m:f")
        child(child(q,"m:fPr"),"m:type").set(tag("m:val"),"bar")
        run(a,child(q,"m:num"))
        run(b,child(q,"m:den"))

    if conf["key"]=="specificity":
        run("Δ Specificity = ")
        a, b, c, d = re.findall(r"\d+", conf["text"])
        frac(a,b)
        run(" − ")
        frac(c,d)
    elif conf["key"]=="noninferiority":
        q=child(math,"m:sSub")
        run("L",child(q,"m:e"))
        run("95%",child(q,"m:sub"))
        run("(Δ AUC) > −δ")
    else:
        run(conf["text"])


# Keep model names, course codes, references and DOI strings in the text face.
NUMBER = re.compile(r"(?<![\w./\-])(?:[≥≤<>−+±]?\d+(?:,\d{3})*(?:\.\d+)?(?:–\d+)?%?|[δΔτ])(?=$|[^\w/])")


def font(run, face):
    properties=run.find(tag("a:rPr"))
    if properties is None:
        properties=E.Element(tag("a:rPr"))
        run.insert(0,properties)
    for name in ["a:latin","a:ea","a:cs"]:
        f=properties.find(tag(name))
        if f is None:
            f=child(properties,name)
        f.set("typeface",face)


def format_runs(root):
    for run in list(nodes(root,".//a:r[a:t]")):
        text=run.find(tag("a:t")).text or ""
        hits=list(NUMBER.finditer(text))
        if not hits or re.search(r"doi\.org|arxiv\.org|mlr\.press",text):
            continue
        par=run.getparent()
        i,start=par.index(run),0
        parts=[]
        for m in hits:
            parts.extend([(text[start:m.start()],TNR),(m.group(),MATH)])
            start=m.end()
        parts.append((text[start:],TNR))
        for s,face in parts:
            if s:
                copy=deepcopy(run)
                font(copy,face)
                copy.find(tag("a:t")).text=s
                par.insert(i,copy)
                i+=1
        par.remove(run)


def serialize(root):
    return E.tostring(root,encoding="UTF-8",xml_declaration=True,standalone=True)


def workbook(content, n, source):
    from io import BytesIO
    data=BytesIO()
    ns="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(BytesIO(content)) as src, ZipFile(data,"w",compression=ZIP_DEFLATED) as dst:
        for k in src.namelist():
            value=src.read(k)
            if k=="xl/styles.xml":
                doc=E.fromstring(value)
                f=doc.find(".//"+ns+"font")
                E.SubElement(f,ns+"name",val=TNR)
                E.SubElement(f,ns+"sz",val="12")
                for fmt in doc.iter(ns+"numFmt"):
                    fmt.set("formatCode","0.000" if n==1 else "0.0%")
                value=serialize(doc)
            if k=="xl/worksheets/sheet1.xml":
                doc=E.fromstring(value)
                table=doc.find(ns+"sheetData")
                widths=E.Element(ns+"cols")
                doc.insert(doc.index(table),widths)
                E.SubElement(widths,ns+"col",min="1",max="8",width="29",customWidth="1")
                for ind in range(1, len(table[0])*2, 2):
                    label=E.Element(ns+"c",r=f"{chr(64+ind)}1",t="inlineStr")
                    E.SubElement(E.SubElement(label,ns+"is"),ns+"t").text="Cohort" if n==1 else "Age group (years)"
                    table[0].insert(ind-1,label)
                row=E.SubElement(table,ns+"row",r="7")
                txt=E.SubElement(row,ns+"c",r="A7",t="inlineStr")
                E.SubElement(E.SubElement(txt,ns+"is"),ns+"t").text="Source: "+source
                value=serialize(doc)
            dst.writestr(k,value)
    return data.getvalue()


def prepare():
    config=json.loads((BUILD/"talk.json").read_text(encoding="utf-8"))
    equations={eq["slide"]:eq for eq in config["equations"]}
    count=0
    with ZipFile(BUILD/"editable.pptx") as src, ZipFile(BUILD/"candidate.pptx","w",compression=ZIP_DEFLATED) as dest:
        for k in src.namelist():
            content=src.read(k)
            slide=re.fullmatch(r"ppt/slides/slide(\d+)\.xml",k)
            if slide:
                doc=E.fromstring(content)
                i=int(slide[1])
                # Keep backup material out of the timed sequence. Hidden slides
                # remain editable and PowerPoint can jump to them by number.
                if config["allNotes"][i-1]["seconds"]==0:
                    doc.set("show","0")
                if i in equations:
                    shape=nodes(doc,".//p:sp[starts-with(p:nvSpPr/p:cNvPr/@name,'Equation ')]")
                    assert len(shape)==1, i
                    equation(shape[0],equations[i])
                    count+=1
                format_runs(doc)
                content=serialize(doc)
            elif re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml",k):
                doc=E.fromstring(content)
                for t in nodes(doc,".//a:t"):
                    t.text={"Notes":"讲稿","Sources":"资料来源"}.get(t.text,t.text)
                content=serialize(doc)
            elif k.endswith(".xlsx"):
                n=int(re.search(r"package(\d*)\.xlsx",k)[1] or 1)
                content=workbook(content,n,config["sources"][f"ppt/slides/charts/chart{n}.xml"])
            dest.writestr(k,content)
    assert count==len(equations)


if __name__=="__main__":
    if sys.argv[1] == "photo":
        photo(int(sys.argv[2]))
    elif sys.argv[1] == "prepare":
        prepare()
    else:
        raise ValueError("Use photo <index> or prepare")
