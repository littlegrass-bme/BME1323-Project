"""Inspect PowerPoint output; produce the full handout and a timed-show PDF."""
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile
import fitz
from lxml import etree as E
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[3]
TMP = ROOT / "cache/second_review/talk"
TALK = ROOT / "deliverables/ieee/presentation"
NAME = "BME1323_Fairness_EN"


def load(f):
    return json.loads(f.read_text(encoding="utf-8"))


def main():
    deck = TALK / (NAME+".pptx")
    receipt = load(TMP/"talk.validation.json")
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == receipt["finalSha256"]
    assert deck.read_bytes() == (TMP / "candidate.pptx").read_bytes()
    layout = load(TMP/"preview_geometry.json")
    info = load(TMP/"talk.json")
    assert len(layout) == len(info["allNotes"]) == 19
    assert [page["hidden"] for page in layout] == [False]*11+[True]*8
    elapsed = sum(row["seconds"] for row in info["allNotes"])
    assert elapsed <= 480
    proof = TMP / "preview_all.pdf"
    if proof.stat().st_mtime_ns < (TMP / "candidate.pptx").stat().st_mtime_ns:
        raise ValueError("Render this version with PowerPoint before validating.")
    issues, fonts, equations = [], set(), 0
    with ZipFile(deck) as z, fitz.open(proof) as doc:
        assert len(doc)==19 and z.testzip() is None
        for i,(slide,notes,page) in enumerate(zip(layout,info["allNotes"],doc),1):
            content=page.get_text()
            assert not re.search(r"[\ufffd\u4e00-\u9fff]|PAT_\d+",content)
            assert len(re.findall(r"[\u4e00-\u9fff]",slide["notes"]))>20
            titles=[s["content"] for s in slide["text"] if s["name"]=="Title"]
            assert titles == [notes["title"]], (titles,i)
            source = z.read(f"ppt/slides/slide{i}.xml")
            assert b"PAT_" not in source
            slidexml = E.fromstring(source)
            equations+=len(slidexml.findall(".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath"))
            fonts.update(f[3].split("+")[-1] for f in page.get_fonts())
            if i in (7, 10):
                labels = {"<50", "50–64", "≥65"}
                axes = [s for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
                        for s in line["spans"] if s["text"].strip() in labels]
                assert {s["text"].strip() for s in axes} == labels
                assert all("CambriaMath" in s["font"] for s in axes), i
            for obj in slide["text"]:
                x,y,w,h=obj["bounds_pt"]
                left,top,width,height=obj["measured_pt"]
                if min(left-x,top-y,x+w-left-width,y+h-top-height)<-2:
                    issues.append([i,obj["name"]])
            for rect in page.get_text("words"):
                assert page.rect.contains(fitz.Rect(rect[:4])), (i,rect)
        assert equations==4 and not issues,issues
        assert all(re.match("TimesNewRomanPS|CambriaMath",font) for font in fonts),fonts
        assert sum(k.endswith(".xlsx") for k in z.namelist())==3
        assert sum(p["tables"] for p in layout)==16 and sum(p["charts"] for p in layout)==3
        assert not any(b"PAT_" in z.read(k) for k in z.namelist() if k.endswith(".xml"))
    for count,suffix in [(11,"_Talk"),(19,"_All")]:
        writer = PdfWriter()
        reader = PdfReader(proof)
        for j,row in enumerate(info["allNotes"][:count]):
            writer.add_page(reader.pages[j])
            writer.add_outline_item(row["title"],j)
        writer.add_metadata({"/Title":info["allNotes"][0]["title"],"/Author":"Mengyao Dai"})
        p=TALK / (NAME+suffix+".pdf")
        writer.write(p)
        writer.close()
        assert len(PdfReader(p).pages)==count
    status={"pptx_sha256":receipt["finalSha256"],"powerpoint_rendered":len(layout),
            "talk_pages":11,"hidden_qa_pages":8,"planned_talk_seconds":elapsed,"chinese_notes":len(layout),
            "rendered_font_names":sorted(fonts),"native_equations":equations,"native_tables":16,
            "native_charts_with_workbooks":3,"powerpoint_text_overflows_gt_2pt":issues,
            "integrity_findings":receipt["packageIntegrity"]["finding_count"],
            "layout_findings":receipt["presentationLayout"]["finding_count"]}
    (ROOT/"outputs/ieee/talk_checks.json").write_text(json.dumps(status,indent=2)+"\n",encoding="utf-8")
    print(status)


if __name__=="__main__":
    main()
