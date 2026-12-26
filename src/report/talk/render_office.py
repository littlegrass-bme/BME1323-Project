"""Render an untitled copy in PowerPoint, including hidden Q&A slides."""
import json
from pathlib import Path
import sys
import win32com.client

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "cache/second_review/talk"


def export(src, stem):
    data = []
    app = win32com.client.DispatchEx("PowerPoint.Application")
    # WithWindow=False leaves foreground decks and application options alone.
    doc = app.Presentations.Open(str(src), True, True, False)
    try:
        for slide in doc.Slides:
            row = {"n":slide.SlideIndex, "hidden":bool(slide.SlideShowTransition.Hidden),
                   "charts":0, "tables":0, "text":[]}
            for sh in slide.Shapes:
                if sh.HasChart:
                    row["charts"]+=1
                if sh.HasTable:
                    row["tables"]+=1
                if sh.HasTextFrame and sh.TextFrame2.HasText:
                    tx=sh.TextFrame2.TextRange
                    row["text"].append({"name":sh.Name,"content":tx.Text, "bounds_pt":[sh.Left,sh.Top,sh.Width,sh.Height],
                         "measured_pt":[tx.BoundLeft,tx.BoundTop,tx.BoundWidth,tx.BoundHeight]})
            row["notes"]="\n".join(s.TextFrame.TextRange.Text for s in slide.NotesPage.Shapes if s.HasTextFrame and s.TextFrame.HasText)
            data.append(row)
        # Export the full, unsaved copy once. check_talk.py selects the
        # ordinary show pages using the original visibility recorded above.
        for slide in doc.Slides:
            slide.SlideShowTransition.Hidden=False
        doc.SaveAs(str(BUILD / (stem+"_all.pdf")),32)
        (BUILD/(stem+"_geometry.json")).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
        print("PowerPoint",app.Version,"slides",len(data),"in main show",sum(not r["hidden"] for r in data),
              "tables",sum(r["tables"] for r in data),"charts",sum(r["charts"] for r in data))
    finally:
        doc.Saved=True
        doc.Close()


if __name__=="__main__":
    export((ROOT / sys.argv[1]).resolve(),sys.argv[2])
