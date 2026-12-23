"""Export .docx/.pptx to PDF through Word/PowerPoint (COM), then to PNG images for visual checks.

    python tools/render.py docs/report.docx [image_folder]
"""
import sys
from pathlib import Path

import fitz
import win32com.client as com


def to_pdf(src: Path) -> Path:
    pdf = src.with_suffix(".pdf")
    pdf.unlink(missing_ok=True)
    if src.suffix == ".docx":
        app = com.DispatchEx("Word.Application")
        try:
            doc = app.Documents.Open(str(src))
            for t in doc.TablesOfContents:  # refresh the page numbers of the contents table
                t.Update()
            doc.Save()
            doc.ExportAsFixedFormat(str(pdf), 17)
            doc.Close(False)
        finally:
            app.Quit()
    else:
        app = com.DispatchEx("PowerPoint.Application")
        others = app.Presentations.Count  # do not close PowerPoint if the user has other files open
        try:
            p = app.Presentations.Open(str(src), True, False, False)
            p.SaveAs(str(pdf), 32)
            p.Close()
        finally:
            if others == 0:
                app.Quit()
    return pdf


if __name__ == "__main__":
    pdf = to_pdf(Path(sys.argv[1]).resolve())
    d = fitz.open(pdf)
    print(pdf, len(d), "pages")
    if len(sys.argv) > 2:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("p*.png"):
            f.unlink()
        for i, pg in enumerate(d, 1):
            pg.get_pixmap(dpi=90).save(out / f"p{i:02d}.png")
