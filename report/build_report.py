"""Build docs/report.docx from report/front.md, report/report.md (reduced Markdown) and the CSV tables in results/.

    python report/build_report.py && python tools/render.py docs/report.docx

Supported syntax:
    # / ## / ###            headings (numbered automatically unless they end with {-})
    - ... / 1. ...          lists
    **bold** *italic* `code`
    $$ equation $$          Word linear-format equation, numbered (1), (2)...
    ![caption](file.png)    figure, numbered "Figure n"; ](file.png|w=12) sets the width in cm
    @table name | caption   table built by a function in report/tables.py, numbered "Table n"
    @pagebreak  @toc  @title ...  @center ...  @refs ... @endrefs (small paragraphs with hanging indent)
    [#label] at the end of a caption sets a label; {#label} in the text becomes "Figure 3" / "Table 2"
"""
import re
import sys
from pathlib import Path

import win32com.client as com
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "report")]
import tables  # noqa: E402

FONT, INK, ACCENT = "Times New Roman", RGBColor(0, 0, 0), RGBColor(0, 0, 0)  # all text black
WIDTH = 16.0  # cm, text width


def set_font(st, size, bold=None, color=INK):
    st.font.name, st.font.size, st.font.bold, st.font.color.rgb = FONT, Pt(size), bold, color
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib):  # drop theme fonts, otherwise Word prefers them
        if "Theme" in a:
            del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)


def field(par, instr, placeholder=""):
    for kind, text in (("begin", None), (None, instr), ("separate", None), ("text", placeholder), ("end", None)):
        r = par.add_run()
        if kind in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
            r._r.append(e)
        elif kind is None:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
            r._r.append(e)
        else:
            r.text = text


def inline(par, text):
    for tok in re.split(r"(\*\*.+?\*\*|`.+?`|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))", text):
        if not tok:
            continue
        if tok.startswith("**"):
            n = len(par.runs)
            inline(par, tok[2:-2])
            for r in par.runs[n:]:
                r.bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            r.font.name, r.font.size = "Consolas", Pt(9.5)
        elif tok.startswith("*") and len(tok) > 2:
            n = len(par.runs)
            inline(par, tok[1:-1])
            for r in par.runs[n:]:
                r.italic = True
        else:  # W_t, s_i -> subscript; 2^{−n} -> superscript
            for t in re.split(r"((?<![\w])[A-Za-z]_\w{1,2}(?!\w)|\^\{[^}]+\})", tok):
                if re.fullmatch(r"[A-Za-z]_\w{1,2}", t):
                    par.add_run(t[0]).italic = True
                    r = par.add_run(t[2:])
                    r.italic = r.font.subscript = True
                elif t.startswith("^{"):
                    par.add_run(t[2:-1]).font.superscript = True
                elif t:
                    par.add_run(t)


class Builder:
    def __init__(self, md):
        self.lines = md.split("\n")
        self.doc = d = Document()
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(2.5), Cm(2.5), Cm(2.2), Cm(2.2)
        s.different_first_page_header_footer = True
        p = s.footer.paragraphs[0]
        p.alignment = AL.CENTER
        field(p, "PAGE", "1")
        st = d.styles
        set_font(st["Normal"], 11)
        pf = st["Normal"].paragraph_format
        pf.line_spacing, pf.space_after = 1.1, Pt(5)
        for i, (sz, bf, af) in enumerate([(15, 14, 5), (12.5, 9, 4), (11.5, 8, 3)], 1):
            set_font(st[f"Heading {i}"], sz, True, ACCENT if i < 3 else INK)
            h = st[f"Heading {i}"].paragraph_format
            h.space_before, h.space_after, h.keep_with_next = Pt(bf), Pt(af), True
        set_font(st["Caption"], 9.5, False)
        st["Caption"].font.italic = False
        for n in ("List Bullet", "List Number"):
            st[n].paragraph_format.space_after = Pt(3)
        self.n = {"Figure": 0, "Table": 0, "eq": 0}
        self.h, self.brk = [0, 0, 0], False
        self.labels = self._scan_labels()

    def _scan_labels(self):
        n, out = {"Figure": 0, "Table": 0}, {}
        for ln in self.lines:
            kind = "Figure" if ln.startswith("![") else "Table" if ln.startswith("@table") else None
            if kind:
                n[kind] += 1
                m = re.search(r"\[#([\w-]+)\]", ln)
                if m:
                    out[m[1]] = f"{kind} {n[kind]}"
        return out

    def text(self, s):
        def rep(m):
            if m[1] not in self.labels:
                raise KeyError(f"undefined label: {m[1]}")
            return self.labels[m[1]].replace(" ", " ")
        return re.sub(r"\{#([\w-]+)\}", rep, s)

    def caption(self, kind, text, keep):
        self.n[kind] += 1
        p = self.doc.add_paragraph(style="Caption")
        p.alignment = AL.CENTER if kind == "Figure" else AL.LEFT
        p.paragraph_format.keep_with_next = keep
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(3 if not keep else 6), Pt(8 if not keep else 3)
        p.add_run(f"{kind} {self.n[kind]}. ").bold = True
        inline(p, self.text(re.sub(r"\s*\[#[\w-]+\]", "", text)))

    def figure(self, cap, path, width=None):
        path = ROOT / "figures" / path
        w, h = Image.open(path).size
        width = width or min(WIDTH, 19.5 * w / h)
        p = self.doc.add_paragraph()
        p.alignment, p.paragraph_format.keep_with_next = AL.CENTER, True
        p.paragraph_format.space_after = Pt(0)
        pic = p.add_run().add_picture(str(path), width=Cm(width))
        pic._inline.docPr.set("descr", re.sub(r"\s*\[#[\w-]+\]|[*`]", "", cap))
        self.caption("Figure", cap, False)

    def table(self, name, cap):
        self.caption("Table", cap, True)
        t = getattr(tables, name)()
        head, rows, widths = t["head"], t["rows"], t.get("widths")
        size = t.get("size", 9)
        widths = widths or [1] * len(head)
        widths = [WIDTH * x / sum(widths) for x in widths]
        tb = self.doc.add_table(rows=1 + len(rows), cols=len(head))
        tb.alignment, tb.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        pr = tb._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for side, sz in (("top", 10), ("bottom", 10), ("insideH", 4)):
            e = OxmlElement(f"w:{side}")
            for k, v in (("val", "single"), ("sz", sz), ("color", "1A1A1A" if sz == 10 else "D0D0D0")):
                e.set(qn(f"w:{k}"), str(v))
            b.append(e)
        pr.append(b)
        for i, row in enumerate([head] + rows):
            tr = tb.rows[i]._tr.get_or_add_trPr()
            tr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                tr.append(OxmlElement("w:tblHeader"))
            for j, v in enumerate(row):
                c = tb.cell(i, j)
                c.width = Cm(widths[j])
                p = c.paragraphs[0]
                p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = i < len(rows) and len(rows) < 20
                left = j == 0 or j in t.get("left", [])
                p.alignment = AL.LEFT if left else AL.CENTER
                inline(p, str(v))
                for r in p.runs:
                    r.font.size = Pt(size)
                    if i == 0:
                        r.bold = True
                if i == 0:
                    sh = OxmlElement("w:shd")
                    for k, x in (("val", "clear"), ("color", "auto"), ("fill", "E8EEF6")):
                        sh.set(qn(f"w:{k}"), x)
                    c._tc.get_or_add_tcPr().append(sh)
        gap = self.doc.add_paragraph().paragraph_format  # small gap below the table
        gap.space_after, gap.line_spacing = Pt(0), Pt(9)

    def new_list(self, p):
        """Start a new numbered list at 1."""
        num = self.doc.part.numbering_part.numbering_definitions._numbering
        base = self.doc.styles["List Number"].element.pPr.numPr.numId.val
        n = num.add_num(num.num_having_numId(base).abstractNumId.val)
        n.add_lvlOverride(ilvl=0).add_startOverride(1)
        self.list_id = n.numId

    def build(self):
        d, prev_num, refs = self.doc, False, False
        buf = []

        def flush():
            if buf:
                p = d.add_paragraph()
                p.alignment = AL.JUSTIFY
                inline(p, self.text(" ".join(buf)))
                if refs:
                    f = p.paragraph_format
                    p.alignment, f.space_after, f.line_spacing = AL.LEFT, Pt(1.5), 1.0
                    f.left_indent, f.first_line_indent = Cm(.75), Cm(-.75)
                    for x in p.runs:
                        x.font.size = Pt(9.5)
                buf.clear()

        for ln in self.lines + [""]:
            s = ln.strip()
            isnum = bool(re.match(r"\d+\. ", s))
            if not s or s[0] in "#@!$" or s.startswith("- ") or isnum:
                flush()
            if not s:
                prev_num = prev_num and True
                continue
            if m := re.match(r"(#{1,3}) (.+)", s):
                lv, t = len(m[1]), m[2]
                if t.endswith("{-}"):
                    t = t[:-3].strip()
                else:
                    self.h[lv - 1] += 1
                    self.h[lv:] = [0] * (3 - lv)
                    t = ".".join(map(str, self.h[:lv])) + (". " if lv == 1 else " ") + t
                h = d.add_heading("", lv)
                inline(h, t)
                if self.brk:  # attach the page break to the heading, so no blank page appears
                    h.paragraph_format.page_break_before, self.brk = True, False
            elif s.startswith("- "):
                inline(d.add_paragraph(style="List Bullet"), self.text(s[2:]))
            elif isnum:
                p = d.add_paragraph(style="List Number")
                if not prev_num:
                    self.new_list(p)
                pr = p._p.get_or_add_pPr().get_or_add_numPr()
                pr.get_or_add_ilvl().val, pr.get_or_add_numId().val = 0, self.list_id
                inline(p, self.text(re.sub(r"^\d+\. ", "", s)))
            elif m := re.match(r"!\[(.+)\]\(([^|]+?)(?:\|w=([\d.]+))?\)$", s):
                self.figure(m[1], m[2], float(m[3]) if m[3] else None)
            elif s in ("@refs", "@endrefs"):
                refs = s == "@refs"
            elif s.startswith("$$"):
                self.n["eq"] += 1
                p = d.add_paragraph()
                p.alignment = AL.CENTER
                p.add_run(f"§EQ§{s.strip('$ ')}#({self.n['eq']})")
            elif s.startswith("@table"):
                name, cap = s[6:].split("|", 1)
                self.table(name.strip(), cap.strip())
            elif s == "@pagebreak":
                self.brk = True
            elif s == "@toc":
                field(d.add_paragraph(), 'TOC \\o "1-1" \\h \\z \\u', "Contents")
            elif m := re.match(r"@(title|center) (.+)", s):
                p = d.add_paragraph()
                p.alignment = AL.CENTER
                inline(p, m[2])
                if m[1] == "title":
                    p.paragraph_format.space_before = Pt(90)
                    p.paragraph_format.space_after = Pt(18)
                    for r in p.runs:
                        r.font.size, r.bold, r.font.color.rgb = Pt(22), True, ACCENT
            else:
                buf.append(s)
            prev_num = isnum
        return d


def equations(path):
    """Turn the §EQ§ paragraphs into real Word equations."""
    app = com.DispatchEx("Word.Application")
    try:
        doc = app.Documents.Open(str(path))
        for p in doc.Paragraphs:
            if p.Range.Text.startswith("§EQ§"):
                r = p.Range
                r.MoveEnd(1, -1)
                r.Text = r.Text[4:]
                r = p.Range
                r.MoveEnd(1, -1)
                app.Selection.SetRange(r.Start, r.End)
                doc.OMaths.Add(app.Selection.Range)
                p.Range.OMaths(1).BuildUp()
        doc.Save()
        doc.Close(False)
    finally:
        app.Quit()


if __name__ == "__main__":
    md = "\n\n".join((ROOT / "report" / f).read_text(encoding="utf-8") for f in ("front.md", "report.md"))
    b = Builder(md)
    doc = b.build()
    doc.core_properties.title = "Revisiting Adaptive Multiscale Attention for Tabular Data"
    doc.core_properties.author = ""
    out = ROOT / "docs" / "report.docx"
    doc.save(out)
    equations(out)
    print(out, b.n)
