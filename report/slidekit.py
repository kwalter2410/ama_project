"""Slide helpers built on python-pptx: 16:9, with title and slide number on the layout."""
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FONT = "Calibri"
NAVY, BLUE, ORANGE, INK, MUTED, TINT, WHITE = "13294B", "257DE0", "D9541E", "191919", "5A6472", "EDF3FB", "FFFFFF"
AL = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}


def rgb(h):
    return RGBColor.from_string(h)


def runs(p, text, size, color=INK, bold=False):
    """**bold** becomes a bold run, _{x} a subscript and ^{x} a superscript; W_t is written as W with subscript t."""
    for i, t in enumerate(text.replace("W_t", "W_{t}").split("**")):
        for u in re.split(r"([_^]\{[^}]*\})", t):
            if not u:
                continue
            shift = {"_": "-25000", "^": "30000"}.get(u[0]) if u[1:2] == "{" and u.endswith("}") else None
            r = p.add_run()
            r.text = u[2:-1] if shift else u
            f = r.font
            f.size, f.bold, f.color.rgb, f.name = Pt(size), bold or i % 2 == 1, rgb(color), FONT
            if shift:
                f._element.set("baseline", shift)


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5)
        self.only, self.blank = self.p.slide_layouts[5], self.p.slide_layouts[6]
        for lay in (self.only, self.blank):
            for ph in list(lay.placeholders):
                t = ph.placeholder_format.type
                if ph.placeholder_format.idx == 0:
                    ph.left, ph.top, ph.width, ph.height = Inches(.6), Inches(.4), Inches(12.1), Inches(1.0)
                    tf = ph.text_frame
                    tf.vertical_anchor, tf.word_wrap = MSO_ANCHOR.TOP, True
                    tf.margin_left = tf.margin_top = 0
                    lst = tf._txBody.find(qn("a:lstStyle"))
                    for c in list(lst):
                        lst.remove(c)
                    lv = lst.makeelement(qn("a:lvl1pPr"), {"algn": "l"})
                    rp = lv.makeelement(qn("a:defRPr"), {"sz": "3000", "b": "1"})
                    fill = rp.makeelement(qn("a:solidFill"), {})
                    fill.append(fill.makeelement(qn("a:srgbClr"), {"val": NAVY}))
                    rp.append(fill)
                    rp.append(rp.makeelement(qn("a:latin"), {"typeface": FONT}))
                    lv.append(rp)
                    lst.append(lv)
                elif "SLIDE_NUMBER" in str(t):
                    ph.left, ph.top, ph.width, ph.height = Inches(12.0), Inches(6.98), Inches(.75), Inches(.3)
                else:
                    ph._element.getparent().remove(ph._element)
        self.n = 0

    def slide(self, title, notes):
        s = self.p.slides.add_slide(self.only)
        s.shapes.title.text = title
        self.n += 1
        self.number(s)
        s.notes_slide.notes_text_frame.text = notes.strip()
        return s

    def number(self, s):
        """The slide number is an automatic field, copied from the layout placeholder."""
        for ph in self.only.placeholders:
            if "SLIDE_NUMBER" in str(ph.placeholder_format.type):
                import copy
                el = copy.deepcopy(ph._element)
                s.shapes._spTree.append(el)

    def dark(self, title, sub, notes, size=40, top=1.9):
        s = self.p.slides.add_slide(self.only)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(NAVY)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(.9), Inches(top), Inches(11.5), Inches(2.2)
        t.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
        t.text_frame.text = ""
        runs(t.text_frame.paragraphs[0], title, size, WHITE, True)
        self.text(s, .9, top + 2.5, 11.5, 2.4, sub, 22, "CADCFC", gap=14)
        s.notes_slide.notes_text_frame.text = notes.strip()
        self.n += 1
        return s

    def text(self, s, x, y, w, h, lines, size=18, color=INK, align="l", bold=False, bullet=False, gap=8, anchor="t"):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        for i, ln in enumerate([lines] if isinstance(lines, str) else lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment, p.space_after = AL[align], Pt(gap)
            if bullet:
                pr = p._p.get_or_add_pPr()
                pr.set("marL", "228600")
                pr.set("indent", "-228600")
                b = pr.makeelement(qn("a:buChar"), {"char": "•"})
                pr.append(b)
            runs(p, ln, size, color, bold)
        return tb

    def card(self, s, x, y, w, h, head, body, fill=TINT, size=16, head_size=20, head_color=NAVY, anchor="t"):
        r = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        r.adjustments[0] = .06
        r.fill.solid()
        r.fill.fore_color.rgb = rgb(fill)
        r.line.fill.background()
        r.shadow.inherit = False
        tf = r.text_frame
        tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE if anchor == "m" else MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_right = Inches(.22)
        tf.margin_top = tf.margin_bottom = Inches(.17)
        p = tf.paragraphs[0]
        p.alignment, p.space_after = PP_ALIGN.LEFT, Pt(6)
        runs(p, head, head_size, head_color, True)
        for ln in ([body] if body else []) if isinstance(body, str) else body:
            p = tf.add_paragraph()
            p.alignment, p.space_after = PP_ALIGN.LEFT, Pt(5)
            runs(p, ln, size)
        return r

    def stat(self, s, x, y, w, big, label, color=BLUE, size=54):
        self.text(s, x, y, w, .95, big, size, color, bold=True, anchor="b")
        self.text(s, x, y + 1.02, w, 1.1, label, 18, MUTED)

    def pic(self, s, name, x, y, w, h, alt):
        """Fit a picture into the box (x, y, w, h), keeping its ratio, centred."""
        path = ROOT / "figures" / name
        iw, ih = Image.open(path).size
        k = min(w / iw, h / ih)
        pw, ph = iw * k, ih * k
        p = s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
        p._element.nvPicPr.cNvPr.set("descr", alt)
        return p

    def table(self, s, x, y, w, head, rows, widths, size=14, row_h=.38, hi=()):
        t = s.shapes.add_table(len(rows) + 1, len(head), Inches(x), Inches(y), Inches(w), Inches(row_h * (len(rows) + 1))).table
        tp = t._tbl.tblPr
        tp.set("bandRow", "0")
        for j, v in enumerate(widths):
            t.columns[j].width = Inches(w * v / sum(widths))
        for i, row in enumerate([head] + rows):
            t.rows[i].height = Inches(row_h)
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(NAVY if i == 0 else TINT if i - 1 in hi else WHITE)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                c.margin_top = c.margin_bottom = Inches(.03)
                p = c.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                runs(p, str(v), size, WHITE if i == 0 else INK, i == 0)
        return t

    def save(self, path):
        self.p.save(path)
