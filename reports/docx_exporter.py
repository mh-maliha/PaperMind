"""Render a Report to DOCX with python-docx."""
from __future__ import annotations

import io

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

from .pdf_exporter import STATUS_COLORS, STATUS_TEXT
from .report_builder import Report

ACCENT = RGBColor(0x1F, 0x4E, 0x79)


def _shade(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _rgb(hexstr: str) -> RGBColor:
    h = hexstr.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def export_docx(report: Report) -> bytes:
    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(11)
    for name, size in (("Heading 1", 15), ("Heading 2", 12.5)):
        styles[name].font.color.rgb = ACCENT
        styles[name].font.size = Pt(size)

    wide = any(b.kind == "table" and b.table is not None and len(b.table.columns) > 5 for b in report.blocks)
    sec = doc.sections[0]
    if wide:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2))

    t = doc.add_heading(report.title, level=0)
    for run in t.runs:
        run.font.color.rgb = ACCENT
    if report.subtitle:
        p = doc.add_paragraph(report.subtitle)
        p.runs[0].italic = True
        p.runs[0].font.color.rgb = RGBColor(0x77, 0x77, 0x77)

    for b in report.blocks:
        if b.kind == "heading":
            doc.add_heading(b.text, level=1 if b.level == 1 else 2)
        elif b.kind == "para":
            doc.add_paragraph(b.text)
        elif b.kind == "bullets":
            for x in b.items:
                doc.add_paragraph(str(x), style="List Bullet")
        elif b.kind == "evidence":
            for e in b.items:
                p = doc.add_paragraph(style="List Bullet")
                p.add_run(e.text)
                loc = []
                if b.level and e.paper_title:
                    loc.append(e.paper_title[:60])
                if e.page:
                    loc.append(f"p. {e.page}")
                if loc:
                    r = p.add_run(f" ({', '.join(loc)})")
                    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
                tag = p.add_run(f"  [{STATUS_TEXT.get(e.status, e.status)}]")
                tag.font.size = Pt(8.5)
                tag.bold = True
                tag.font.color.rgb = _rgb(STATUS_COLORS.get(e.status, "#333333"))
                if e.support and e.support != e.text:
                    s = doc.add_paragraph()
                    s.paragraph_format.left_indent = Cm(1.2)
                    r = s.add_run(f"Support: {e.support[:400]}")
                    r.italic = True
                    r.font.size = Pt(9)
                    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        elif b.kind == "table":
            df = b.table.copy()
            if not df.index.equals(pd.RangeIndex(len(df))):
                df.insert(0, "", df.index.astype(str))
            if b.text:
                cap = doc.add_paragraph(b.text)
                cap.runs[0].italic = True
                cap.runs[0].font.size = Pt(9)
            table = doc.add_table(rows=1, cols=len(df.columns))
            table.style = "Table Grid"
            for i, c in enumerate(df.columns):
                cell = table.rows[0].cells[i]
                cell.text = str(c)
                cell.paragraphs[0].runs[0].bold = True
                _shade(cell, "DCE6F0")
            for row in df.astype(str).values.tolist():
                cells = table.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = v
            for row in table.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.font.size = Pt(8.5 if len(df.columns) > 5 else 9.5)
            doc.add_paragraph()
        elif b.kind == "note":
            p = doc.add_paragraph()
            r = p.add_run(b.text)
            r.italic = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
