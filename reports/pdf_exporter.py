"""Render a Report to PDF with ReportLab."""
from __future__ import annotations

import io
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from core.schemas import Status

from .report_builder import Report

ACCENT = colors.HexColor("#1F4E79")
STATUS_COLORS = {
    Status.EXTRACTED: "#1F4E79", Status.AUTHOR_STATED: "#2E7D32", Status.HEURISTIC: "#B26A00",
    Status.AI_GENERATED: "#6A1B9A", Status.SUPPORTED: "#2E7D32", Status.UNVERIFIED: "#C62828",
}
STATUS_TEXT = {  # emoji-free labels (core PDF fonts lack emoji glyphs)
    Status.EXTRACTED: "Extracted", Status.AUTHOR_STATED: "Author-stated", Status.HEURISTIC: "AI hypothesis",
    Status.AI_GENERATED: "AI-generated", Status.SUPPORTED: "Supported by text", Status.UNVERIFIED: "Unverified",
}


def _clean(text: str) -> str:
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿️]", "", str(text))
    return escape(text).replace("\n", "<br/>")


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=ss["Title"], fontSize=18, leading=22, textColor=ACCENT, alignment=TA_LEFT),
        "sub": ParagraphStyle("S", parent=ss["Normal"], fontSize=9, textColor=colors.grey, spaceAfter=12),
        "h1": ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, textColor=ACCENT, spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("B", parent=ss["Normal"], fontSize=10, leading=13.5, spaceAfter=5),
        "small": ParagraphStyle("Sm", parent=ss["Normal"], fontSize=8, leading=10),
        "note": ParagraphStyle("N", parent=ss["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"),
                               spaceBefore=10, borderPadding=6, backColor=colors.HexColor("#F3F6F9")),
    }


def _ev_para(e, st, show_paper: bool) -> Paragraph:
    loc = []
    if show_paper and e.paper_title:
        loc.append(e.paper_title[:60])
    if e.page:
        loc.append(f"p. {e.page}")
    col = STATUS_COLORS.get(e.status, "#333333")
    txt = (f"{_clean(e.text)}"
           + (f" <font color='#666666'>({_clean(', '.join(loc))})</font>" if loc else "")
           + f" <font size='7.5' color='{col}'>[{STATUS_TEXT.get(e.status, e.status)}]</font>")
    if e.support and e.support != e.text:
        txt += f"<br/><font size='8' color='#666666'><i>Support: {_clean(e.support[:300])}</i></font>"
    return Paragraph(txt, st["body"])


def _table(df, st, width):
    df = df.copy()
    show_index = not df.index.equals(__import__("pandas").RangeIndex(len(df)))
    if show_index:
        df.insert(0, "", df.index.astype(str))
    header = [Paragraph(f"<b>{_clean(c)}</b>", st["small"]) for c in df.columns]
    rows = [[Paragraph(_clean(v), st["small"]) for v in r] for r in df.astype(str).values.tolist()]
    ncol = len(df.columns)
    # proportional widths from content length (bounded), so short columns like "Year" stay narrow
    lens = []
    for i, c in enumerate(df.columns):
        vals = [len(str(c))] + [len(str(v)) for v in df.iloc[:, i].tolist()]
        lens.append(min(60, max(6, sum(vals) / len(vals))))
    total = sum(lens)
    colw = [width * l_ / total for l_ in lens]
    t = Table([header] + rows, colWidths=colw, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F0")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0B7BF")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FB")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def export_pdf(report: Report, landscape_mode: bool | None = None) -> bytes:
    wide = any(b.kind == "table" and b.table is not None and len(b.table.columns) > 5 for b in report.blocks)
    pagesize = landscape(A4) if (landscape_mode if landscape_mode is not None else wide) else A4
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=pagesize, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title=report.title, author="PaperMind")
    st = _styles()
    width = pagesize[0] - 4 * cm
    story = [Paragraph(_clean(report.title), st["title"])]
    if report.subtitle:
        story.append(Paragraph(_clean(report.subtitle), st["sub"]))
    for b in report.blocks:
        if b.kind == "heading":
            story.append(Paragraph(_clean(b.text), st["h1"] if b.level == 1 else st["h2"]))
        elif b.kind == "para":
            story.append(Paragraph(_clean(b.text), st["body"]))
        elif b.kind == "bullets":
            story.append(ListFlowable([ListItem(Paragraph(_clean(x), st["body"]), leftIndent=10) for x in b.items],
                                      bulletType="bullet", start="•", leftIndent=12))
        elif b.kind == "evidence":
            story.append(ListFlowable([ListItem(_ev_para(e, st, bool(b.level)), leftIndent=10) for e in b.items],
                                      bulletType="bullet", start="•", leftIndent=12))
        elif b.kind == "table":
            if b.text:
                story.append(Paragraph(f"<i>{_clean(b.text)}</i>", st["small"]))
                story.append(Spacer(1, 3))
            story.append(_table(b.table, st, width))
            story.append(Spacer(1, 8))
        elif b.kind == "note":
            story.append(Paragraph(_clean(b.text), st["note"]))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.1 * cm, "PaperMind – AI Research Assistant")
        canvas.drawRightString(pagesize[0] - 2 * cm, 1.1 * cm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
