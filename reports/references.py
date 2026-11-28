"""Export references and paper metadata (BibTeX, RIS, CSV, Excel)."""
from __future__ import annotations

import io

import pandas as pd

from utils.helpers import cite_key


def _bib_escape(s: str) -> str:
    return str(s).replace("{", "\\{").replace("}", "\\}").replace("&", "\\&").replace("%", "\\%")


def to_bibtex(papers) -> str:
    entries = []
    keys = set()
    for p in papers:
        key = cite_key(p.authors, p.year, p.title)
        base, n = key, 1
        while key in keys:
            n += 1
            key = f"{base}{n}"
        keys.add(key)
        fields = {"title": p.title, "author": " and ".join(p.authors) or "Unknown", "year": p.year,
                  "journal" if p.venue and "journal" in p.venue.lower() else "booktitle": p.venue,
                  "doi": p.doi, "eprint": p.arxiv_id, "archivePrefix": "arXiv" if p.arxiv_id else None,
                  "keywords": ", ".join(p.keywords[:8]) if p.keywords else None,
                  "abstract": p.abstract[:1500] if p.abstract else None}
        kind = "article" if (p.venue and "journal" in p.venue.lower()) else ("misc" if not p.venue else "inproceedings")
        body = ",\n".join(f"  {k} = {{{_bib_escape(v)}}}" for k, v in fields.items() if v)
        entries.append(f"@{kind}{{{key},\n{body}\n}}")
    return "\n\n".join(entries) + "\n"


def to_ris(papers) -> str:
    out = []
    for p in papers:
        lines = ["TY  - JOUR" if p.venue and "journal" in (p.venue or "").lower() else "TY  - CONF", f"TI  - {p.title}"]
        lines += [f"AU  - {a}" for a in p.authors]
        if p.year:
            lines.append(f"PY  - {p.year}")
        if p.venue:
            lines.append(f"T2  - {p.venue}")
        if p.doi:
            lines.append(f"DO  - {p.doi}")
        for k in p.keywords[:8]:
            lines.append(f"KW  - {k}")
        if p.abstract:
            lines.append(f"AB  - {p.abstract[:1500]}")
        lines.append("ER  - ")
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def metadata_frame(papers) -> pd.DataFrame:
    return pd.DataFrame([{
        "ID": p.id, "Title": p.title, "Authors": "; ".join(p.authors), "Year": p.year, "Venue": p.venue,
        "DOI": p.doi, "arXiv": p.arxiv_id, "Categories": "; ".join(c[0] for c in p.categories),
        "Collections": "; ".join(p.collections), "Keywords": "; ".join(p.keywords), "Pages": p.n_pages,
        "References": p.n_references, "File": p.filename, "Added": p.added_at, "Notes": p.notes,
    } for p in papers])


def to_csv(papers) -> bytes:
    return metadata_frame(papers).to_csv(index=False).encode("utf-8")


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=not df.index.equals(pd.RangeIndex(len(df))))
            ws = xw.sheets[name[:31]]
            for col in ws.columns:
                width = min(60, max(10, max(len(str(c.value or "")) for c in col[:50]) + 2))
                ws.column_dimensions[col[0].column_letter].width = width
            ws.freeze_panes = "B2"
    return buf.getvalue()
