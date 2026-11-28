"""Shared fixtures. Uses a throw-away data directory so tests never touch real data."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="papermind_test_")
os.environ["PAPERMIND_DATA_DIR"] = _TMP          # must be set before `config` is imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from tests.sample_papers import PAPERS, build_pdf  # noqa: E402


@pytest.fixture(scope="session")
def sample_pdfs() -> dict[str, bytes]:
    return {p["slug"]: build_pdf(p) for p in PAPERS}


@pytest.fixture(scope="session")
def processed(sample_pdfs):
    from core.pdf_processor import process_pdf
    return {slug: process_pdf(data) for slug, data in sample_pdfs.items()}


@pytest.fixture(scope="session")
def svc(sample_pdfs, tmp_path_factory):
    from ai_engine.pipeline import get_services, ingest_pdf
    db = tmp_path_factory.mktemp("db") / "test.db"
    s = get_services(db_path=db)
    s.ids = {}
    for slug, data in sample_pdfs.items():
        res = ingest_pdf(data, f"{slug}.pdf", s)
        assert res.error is None, res.error
        s.ids[slug] = res.paper_id
    return s
