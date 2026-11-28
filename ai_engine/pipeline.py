"""End-to-end orchestration: PDF → processing → NLP → analysis → storage → index.

    PDF upload → PDF processing engine → NLP processing → AI analysis
              → knowledge retrieval (chunks + vectors) → dashboard
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from config import MAX_UPLOAD_MB, UPLOAD_DIR, Settings, get_settings
from core.metadata_extractor import extract_metadata
from core.pdf_processor import process_pdf
from core.schemas import ProcessedDocument, Sentence
from core.text_chunker import chunk_document
from database.repository import Repository, get_repository
from utils.helpers import sha256
from utils.validators import safe_filename, validate_pdf

from .comparison_engine import PaperBundle
from .embedding_engine import EmbeddingEngine, get_engine
from .insight_extractor import Insights, extract_insights
from .limitation_analyzer import LimitationReport, add_llm_critique, analyze_limitations
from .llm_client import LLMConfig, LLMError
from .research_classifier import classify, recommend_topics
from .summarizer import SummaryResult, add_abstractive, summarize

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]


@dataclass
class Services:
    repo: Repository
    settings: Settings
    engine: EmbeddingEngine
    store: object
    llm: LLMConfig
    upload_dir: Path = UPLOAD_DIR
    workspace: Path | None = None     # set in public mode: this session's private data folder

    @property
    def retriever(self):
        from rag.retriever import Retriever
        return Retriever(self.store, self.repo)


def get_services(settings: Settings | None = None, db_path=None, workspace: Path | None = None) -> Services:
    """Build the service bundle. With `workspace`, the database, uploads and vector index all
    live inside that folder (used to give each public visitor a private library)."""
    from rag.vector_store import get_vector_store
    settings = settings or get_settings()
    upload_dir, chroma_dir = UPLOAD_DIR, None
    if workspace is not None:
        workspace = Path(workspace)
        upload_dir, chroma_dir = workspace / "uploads", workspace / "chroma"
        upload_dir.mkdir(parents=True, exist_ok=True)
        db_path = db_path or workspace / "papermind.db"
    repo = get_repository(db_path)
    engine = get_engine(settings.embedding_model)
    store = get_vector_store(repo, engine, settings.vector_backend, persist_dir=str(chroma_dir) if chroma_dir else None)
    return Services(repo, settings, engine, store, LLMConfig.from_settings(settings.llm), upload_dir, workspace)


@dataclass
class IngestResult:
    paper_id: int | None
    title: str = ""
    duplicate: bool = False
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


def _noop(_p: float, _m: str) -> None:
    pass


def ingest_pdf(data: bytes, filename: str, svc: Services, progress: Progress | None = None,
               use_llm: bool = False) -> IngestResult:
    progress = progress or _noop
    v = validate_pdf(data, filename, max_mb=MAX_UPLOAD_MB)
    if not v.ok:
        return IngestResult(None, error=v.message)
    h = sha256(data)
    existing = svc.repo.find_by_hash(h)
    if existing:
        return IngestResult(existing.id, existing.title, duplicate=True)

    progress(0.1, "Extracting text")
    s = svc.settings
    try:
        doc = process_pdf(data, backend=s.pdf_backend, enable_ocr=s.enable_ocr, ocr_lang=s.ocr_language,
                          ocr_min_chars=s.ocr_min_chars)
    except Exception as exc:
        return IngestResult(None, error=f"Could not process {filename}: {exc}")
    warnings = []
    if doc.ocr_pages:
        warnings.append(f"OCR used on {len(doc.ocr_pages)} page(s): {doc.ocr_pages[:10]}")
    if len(doc.text.split()) < 200:
        warnings.append("Very little text was extracted. If this is a scanned PDF, install Tesseract to enable OCR.")

    progress(0.3, "Extracting metadata")
    meta = extract_metadata(doc)
    same = svc.repo.find_by_title(meta.title) if meta.title != "Untitled paper" else None
    if same:
        return IngestResult(same.id, same.title, duplicate=True,
                            warnings=["A paper with the same title is already in the library."])
    svc.upload_dir.mkdir(parents=True, exist_ok=True)
    path = svc.upload_dir / f"{h[:12]}_{safe_filename(filename)}"
    path.write_bytes(data)
    pid = svc.repo.add_paper(meta.to_dict(), filename, h, str(path))
    svc.repo.save_pages(pid, [(p.number, p.text, p.ocr) for p in doc.pages])

    run_analysis(pid, doc, meta.title, meta.abstract, meta.keywords, svc, progress, use_llm, warnings)
    progress(1.0, "Done")
    return IngestResult(pid, meta.title, warnings=warnings)


def run_analysis(pid: int, doc: ProcessedDocument, title: str, abstract: str, keywords: list[str], svc: Services,
                 progress: Progress | None = None, use_llm: bool = False, warnings: list[str] | None = None) -> None:
    progress = progress or _noop
    warnings = warnings if warnings is not None else []

    progress(0.4, "Chunking & indexing")
    chunks = [c.__dict__ for c in chunk_document(doc, svc.settings.chunk_size, svc.settings.chunk_overlap, pid)]
    svc.repo.save_chunks(pid, chunks)
    svc.store.add(pid, chunks)

    progress(0.55, "Extracting insights")
    insights = extract_insights(doc)
    progress(0.65, "Summarising")
    summary = summarize(doc, insights)
    progress(0.75, "Analysing limitations")
    limits = analyze_limitations(doc, insights)

    if use_llm and svc.llm.enabled:
        progress(0.8, f"Asking {svc.llm.label} for an abstractive summary")
        try:
            add_abstractive(summary, doc, title, svc.llm, pid)
            progress(0.88, "Asking the LLM for a reviewer critique")
            add_llm_critique(limits, doc, title, svc.llm, pid)
        except LLMError as exc:
            warnings.append(f"LLM step skipped: {exc}")

    progress(0.92, "Categorising")
    cats = [{"name": c.name, "description": c.description, "keywords": c.keywords} for c in svc.repo.list_categories()]
    scores = classify(title, abstract, keywords, doc.text, cats, svc.engine)
    svc.repo.set_paper_categories(pid, [(c.name, c.score) for c in scores], source="auto")
    info = {
        "backend": doc.backend, "ocr_pages": doc.ocr_pages, "sections": [s.key for s in doc.sections],
        "recommended_topics": recommend_topics(keywords, cats), "warnings": warnings,
        "category_evidence": {c.name: c.keyword_hits for c in scores},
        "sentences": [[s.text, s.page, s.section] for s in doc.sentences if s.section not in ("references",)],
    }
    svc.repo.save_analysis(pid, summary=summary.to_dict(), insights=insights.to_dict(),
                           limitations=limits.to_dict(), info=info)


def reanalyze(pid: int, svc: Services, use_llm: bool = False, progress: Progress | None = None) -> None:
    paper = svc.repo.get_paper(pid)
    if not paper:
        raise ValueError(f"Paper {pid} not found")
    data = Path(paper.file_path).read_bytes()
    s = svc.settings
    doc = process_pdf(data, backend=s.pdf_backend, enable_ocr=s.enable_ocr, ocr_lang=s.ocr_language,
                      ocr_min_chars=s.ocr_min_chars)
    run_analysis(pid, doc, paper.title, paper.abstract, paper.keywords, svc, progress, use_llm)


def delete_paper(pid: int, svc: Services) -> None:
    paper = svc.repo.get_paper(pid)
    if paper and paper.file_path:
        try:
            Path(paper.file_path).unlink(missing_ok=True)
        except OSError:
            pass
    svc.store.delete(pid)
    svc.repo.delete_paper(pid)


def load_bundle(repo: Repository, pid: int) -> PaperBundle | None:
    p = repo.get_paper(pid)
    a = repo.get_analysis(pid)
    if not p or not a:
        return None
    b = PaperBundle(
        id=p.id, title=p.title, authors=p.authors, year=p.year, categories=[c[0] for c in p.categories],
        summary=SummaryResult.from_dict(a.summary), insights=Insights.from_dict(a.insights),
        limitations=LimitationReport.from_dict(a.limitations), abstract=p.abstract,
    )
    # tag every piece of evidence with its source paper
    for e in _all_evidence(b):
        e.paper_id, e.paper_title = p.id, p.title
    return b


def _all_evidence(b: PaperBundle):
    s, i, l = b.summary, b.insights, b.limitations
    yield from ([s.tldr] if s.tldr else [])
    yield from s.overview
    yield from s.abstractive_claims
    for v in list(s.structured.values()) + list(s.by_section.values()):
        yield from v
    yield from i.research_questions + i.proposed_solutions + i.findings + i.contributions
    for ent in i.algorithms + i.metrics + i.datasets:
        yield ent.evidence
    yield from (l.stated + l.future_directions + l.dataset_limitations + l.methodological_weaknesses +
                l.opportunities + l.llm_claims)


def load_bundles(repo: Repository, ids: list[int]) -> list[PaperBundle]:
    return [b for b in (load_bundle(repo, i) for i in ids) if b]


def stored_sentences(repo: Repository, pid: int) -> list[Sentence]:
    a = repo.get_analysis(pid)
    if not a:
        return []
    return [Sentence(t, p, s, i) for i, (t, p, s) in enumerate(a.info.get("sentences", []))]


def run_llm_analysis(pid: int, svc: Services) -> list[str]:
    """Add LLM summary + critique to an already-analysed paper (keeps the extractive results)."""
    if not svc.llm.enabled:
        return ["No LLM configured — open Settings to connect Ollama or an API."]
    paper, a = svc.repo.get_paper(pid), svc.repo.get_analysis(pid)
    if not paper or not a:
        return ["Paper not found."]
    from core.pdf_processor import detect_sections, build_sentences
    from core.schemas import PageText
    pages = [PageText(n, t) for n, t in svc.repo.get_pages(pid)]
    doc = ProcessedDocument(pages=pages)
    doc.sections = detect_sections(pages)
    doc.sentences = build_sentences(pages, doc.sections)
    summary = SummaryResult.from_dict(a.summary)
    limits = LimitationReport.from_dict(a.limitations)
    try:
        add_abstractive(summary, doc, paper.title, svc.llm, pid)
        add_llm_critique(limits, doc, paper.title, svc.llm, pid)
    except LLMError as exc:
        return [f"LLM error: {exc}"]
    svc.repo.save_analysis(pid, summary=summary.to_dict(), limitations=limits.to_dict())
    return []
