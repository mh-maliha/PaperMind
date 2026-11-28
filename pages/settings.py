"""Settings: LLM provider, embeddings, search, OCR, chunking, system status."""
import shutil

import streamlit as st

from ai_engine.llm_client import DEFAULT_MODELS, LLMConfig, health_check, list_ollama_models
from config import DATA_DIR, DB_PATH, PUBLIC_MODE, SESSION_TTL_HOURS, get_settings
from core.ocr_processor import is_available as ocr_ok
from core.pdf_processor import available_backends
from utils.ui import page_header, reset_services, section, services

svc = services()
# Public mode: settings belong to this browser session only and are never written to disk.
s = svc.settings if PUBLIC_MODE else get_settings()
page_header("Settings", "Language model, document processing, search and system status.", eyebrow="System")
if PUBLIC_MODE:
    st.info(f"**Public demo.** Your papers and settings are private to this browser session and are deleted "
            f"after {SESSION_TTL_HOURS:g} hours of inactivity. Don't upload confidential documents.", icon=":material/lock:")

# ---------------------------------------------------------------- LLM
section("Language model", "Optional. Adds AI-written summaries, critiques and chat answers.")
if PUBLIC_MODE:
    st.caption("PaperMind works fully without an LLM. To add AI-written summaries and chat answers, paste your own "
               "OpenAI or Anthropic API key. It is kept only in this browser session's memory and is never saved.")
    providers = ["none", "openai", "anthropic"]
else:
    st.caption("PaperMind works fully offline without an LLM. A local model via Ollama is free and keeps papers on your "
               "machine; API providers are optional. Expect ~8 GB RAM for an 8B model.")
    providers = ["none", "ollama", "openai", "anthropic"]
labels = {"none": "Off (extractive NLP only)", "ollama": "Ollama (local, free)",
          "openai": "OpenAI" if PUBLIC_MODE else "OpenAI-compatible (OpenAI, LM Studio, vLLM…)",
          "anthropic": "Anthropic API"}
prov = st.selectbox("Provider", providers, index=providers.index(s.llm.provider) if s.llm.provider in providers else 0,
                    format_func=labels.get)
model, base_url, api_key = s.llm.model, s.llm.base_url, s.llm.api_key
if prov == "ollama":
    base_url = st.text_input("Ollama host", s.llm.base_url or "http://localhost:11434")
    found = list_ollama_models(base_url)
    if found:
        model = st.selectbox("Model", found, index=found.index(s.llm.model) if s.llm.model in found else 0)
    else:
        st.caption("Couldn't list models — is Ollama running? Install from ollama.com, then `ollama pull llama3.1`.")
        model = st.text_input("Model", s.llm.model or DEFAULT_MODELS["ollama"])
elif prov in ("openai", "anthropic"):
    default_model = s.llm.model if s.llm.provider == prov and s.llm.model else DEFAULT_MODELS[prov]
    model = st.text_input("Model", default_model)
    if PUBLIC_MODE:
        base_url = ""                  # official endpoints only: the server never calls visitor-supplied URLs
    elif prov == "openai":
        base_url = st.text_input("Base URL (leave empty for api.openai.com)", s.llm.base_url,
                                 placeholder="http://localhost:1234/v1 for LM Studio")
    key_help = ("Kept only in this browser session's memory." if PUBLIC_MODE else
                "Kept only for this session. To persist it, set OPENAI_API_KEY / ANTHROPIC_API_KEY in a .env file.")
    api_key = st.text_input("API key", type="password", value="", help=key_help)
    api_key = api_key or (s.llm.api_key if s.llm.provider == prov else "")
c1, c2 = st.columns(2)
temperature = c1.slider("Temperature", 0.0, 1.0, float(s.llm.temperature), 0.05)
max_tokens = c2.number_input("Max output tokens", 200, 8000, int(s.llm.max_tokens), 100)

if st.button("Test connection", disabled=prov == "none", icon=":material/network_check:"):
    cfg = LLMConfig(prov, api_key, model, base_url, temperature, int(max_tokens), 60)
    with st.spinner("Contacting model…"):
        ok, msg = health_check(cfg)
    (st.success if ok else st.error)(f"{'Connected' if ok else 'Failed'}: {msg}")

# ---------------------------------------------------------------- processing
section("Document processing", "PDF extraction, OCR and how text is split for search.")
backends = available_backends()
c1, c2 = st.columns(2)
pdf_backend = c1.selectbox("PDF engine", ["auto"] + backends,
                           index=(["auto"] + backends).index(s.pdf_backend) if s.pdf_backend in ["auto"] + backends else 0)
enable_ocr = c2.toggle("OCR scanned pages (Tesseract)", value=s.enable_ocr, disabled=not ocr_ok())
if not ocr_ok():
    c2.caption("Tesseract not found. Install it and `pip install pytesseract` to enable OCR.")
ocr_lang = c2.text_input("OCR language(s)", s.ocr_language, help="Tesseract codes, e.g. eng, eng+deu")
c1, c2, c3 = st.columns(3)
chunk_size = c1.number_input("Chunk size (chars)", 300, 4000, int(s.chunk_size), 100)
chunk_overlap = c2.number_input("Chunk overlap (chars)", 0, 1000, int(s.chunk_overlap), 50)
retrieval_k = c3.number_input("Passages per answer", 2, 20, int(s.retrieval_k))

section("Search & embeddings")
c1, c2 = st.columns(2)
# In public mode the model is fixed so visitors can't make the server download arbitrary models.
emb_model = c1.text_input("Sentence-Transformers model", s.embedding_model, disabled=PUBLIC_MODE)
vector_backend = c2.selectbox("Vector store", ["auto", "chroma", "local"],
                              index=["auto", "chroma", "local"].index(s.vector_backend))

if st.button("Save settings", type="primary", icon=":material/save:"):
    s.llm.provider, s.llm.model, s.llm.base_url = prov, model, base_url
    s.llm.temperature, s.llm.max_tokens = temperature, int(max_tokens)
    s.pdf_backend, s.enable_ocr, s.ocr_language = pdf_backend, enable_ocr, ocr_lang
    s.chunk_size, s.chunk_overlap, s.retrieval_k = int(chunk_size), int(chunk_overlap), int(retrieval_k)
    s.vector_backend = vector_backend
    if not PUBLIC_MODE:
        s.embedding_model = emb_model
    if PUBLIC_MODE:
        s.llm.api_key = api_key if prov != "none" else ""
        st.session_state["_pm_settings"] = s
    else:
        s.save()
        if api_key:
            import os
            os.environ["ANTHROPIC_API_KEY" if prov == "anthropic" else "OPENAI_API_KEY"] = api_key
    reset_services()
    st.success("Saved. New uploads use these settings; use Re-analyse on a paper to apply chunking changes.")
    st.rerun()

# ---------------------------------------------------------------- status
section("System status", "What is installed and active in this environment.")


def _has(mod: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(mod) is not None


rows = [
    ("PDF engines", ", ".join(backends) or "none"),
    ("PyMuPDF", "✅" if (_has("pymupdf") or _has("fitz")) else "➖ not installed (pdfplumber used)"),
    ("Tesseract OCR", "✅" if ocr_ok() else "➖ not available"),
    ("Embeddings", f"{svc.engine.backend}" + ("" if svc.engine.is_semantic else " (install sentence-transformers for semantic search)")),
    ("Vector store", svc.store.backend),
    ("ChromaDB", "✅" if _has("chromadb") else "➖ not installed (local index used)"),
    ("LLM", svc.llm.label),
]
if not PUBLIC_MODE:
    rows.append(("Database", str(DB_PATH)))
st.table({"Component": [r[0] for r in rows], "Status": [r[1] for r in rows]})

with st.expander("Danger zone", icon=":material/warning:"):
    if PUBLIC_MODE:
        st.caption("Deletes the papers, analyses and search index in this browser session.")
        if st.checkbox("I understand this deletes all my papers in this session"):
            if st.button("Delete my data", type="primary"):
                from utils.workspace import delete_workspace
                reset_services()
                delete_workspace(st.session_state.pop("_pm_workspace", None))
                st.success("Your data was deleted.")
                st.rerun()
    else:
        st.caption(f"Data folder: {DATA_DIR}")
        if st.checkbox("I understand this deletes all papers, analyses and indexes"):
            if st.button("Delete all data", type="primary"):
                svc.repo.close()
                for p in (DB_PATH, DB_PATH.with_suffix(".db-wal"), DB_PATH.with_suffix(".db-shm")):
                    p.unlink(missing_ok=True)
                shutil.rmtree(DATA_DIR / "uploads", ignore_errors=True)
                shutil.rmtree(DATA_DIR / "chroma", ignore_errors=True)
                (DATA_DIR / "uploads").mkdir(exist_ok=True)
                reset_services()
                st.success("All data deleted.")
                st.rerun()
