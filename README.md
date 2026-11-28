# 🧠 PaperMind: AI Research Assistant

PaperMind takes academic papers in PDF form and extracts, summarises, analyses, categorises and compares them. Every finding links back to **the page it came from**. The goal is to cut the time researchers spend reading and organising papers by hand.

It runs **fully offline and free**. A local LLM (Ollama) or an API model can be added for abstractive writing. Each sentence the model writes is checked against the paper and labelled ✅ *supported* or ⚠️ *unverified*.

```
PDF upload ─▶ PDF processing ─▶ NLP processing ─▶ AI analysis ─▶ Knowledge retrieval ─▶ Dashboard
             text · OCR ·        cleaning ·         summary · gaps ·   embeddings ·          insights · chat ·
             metadata            chunking · NER     comparison         ChromaDB · RAG        comparison · reports
```

---

## Features

| # | Module | What it does |
|---|--------|--------------|
| 01 | **Research Paper Manager** | Upload many PDFs at once. Extracts title, authors, year, venue, DOI/arXiv, abstract and keywords. Duplicates are caught by file hash *and* by title. Supports keyword and full-text semantic search, filters (category, collection, year), personal collections and editable metadata. |
| 02 | **AI Research Summarizer** | Structured summary with research objectives, problem statement, methodology, datasets used, experimental results and conclusions. Also gives a TL;DR, an overview and per-section summaries. Uses TextRank with section weighting and MMR. An optional LLM summary is verified claim by claim. |
| 03 | **Research Insight Extractor** | Finds research questions, proposed solutions, algorithms and models (50+ families), evaluation metrics *with their values* (e.g. `False positive rate 4.1% → 3.2%`), datasets (separating datasets **used** from those **only mentioned**, e.g. in future work), key findings, contributions and code links. |
| 04 | **Gap & Limitation Analyzer** | Lists ✍️ author-stated limitations and future directions, dataset limitations, methodological weaknesses and research opportunities. **Author-stated items are kept strictly separate from 🧠 AI hypotheses.** Every hypothesis carries the passage that triggered it. |
| 05 | **Paper Comparison** | Side-by-side view across objectives, methodology, datasets, algorithms, metrics, limitations and contributions. Also shows shared and unique datasets, methods and metrics, a metric table and a similarity heat-map. |
| 06 | **Research Chatbot** | Ask "What problem does this paper solve?", "What are its limitations?", "Which dataset was used?" or "How does it compare with paper B?". Answers use hybrid retrieval (BM25 + vectors) and cite **paper and page** with the supporting passage. |
| 07 | **Automatic Categorization** | Multi-label classification into Cybersecurity, AI, ML, Networking, Software Engineering, Data Science and your **own custom categories**. It combines a keyword lexicon with semantic similarity to each category's description. It also recommends topics and finds clusters across the library (topic map). |
| 08 | **Report Generator** | Individual paper reports, comparative literature reviews, research matrices and gap reports, exported as **PDF, DOCX or Markdown**. Research matrix also exports to Excel/CSV. References export to **BibTeX, RIS (Zotero/Mendeley/EndNote), CSV or Excel**. |

### Standout features

**A. Evidence-based analysis.** Every extracted item is an `Evidence` record with source paper, page, supporting text, category, confidence and a verification status:

| Status | Meaning |
|---|---|
| 📄 Extracted | Verbatim sentence from the paper |
| ✍️ Author-stated | The authors' own statement (e.g. a limitation they admit) |
| 🧠 AI hypothesis | PaperMind's inference; **never presented as the authors' claim** |
| ✅ Supported / ⚠️ Unverified | LLM output matched (or not) to a passage in the paper; numbers must also appear in the paper |

**B. Research Matrix Generator.** One row per paper: *Paper · Year · Category · Methodology · Dataset · Metrics · Key finding · Limitation*, with page references. It exports to Excel, CSV, PDF or DOCX.

**C. Research Gap Discovery.** Choose a topic (a category, a collection or hand-picked papers). PaperMind then finds:
- limitations that **recur across papers** (author-stated and AI themes ranked separately)
- **underexplored areas**: datasets proposed as future work that *no* paper in the set evaluates, metrics nobody reports (e.g. latency) and methods only one study uses
- **research directions**, ranked by how many papers support them, each with page-linked evidence

---

## Quick start

```bash
git clone <your-repo-url> PaperMind && cd PaperMind
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # or requirements-full.txt for semantic search (large download)
streamlit run app.py
```

Open http://localhost:8501. Go to **Upload Papers** and either drop in PDFs or click **Load sample papers** (four fictional papers for exploring).

### Optional components

| Component | Install | Without it |
|---|---|---|
| **Tesseract OCR** (scanned PDFs) | Windows: [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) and add it to PATH · macOS: `brew install tesseract` · Ubuntu: `sudo apt install tesseract-ocr` | Scanned pages produce little text, and the app warns you |
| **PyMuPDF** | in `requirements.txt` | pdfplumber, then pypdf |
| **Sentence Transformers + ChromaDB** | `pip install -r requirements-full.txt` (installs PyTorch; the first run downloads `all-MiniLM-L6-v2`, ~90 MB) | Local SQLite index with BM25 + hashed vectors (lexical, not semantic) |
| **Local LLM (Ollama)** | [ollama.com](https://ollama.com) then `ollama pull llama3.1`, and select it in **Settings** | Extractive NLP only; every feature still works |

Hardware for a local LLM: around 8 GB RAM for an 8B model (4-bit). Smaller models (`llama3.2:3b`, `phi3`) work on 8 GB laptops. API providers (OpenAI-compatible, Anthropic) can be set in Settings or `.env` (see `.env.example`).

---

## Project structure

```
PaperMind/
├── app.py                      # Streamlit entry point (st.navigation)
├── config.py                   # settings: env > .env > data/settings.json > defaults
├── pages/                      # dashboard, upload, library, analysis, comparison,
│                               # research_chat, research_gaps, report_generator, settings
├── assets/                     # logo, favicon, styles.css (design system components)
├── .streamlit/config.toml      # theme: colours, Inter font, radii, chart palette
├── core/
│   ├── pdf_processor.py        # PyMuPDF/pdfplumber/pypdf, two-column order, sections, page-mapped sentences
│   ├── ocr_processor.py        # Tesseract OCR for low-text pages
│   ├── metadata_extractor.py   # title (font size), authors, year, DOI, abstract, keyphrases (RAKE)
│   ├── text_cleaner.py         # de-hyphenation, header/footer removal, academic sentence splitter
│   ├── text_chunker.py         # sentence-aligned, section-bounded chunks with page numbers
│   └── schemas.py              # Evidence, Section, Sentence, Chunk, ProcessedDocument
├── ai_engine/
│   ├── summarizer.py           # TextRank + MMR structured summaries (+ verified LLM summary)
│   ├── insight_extractor.py    # RQs, solutions, algorithms, datasets, metric values, findings
│   ├── limitation_analyzer.py  # author-stated vs AI-hypothesis limitations, opportunities
│   ├── gap_analyzer.py         # cross-paper research gap discovery
│   ├── research_classifier.py  # multi-label categories, custom categories, topic clustering
│   ├── comparison_engine.py    # comparison table, research matrix, overlap, metrics
│   ├── embedding_engine.py     # Sentence Transformers, or hashed-vector fallback
│   ├── llm_client.py           # Ollama / OpenAI-compatible / Anthropic (stdlib only)
│   ├── verification.py         # matches LLM claims to paper sentences
│   └── pipeline.py             # orchestration: ingest, analyse, load bundles
├── rag/
│   ├── vector_store.py         # ChromaDB store, or local BM25 + vectors; reciprocal rank fusion
│   ├── retriever.py            # passage retrieval + best-sentence selection
│   └── chatbot.py              # intent routing, cited answers, LLM mode with verification
├── database/                   # SQLite schema, typed models, repository (all SQL lives here)
├── reports/                    # report model, PDF (ReportLab), DOCX (python-docx), BibTeX/RIS/Excel
├── utils/                      # validators, helpers, UI components (utils/ui.py), per-session workspaces
├── tests/                      # pytest suite + synthetic paper generator
└── data/                       # your papers, database and vector index (git-ignored)
```

## How the main pieces work

- **Section detection** recognises numbered, Roman-numeral and un-numbered headings and maps around 100 heading variants to canonical sections. Examples: "Threats to Validity" becomes `limitations`, and "IV. Proposed Method" becomes `methods`. Sub-sections fold into their parent section.
- **Page tracking.** Each sentence keeps the page where it starts, so summaries, insights, limitations, chunks and chat answers all cite pages.
- **Limitations.** Sentences are scored with weighted cue patterns (e.g. *"is limited to"*, *"may not generalize"*, *"threats to validity"*). They get a bonus in limitations and discussion sections and a penalty in related work, especially when criticising *other* people's methods. They are then categorised: Dataset, Generalisability, Methodology, Evaluation, Compute, Robustness, Ethics or Scope.
- **Reviewer hypotheses** are rule-based checks. Examples: single dataset, no variance or significance reporting, no code link, small sample, no ablation, legacy KDD-family benchmark, SMOTE before splitting, accuracy on imbalanced data.
- **Chat.** Questions are routed by intent. Structured questions are answered from the stored analysis (precise and page-cited), and everything else goes through hybrid retrieval. In LLM mode the model sees only the retrieved sources, must cite them, and its answer is checked against the paper.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests cover PDF processing (including two-column layout and OCR of an image-only PDF), metadata, summaries, insights, limitations, database, retrieval, chatbot, comparison, gap discovery, report exports, LLM integration against a mock Ollama server, a smoke test that runs every Streamlit page, and public-mode isolation between visitors. Sample PDFs are generated on the fly by `tests/sample_papers.py`.

## Deploying for public use

PaperMind is a Streamlit app, so it needs a host that keeps a Python server running (Vercel and Netlify
serverless functions can't run it). The simplest free option is **Streamlit Community Cloud**:

1. Push this folder to a GitHub repository (with `app.py` at the repository root).
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick the repository, branch `main`
   and main file `app.py`. Under **Advanced settings**, choose Python 3.12 and paste these secrets:
   ```toml
   PAPERMIND_PUBLIC_MODE = "true"
   ```
3. Deploy. `requirements.txt` installs the Python packages and `packages.txt` installs Tesseract for OCR.

**Public mode** (`PAPERMIND_PUBLIC_MODE=true`) is important for any shared deployment:

- each browser session gets its **own private library** (database, PDFs and index in a temporary folder), so
  visitors never see or delete each other's papers. Libraries are removed after
  `PAPERMIND_SESSION_TTL_HOURS` (default 6) hours of inactivity, and whenever the host restarts.
- settings are kept per session and never written to disk. Ollama and custom base URLs are disabled (the server
  never calls a visitor-supplied URL) and the embedding model can't be changed.
- visitors can add **their own** OpenAI/Anthropic key for the session. If you put a key in the host's secrets
  instead, every visitor uses it and you pay for their usage.

The hosted version uses the lightweight `requirements.txt` (lexical BM25 + hashed-vector search). Semantic search
needs PyTorch, which is too large for free hosting tiers.

PyMuPDF is licensed under AGPL-3.0. If you run PaperMind as a public web service with PyMuPDF installed, keep your
source code public (a public GitHub repository is enough), or remove `pymupdf` from `requirements.txt`. PaperMind
then falls back to pdfplumber.

## Known limitations of PaperMind itself

- The extraction is heuristic. It works best on papers with conventional section headings and may miss information in unusual layouts, tables or figures.
- Metric values are captured from running text, not from tables.
- Without Sentence Transformers, search and similarity are lexical (they match words, not meaning).
- OCR quality depends on scan quality, and equations are not interpreted.
- LLM verification checks that each claim matches a passage and that its numbers appear in the paper. It is a strong safeguard but not proof that a claim is correct.

## Roadmap ideas

Table extraction (e.g. Camelot) for metric tables · citation-graph analysis from reference lists · Zotero sync · cross-encoder re-ranking · multi-user mode.
