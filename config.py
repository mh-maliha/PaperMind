"""Central configuration for PaperMind.

Values come from (in order of priority): environment variables, a `.env`
file, `data/settings.json` (written by the Settings page), then defaults.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("PAPERMIND_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = Path(os.getenv("PAPERMIND_DB", DATA_DIR / "papermind.db"))
SETTINGS_PATH = DATA_DIR / "settings.json"

for _d in (DATA_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = int(os.getenv("PAPERMIND_MAX_UPLOAD_MB", "50"))

# Public mode (for hosted deployments): every browser session gets its own private,
# temporary workspace, settings are never written to disk, and options that would let a
# visitor make the server contact arbitrary URLs or download arbitrary models are disabled.
PUBLIC_MODE = os.getenv("PAPERMIND_PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes", "on")
SESSIONS_DIR = DATA_DIR / "sessions"
SESSION_TTL_HOURS = float(os.getenv("PAPERMIND_SESSION_TTL_HOURS", "6"))

DEFAULT_CATEGORIES = [
    "Cybersecurity",
    "Artificial Intelligence",
    "Machine Learning",
    "Networking",
    "Software Engineering",
    "Data Science",
]


@dataclass
class LLMSettings:
    provider: str = "none"            # none | ollama | anthropic | openai
    model: str = ""
    base_url: str = ""                # Ollama host or OpenAI-compatible URL
    api_key: str = ""                 # never written to settings.json
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout: int = 120


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_backend: str = "auto"      # auto | chroma | local
    pdf_backend: str = "auto"         # auto | pymupdf | pdfplumber | pypdf
    enable_ocr: bool = True
    ocr_language: str = "eng"
    ocr_min_chars: int = 80           # pages with fewer extracted chars get OCR'd
    chunk_size: int = 1200            # characters
    chunk_overlap: int = 200
    retrieval_k: int = 6

    # ------------------------------------------------------------------
    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        if SETTINGS_PATH.exists() and not PUBLIC_MODE:
            try:
                raw = json.loads(SETTINGS_PATH.read_text())
                llm = raw.pop("llm", {})
                for k, v in raw.items():
                    if hasattr(s, k):
                        setattr(s, k, v)
                for k, v in llm.items():
                    if hasattr(s.llm, k) and k != "api_key":
                        setattr(s.llm, k, v)
            except (json.JSONDecodeError, OSError):
                pass
        # Environment overrides
        if os.getenv("PAPERMIND_LLM_PROVIDER"):
            s.llm.provider = os.environ["PAPERMIND_LLM_PROVIDER"]
        if os.getenv("PAPERMIND_LLM_MODEL"):
            s.llm.model = os.environ["PAPERMIND_LLM_MODEL"]
        if os.getenv("OLLAMA_HOST") and s.llm.provider == "ollama":
            s.llm.base_url = os.environ["OLLAMA_HOST"]
        if os.getenv("OPENAI_BASE_URL") and s.llm.provider == "openai" and not s.llm.base_url:
            s.llm.base_url = os.environ["OPENAI_BASE_URL"]
        key_env = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(s.llm.provider)
        if key_env and os.getenv(key_env):
            s.llm.api_key = os.environ[key_env]
        return s

    def save(self) -> None:
        if PUBLIC_MODE:                       # hosted: settings live only in the visitor's session
            return
        data = asdict(self)
        data["llm"].pop("api_key", None)      # keep secrets out of disk
        SETTINGS_PATH.write_text(json.dumps(data, indent=2))


def get_settings() -> Settings:
    return Settings.load()
