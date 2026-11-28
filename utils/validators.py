"""Input validation for uploads and user-provided values."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

PDF_MAGIC = b"%PDF-"


@dataclass
class ValidationResult:
    ok: bool
    message: str = ""


def validate_pdf(data: bytes, filename: str = "", max_mb: int = 50) -> ValidationResult:
    if not data:
        return ValidationResult(False, f"{filename or 'File'} is empty.")
    if len(data) > max_mb * 1024 * 1024:
        return ValidationResult(False, f"{filename} is larger than {max_mb} MB.")
    if not data[:1024].lstrip().startswith(PDF_MAGIC) and PDF_MAGIC not in data[:1024]:
        return ValidationResult(False, f"{filename} does not look like a PDF.")
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    return ValidationResult(False, f"{filename} is password-protected.")
            except Exception:
                return ValidationResult(False, f"{filename} is password-protected.")
        if len(reader.pages) == 0:
            return ValidationResult(False, f"{filename} has no pages.")
    except ImportError:
        pass
    except Exception as exc:
        return ValidationResult(False, f"{filename} could not be opened: {exc}")
    return ValidationResult(True)


def safe_filename(name: str, max_len: int = 120) -> str:
    name = re.sub(r"[^\w.\- ]+", "_", name).strip(" .")
    return (name or "paper.pdf")[:max_len]


def validate_category_name(name: str) -> ValidationResult:
    name = name.strip()
    if not 2 <= len(name) <= 60:
        return ValidationResult(False, "Category name must be 2–60 characters.")
    if not re.match(r"^[\w &/+\-.,()]+$", name):
        return ValidationResult(False, "Category name contains unsupported characters.")
    return ValidationResult(True)
