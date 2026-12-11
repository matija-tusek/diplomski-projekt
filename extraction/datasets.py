"""Load raw documents (CVs or job ads) from a file or folder.

Supported inputs:
- a single .txt, .pdf, or .docx file      -> one document, id = file name without extension
- a folder of .txt / .pdf / .docx files   -> one document per file (skips empty/scanned files)
- .csv / .json (list of objects) / .jsonl -> one document per row; pick columns with
  `text_column` and `id_column` (row number if no id column)

Datasets are never committed (see the root .gitignore); put them under data/.
"""
import csv
import json
import re
import sys
from pathlib import Path

MIN_EXTRACTED_CHARS = 20


def _normalize_text(text: str) -> str:
    """Normalize line endings and excess horizontal whitespace while preserving line structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _read_txt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1250")


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return _normalize_text("\n\n".join(p for p in pages if p.strip()))


def _read_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    chunks = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                chunks.append(" | ".join(dict.fromkeys(cells)))
    return _normalize_text("\n".join(chunks))


_FILE_READERS = {
    ".txt": _read_txt,
    ".pdf": _read_pdf,
    ".docx": _read_docx,
}


def read_document_file(path: Path) -> str:
    """Read raw text from a supported single document (.txt, .pdf, .docx)."""
    reader = _FILE_READERS.get(path.suffix.lower())
    if reader is None:
        supported = ", ".join(sorted(_FILE_READERS))
        raise ValueError(f"Unsupported file type: {path.suffix} (use {supported}, .csv, .json or .jsonl)")
    return reader(path)


def _rows(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))  # job ads can be long
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
    elif suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list of objects in {path}")
        yield from data
    else:
        raise ValueError(f"Unsupported file type: {path.suffix} (use .txt, .pdf, .docx, .csv, .json or .jsonl)")


def _has_enough_text(text: str) -> bool:
    return sum(1 for ch in text if not ch.isspace()) >= MIN_EXTRACTED_CHARS


def _iter_folder(folder: Path):
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _FILE_READERS)
    for f in files:
        try:
            text = read_document_file(f)
        except Exception as exc:
            print(f"[warn] skipping unreadable file {f.name}: {exc}", file=sys.stderr)
            continue
        if not _has_enough_text(text):
            print(f"[warn] skipping empty/scanned file {f.name} (<{MIN_EXTRACTED_CHARS} chars)", file=sys.stderr)
            continue
        yield f.stem, text


def load_documents(path, text_column="text", id_column=None, limit=None):
    """Yield (doc_id, text) pairs."""
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")
    if path.is_dir():
        docs = _iter_folder(path)
    elif path.suffix.lower() in _FILE_READERS:
        text = read_document_file(path)
        if not _has_enough_text(text):
            raise ValueError(f"Insufficient extractable text in {path} (<{MIN_EXTRACTED_CHARS} chars; scanned/empty?)")
        docs = iter([(path.stem, text)])
    else:
        docs = _table_documents(path, text_column, id_column)

    for i, (doc_id, text) in enumerate(docs):
        if limit is not None and i >= limit:
            break
        yield doc_id, text


def _table_documents(path: Path, text_column: str, id_column: str | None):
    for i, row in enumerate(_rows(path)):
        if text_column not in row:
            raise KeyError(f"Column '{text_column}' not found. Available: {', '.join(row)}")
        if id_column and id_column not in row:
            raise KeyError(f"ID column '{id_column}' not found. Available: {', '.join(row)}")
        text = row[text_column]
        if not text or not str(text).strip():
            continue
        raw_id = row[id_column] if id_column else None
        doc_id = str(raw_id) if raw_id is not None and str(raw_id).strip() else str(i)
        yield doc_id, str(text)
