"""Fetch open project datasets into gitignored `data/` (run once per machine).

Datasets (all public on Hugging Face, no login or extra pip packages required):
- resumes_pdf:       d4rk3r/resumes-raw-pdf (MIT, raw IT .pdf resumes)
- synthetic_resumes: michaelozon/candidate-matching-synthetic (resumes split -> .jsonl)
- hf_tech_jobs:      minmaxxxer/job-postings-with-salaries-2026-10 (real tech ads -> .jsonl)

Usage (from repo root):
    python -m extraction.fetch_datasets
    python -m extraction.fetch_datasets --only resumes_pdf --pdf-limit 10
    python -m extraction.fetch_datasets --force
"""
import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

USER_AGENT = "diplomski-projekt/1.0"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_TREE_API = "https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}"
HF_RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

DEFAULT_LIMITS = {"resumes_pdf": 20, "synthetic_resumes": 200, "hf_tech_jobs": 500}
_TRANSIENT = (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException)


def _positive_int(value: int | str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"limit must be > 0, got {value!r}")
    return n


def _require_positive(limit: int) -> None:
    if limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")


def _http_get(url: str, timeout: int = 30, retries: int = 2) -> bytes:
    """GET bytes from `url` with small backoff on transient errors (5xx / 429 / network)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if attempt == retries or (exc.code < 500 and exc.code != 429):
                raise
            time.sleep(1.5 * (attempt + 1))
        except _TRANSIENT:
            if attempt == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int, page_size: int = 100):
    """Yield up to `limit` row dicts from Hugging Face's Datasets Server API."""
    fetched = 0
    while fetched < limit:
        length = min(page_size, limit - fetched)
        params = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": fetched, "length": length}
        )
        payload = json.loads(_http_get(f"{HF_ROWS_API}?{params}").decode("utf-8"))
        rows = payload.get("rows") or []
        if not rows:
            break
        for item in rows[:length]:
            yield item["row"]
        fetched += min(len(rows), length)
        if len(rows) < length:
            break


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_jsonl_atomic(path: Path, records) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        if count == 0:
            raise RuntimeError(f"Upstream returned 0 rows for {path.name}")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return count


def _str_id(value) -> str:
    return "" if value is None else str(value)


def format_synthetic_resume(row: dict) -> dict:
    """Render a synthetic resume row into CV text while preserving source labels."""
    skills = row.get("skills") or []
    bullets = row.get("experience_bullets") or []
    headline = " ".join(p for p in (row.get("seniority"), row.get("role")) if p).strip()
    parts = [headline]
    if row.get("summary"):
        parts.append(str(row["summary"]).strip())
    if row.get("education"):
        parts.append(f"Education: {row['education']}")
    if row.get("years_experience") is not None:
        parts.append(f"Experience: {row['years_experience']} years")
    if skills:
        parts.append("Skills: " + ", ".join(str(s) for s in skills))
    if bullets:
        parts.append("Highlights:\n" + "\n".join(f"- {b}" for b in bullets))
    return {
        "id": _str_id(row.get("resume_id")),
        "text": "\n".join(p for p in parts if p),
        "labels": {
            "role": row.get("role"),
            "seniority": row.get("seniority"),
            "years_experience": row.get("years_experience"),
            "education": row.get("education"),
            "skills": skills,
        },
    }


def format_tech_job(row: dict) -> dict:
    """Render a tech job row into full job-ad text while preserving source labels."""
    header = [h for h in (
        f"Title: {row['title']}" if row.get("title") else None,
        f"Company: {row['company']}" if row.get("company") else None,
        f"Location: {row['location']}" if row.get("location") else None,
        f"Work mode: {row['workplace_type']}" if row.get("workplace_type") else None,
        f"Salary: {row['salary_text']}" if row.get("salary_text") else None,
    ) if h]
    desc = (row.get("description") or "").strip()
    sections = ["\n".join(header), desc]
    text = "\n\n".join(s for s in sections if s)
    return {
        "id": _str_id(row.get("job_id")),
        "text": text,
        "labels": {
            "title": row.get("title"),
            "company": row.get("company"),
            "country_code": row.get("country_code"),
            "workplace_type": row.get("workplace_type"),
            "employment_type": row.get("employment_type"),
            "seniority": row.get("seniority"),
            "salary_text": row.get("salary_text"),
        },
    }


def fetch_resumes_pdf(out_dir: Path, limit: int = 20, force: bool = False) -> Path:
    """Download raw IT .pdf resumes from d4rk3r/resumes-raw-pdf into `out_dir/resumes_pdf`."""
    _require_positive(limit)
    target = out_dir / "resumes_pdf"
    existing = [p for p in target.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"] if target.exists() else []
    if not force and len(existing) >= limit:
        print(f"[skip] resumes_pdf: {len(existing)} PDFs already in {target}")
        return target

    repo = "d4rk3r/resumes-raw-pdf"
    tree = json.loads(_http_get(HF_TREE_API.format(repo=repo, subdir="it-domain")).decode("utf-8"))
    pdfs = sorted(e["path"] for e in tree if e.get("type") == "file" and e["path"].lower().endswith(".pdf"))
    downloaded = 0
    for rel_path in pdfs[:limit]:
        dest = target / PurePosixPath(rel_path).name
        if dest.exists() and not force:
            continue
        url = HF_RESOLVE_URL.format(repo=repo, path=urllib.parse.quote(rel_path, safe="/"))
        _write_bytes_atomic(dest, _http_get(url))
        downloaded += 1
    print(f"[ok] resumes_pdf: downloaded {downloaded} PDF(s) to {target}")
    return target


def _fetch_jsonl_dataset(name: str, out_file: Path, dataset: str, config: str, split: str,
                         formatter, limit: int, force: bool) -> Path:
    _require_positive(limit)
    if out_file.exists() and out_file.stat().st_size > 0 and not force:
        print(f"[skip] {name}: already exists at {out_file}")
        return out_file
    rows = _fetch_hf_rows(dataset, config, split, limit)
    count = _write_jsonl_atomic(out_file, (formatter(r) for r in rows))
    print(f"[ok] {name}: wrote {count} record(s) to {out_file}")
    return out_file


def fetch_synthetic_resumes(out_dir: Path, limit: int = 200, force: bool = False) -> Path:
    return _fetch_jsonl_dataset(
        "synthetic_resumes", out_dir / "synthetic" / "resumes.jsonl",
        "michaelozon/candidate-matching-synthetic", "default", "resumes",
        format_synthetic_resume, limit, force,
    )


def fetch_hf_tech_jobs(out_dir: Path, limit: int = 500, force: bool = False) -> Path:
    return _fetch_jsonl_dataset(
        "hf_tech_jobs", out_dir / "hf_tech_jobs" / "jobs.jsonl",
        "minmaxxxer/job-postings-with-salaries-2026-10", "default", "train",
        format_tech_job, limit, force,
    )


DATASETS = {
    "resumes_pdf": fetch_resumes_pdf,
    "synthetic_resumes": fetch_synthetic_resumes,
    "hf_tech_jobs": fetch_hf_tech_jobs,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download public datasets into gitignored data/")
    parser.add_argument("--only", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--pdf-limit", type=_positive_int, default=DEFAULT_LIMITS["resumes_pdf"])
    parser.add_argument("--synthetic-limit", type=_positive_int, default=DEFAULT_LIMITS["synthetic_resumes"])
    parser.add_argument("--jobs-limit", type=_positive_int, default=DEFAULT_LIMITS["hf_tech_jobs"])
    parser.add_argument("--force", action="store_true", help="re-download even if files already exist")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    limits = {
        "resumes_pdf": args.pdf_limit,
        "synthetic_resumes": args.synthetic_limit,
        "hf_tech_jobs": args.jobs_limit,
    }
    for name in args.only:
        DATASETS[name](args.out_dir, limit=limits[name], force=args.force)


if __name__ == "__main__":
    main()
