"""Command line: extract CandidateProfiles / JobProfiles from a file, folder or dataset.

Examples (run from the repo root):
    python -m extraction.cli cv  data/resumes_pdf/some_cv.pdf --preferences prefs.json
    python -m extraction.cli cv  data/resumes_pdf/ --limit 10 --resume
    python -m extraction.cli job data/hf_tech_jobs/jobs.jsonl --id-column id --limit 50 --resume

One document   -> output/<id>.json
Many documents -> output/<cv|job>_profiles.jsonl (streamed one profile per line)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from .datasets import load_documents
from .extractor import MODEL, extract_candidate, extract_job, validate_preferences_override


def _entity_id(kind: str, doc_id: str) -> str:
    prefix = "cand_" if kind == "cv" else "job_"
    return doc_id if doc_id.startswith(prefix) else f"{prefix}{doc_id}"


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "doc"


def _load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = obj.get("candidate_id") or obj.get("job_id")
            if eid:
                done.add(eid)
    return done


def _load_preferences(path: Path | None) -> dict | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return validate_preferences_override(data)


def _print_doc_report(doc_id: str, elapsed: float, report: dict) -> None:
    print(f"- {doc_id}: {elapsed:.1f}s, evidence found "
          f"{report['evidence_found']}, dropped {len(report['dropped'])}")
    for d in report["dropped"]:
        print(f"    dropped {d['item']!r}: quote not in source: {d['quote']!r}")


def _print_summary(out: Path, total_found: int, total_dropped: int, failed: int = 0) -> None:
    grounded = total_found / (total_found + total_dropped) if total_found + total_dropped else 1.0
    print(f"Evidence grounded: {total_found}/{total_found + total_dropped} ({grounded:.0%})"
          + (f", failed: {failed}" if failed else "") + f". Saved to {out}")


def run(kind, doc_id, text, dataset, *, preferences=None, model=None, retries=2):
    eid = _entity_id(kind, doc_id)
    if kind == "cv":
        return extract_candidate(text, eid, preferences_override=preferences, model=model, retries=retries)
    return extract_job(text, eid, dataset, model=model, retries=retries)


def _record_error(errors_path: Path | None, doc_id: str, exc: Exception) -> None:
    print(f"- {doc_id}: FAILED ({type(exc).__name__}: {exc})", file=sys.stderr)
    if errors_path:
        errors_path.parent.mkdir(parents=True, exist_ok=True)
        with errors_path.open("a", encoding="utf-8", newline="\n") as ef:
            ef.write(json.dumps({"doc_id": doc_id, "error": f"{type(exc).__name__}: {exc}"}) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Group 1: LLM extraction to schema v1.0")
    parser.add_argument("kind", choices=["cv", "job"])
    parser.add_argument("input", type=Path, help=".txt/.pdf/.docx file, folder, or .csv/.json/.jsonl")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--id-column")
    parser.add_argument("--dataset", help="dataset name stored in JobProfile.source (default: input file name)")
    parser.add_argument("--limit", type=int, help="maximum number of pending documents to extract")
    parser.add_argument("--out", type=Path, help="output file (default under output/)")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model name (default: {MODEL})")
    parser.add_argument("--retries", type=int, default=2, help="retries per document on LLM error (>= 0)")
    parser.add_argument("--preferences", type=Path, help="JSON file of manual candidate preferences overlay")
    parser.add_argument("--resume", action="store_true", help="skip IDs already written to JSONL output")
    parser.add_argument("--errors", type=Path, help="optional JSONL path to log failed documents")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.preferences and args.kind != "cv":
        parser.error("--preferences is only valid for 'cv'")
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be >= 0")

    preferences = _load_preferences(args.preferences)
    dataset = args.dataset or args.input.stem
    all_docs = list(load_documents(args.input, args.text_column, args.id_column))
    if not all_docs:
        sys.exit("No documents found.")

    is_jsonl_out = bool(args.out and args.out.suffix.lower() == ".jsonl")
    single_mode = len(all_docs) == 1 and not args.resume and not is_jsonl_out
    if single_mode:
        if args.limit == 0:
            return
        doc_id, text = all_docs[0]
        print(f"Model {args.model}: extracting 1 {args.kind} document")
        t0 = time.perf_counter()
        profile, report = run(args.kind, doc_id, text, dataset,
                              preferences=preferences, model=args.model, retries=args.retries)
        eid = profile.get("candidate_id") or profile["job_id"]
        out = args.out or Path("output") / f"{_safe_filename(eid)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        _print_doc_report(doc_id, time.perf_counter() - t0, report)
        _print_summary(out, report["evidence_found"], len(report["dropped"]))
        return

    out = args.out or Path("output") / f"{args.kind}_profiles.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_ids(out) if args.resume else set()
    pending = [(doc_id, text) for doc_id, text in all_docs if _entity_id(args.kind, doc_id) not in completed]
    if args.limit is not None:
        pending = pending[:args.limit]
    if args.errors and not args.resume and args.errors.exists():
        args.errors.unlink()

    print(f"Model {args.model}: extracting {len(pending)} {args.kind} document(s)"
          + (f" ({len(completed)} skipped via --resume)" if completed else ""))

    total_found = total_dropped = failed = 0
    mode = "a" if args.resume and out.exists() else "w"
    with out.open(mode, encoding="utf-8", newline="\n") as f:
        for doc_id, text in pending:
            t0 = time.perf_counter()
            try:
                profile, report = run(args.kind, doc_id, text, dataset,
                                      preferences=preferences, model=args.model, retries=args.retries)
            except Exception as exc:
                failed += 1
                _record_error(args.errors, doc_id, exc)
                continue
            f.write(json.dumps(profile, ensure_ascii=False) + "\n")
            f.flush()
            total_found += report["evidence_found"]
            total_dropped += len(report["dropped"])
            _print_doc_report(doc_id, time.perf_counter() - t0, report)

    _print_summary(out, total_found, total_dropped, failed)


if __name__ == "__main__":
    main()
