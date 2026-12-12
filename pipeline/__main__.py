"""Command line for the integrated pipeline (run from the repo root).

    python -m pipeline build-catalog --ads extraction/gold/job --profiles matching/mock_data/jobs.json
    python -m pipeline recommend extraction/gold/cv/cv_01.txt --preferences prefs.json
"""
import argparse
import json
import sys
from pathlib import Path

from extraction.datasets import read_document_file

from .system import CATALOG_DIR, ROOT, Esco, Recommender, build_catalog, load_jobs


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-catalog", help="extract + normalize job ads and build the FAISS index")
    b.add_argument("--ads", action="append", default=[], help="raw job ads (file, folder, .csv/.jsonl)")
    b.add_argument("--profiles", action="append", default=[],
                   help=".json/.jsonl with JobProfile or NormalizedProfile objects")
    b.add_argument("--out", type=Path, default=CATALOG_DIR)
    b.add_argument("--no-embeddings", action="store_true", help="ESCO exact + fuzzy only")

    r = sub.add_parser("recommend", help="CV file -> ranked jobs with explanations")
    r.add_argument("cv", type=Path, help=".txt, .pdf or .docx")
    r.add_argument("--preferences", type=Path, help="JSON with target_roles, locations, remote_mode, ...")
    r.add_argument("--catalog", type=Path, default=CATALOG_DIR)
    r.add_argument("--k", type=int, default=20, help="jobs taken from retrieval")
    r.add_argument("--top", type=int, default=5, help="recommendations shown")
    r.add_argument("--language", default="en", help="explanation language (ISO 639-1)")
    r.add_argument("--no-explain", action="store_true", help="skip the LLM explanations")
    r.add_argument("--no-embeddings", action="store_true", help="ESCO exact + fuzzy only")
    args = parser.parse_args()

    esco = Esco(embeddings=not args.no_embeddings)
    if not esco.available:
        print("[warn] data/esco/skills_en.csv not found: skills and occupations stay UNMAPPED")

    if args.command == "build-catalog":
        if not args.ads and not args.profiles:
            parser.error("give at least one --ads or --profiles")
        n = build_catalog(load_jobs(args.profiles, args.ads), esco, args.out)
        print(f"Catalog: {n} jobs -> {args.out}")
        return

    preferences = json.loads(args.preferences.read_text(encoding="utf-8-sig")) if args.preferences else None
    result = Recommender(args.catalog, esco).recommend(
        read_document_file(args.cv), f"cand_{args.cv.stem}", preferences,
        k=args.k, top_n=args.top, explain=not args.no_explain, language=args.language,
    )
    out = ROOT / "output" / f"recommendation_{args.cv.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    response = result["response"]
    for rec in response["recommendations"]:
        m = rec["match"]
        print(f"\n#{rec['final_rank']} {m['job_id']}  score {m['match_score']}")
        if m["explanation"]:
            print(m["explanation"]["text"])
    for ex in response["excluded"]:
        print(f"\nexcluded {ex['job_id']}: {ex['reason']}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
