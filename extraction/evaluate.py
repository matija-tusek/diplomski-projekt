"""Measure extraction quality on the hand-labelled gold set (extraction/gold/).

    python -m extraction.evaluate            # run the LLM on every gold document, then score
    python -m extraction.evaluate --reuse    # score the cached predictions in output/gold/ again

Metrics:
- list fields (skills, languages, education, experience): precision / recall / F1.
  Items are matched by name; gold alternatives "a|b" and lowercased letters/digits are used.
- attributes of matched items (modality, CEFR level, months, field, status): accuracy.
- single values (is_student, job_type, remote_mode, city, ...): accuracy, where null must
  be predicted as null ("unknown is not false").
- evidence: share of LLM quotes found in the source (items with ungrounded quotes are dropped).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from .extractor import MODEL, extract_candidate, extract_job

GOLD = Path(__file__).parent / "gold"
CACHE = Path("output") / "gold"


def norm(value):
    return "".join(ch for ch in str(value).lower() if ch.isalnum() or ch in "+#")


def alts(gold):
    return {norm(a) for a in str(gold).split("|")}


def same(gold, pred):
    """Exact match on normalized text, allowing gold alternatives; None only equals None."""
    if gold is None or pred is None:
        return gold is None and pred is None
    return norm(pred) in alts(gold)


def contains(gold, pred):
    """For free-text fields: a gold alternative appears inside the prediction or vice versa."""
    if gold is None or pred is None:
        return gold is None and pred is None
    p = norm(pred)
    return any(a and (a in p or p in a) for a in alts(gold)) if p else False


class Scores:
    def __init__(self):
        self.prf = defaultdict(lambda: [0, 0, 0])   # field -> [true positives, predicted, gold]
        self.acc = defaultdict(lambda: [0, 0])      # field -> [correct, total]
        self.errors = []

    def match_list(self, field, doc, gold_items, pred_items, key, ignore=(), matcher=same):
        """Greedy one-to-one matching. Returns [(gold, pred)] pairs."""
        unused = list(pred_items)
        pairs = []
        for g in gold_items:
            hit = next((p for p in unused if matcher(key(g), key(p))), None)
            if hit is None:
                self.errors.append(f"{doc} {field}: missed {key(g)!r}")
            else:
                unused.remove(hit)
                pairs.append((g, hit))
        extra = [p for p in unused if not any(same(i, key(p)) for i in ignore)]
        for p in extra:
            self.errors.append(f"{doc} {field}: extra {key(p)!r}")
        t = self.prf[field]
        t[0] += len(pairs)
        t[1] += len(pairs) + len(extra)
        t[2] += len(gold_items)
        return pairs

    def check(self, field, doc, gold, pred, compare=same):
        ok = compare(gold, pred)
        self.acc[field][0] += ok
        self.acc[field][1] += 1
        if not ok:
            self.errors.append(f"{doc} {field}: expected {gold!r}, got {pred!r}")


def score_cv(s, doc, gold, pred):
    s.check("cv.is_student", doc, gold["is_student"], pred["student_status"]["is_student"])
    for g, p in s.match_list("cv.education", doc, gold["education"], pred["education"], lambda x: x["level"]):
        s.check("cv.education.status", doc, g["status"], p["status"])
        s.check("cv.education.field", doc, g["field"], p["field"], contains)
    s.match_list("cv.skills", doc, gold["skills"], pred["skills"], lambda x: x if isinstance(x, str) else x["name"],
                 ignore=gold["skills_optional"])
    for g, p in s.match_list("cv.languages", doc, gold["languages"], pred["languages"], lambda x: x["language"]):
        s.check("cv.languages.level", doc, g["level"], p["level"])
    for g, p in s.match_list("cv.experience", doc, gold["experience"], pred["experience"], lambda x: x["title"],
                             matcher=contains):
        s.check("cv.experience.months", doc, g["months"], p["months"])
    s.check("cv.preferences.remote_mode", doc, gold["remote_mode"], pred["preferences"]["remote_mode"])
    s.check("cv.preferences.job_types", doc, sorted(gold["job_types"] or []),
            sorted(pred["preferences"]["job_types"] or []), lambda a, b: a == b)


def score_job(s, doc, gold, pred):
    s.check("job.job_type", doc, gold["job_type"], pred["job_type"])
    s.check("job.remote_mode", doc, gold["remote_mode"], (pred["remote_mode"] or {}).get("value"))
    s.check("job.location.city", doc, gold["city"], pred["location"]["city"])
    s.check("job.location.country", doc, gold["country"], pred["location"]["country"])
    for g, p in s.match_list("job.skills", doc, gold["skills"], pred["skills"],
                             lambda x: x if isinstance(x, str) else x["name"], ignore=gold["skills_optional"]):
        s.check("job.skills.modality", doc, g["modality"], p["modality"])
    for g, p in s.match_list("job.languages", doc, gold["languages"], pred["languages"], lambda x: x["language"]):
        s.check("job.languages.level", doc, g["level"], p["level"])
        s.check("job.languages.modality", doc, g["modality"], p["modality"])
    edu = pred["education"]
    s.check("job.education.level", doc, gold["education"] and gold["education"]["level"], edu and edu["level"])
    if gold["education"] and "modality" in gold["education"]:
        s.check("job.education.modality", doc, gold["education"]["modality"], edu and edu["modality"])
    s.check("job.student_status_required", doc, gold["student_status_required"],
            (pred["student_status_required"] or {}).get("value"))
    exp = pred["experience"]
    s.check("job.experience.min_years", doc, gold["experience_min_years"], exp and exp["min_years"],
            lambda a, b: a == b)


_EDU_ALIASES = {"high school": "high_school", "bachelor": "bsc", "ba": "bsc", "bs": "bsc", "bsc": "bsc",
                "master": "msc", "ma": "msc", "ms": "msc", "msc": "msc", "phd": "phd", "doctorate": "phd"}
_WORKPLACE_ALIASES = {"on-site": "onsite", "on_site": "onsite", "onsite": "onsite",
                      "hybrid": "hybrid", "remote": "remote"}


def score_dataset_row(s: Scores, kind: str, doc: str, labels: dict, pred: dict) -> None:
    """Score extracted profile against silver/held-out labels from fetched JSONL datasets."""
    if kind == "cv":
        if labels.get("skills"):
            s.match_list("dataset.cv.skills", doc, labels["skills"], pred["skills"],
                         lambda x: x if isinstance(x, str) else x["name"])
        gold_edu = _EDU_ALIASES.get(str(labels.get("education") or "").strip().lower())
        if gold_edu:
            pred_levels = {e["level"] for e in pred["education"] if e.get("level")}
            s.check("dataset.cv.education_level", doc, True, gold_edu in pred_levels, lambda a, b: a == b)
        return

    if labels.get("country_code"):
        s.check("dataset.job.country", doc, labels["country_code"], pred["location"]["country"])
    gold_wm = _WORKPLACE_ALIASES.get(str(labels.get("workplace_type") or "").strip().lower())
    if gold_wm:
        s.check("dataset.job.remote_mode", doc, gold_wm, (pred["remote_mode"] or {}).get("value"))
    if labels.get("title"):
        s.check("dataset.job.title", doc, labels["title"], pred["title"], contains)
    if labels.get("company"):
        s.check("dataset.job.company", doc, labels["company"], pred["company"], contains)


def predict(kind, doc, reuse):
    cached = CACHE / f"{doc}.json"
    if reuse and cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    text = (GOLD / kind / f"{doc}.txt").read_text(encoding="utf-8")
    if kind == "cv":
        profile, report = extract_candidate(text, doc.replace("cv_", "cand_"))
    else:
        profile, report = extract_job(text, doc, "gold")
    result = {"profile": profile, "report": report}
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score extraction on gold set or a fetched JSONL dataset")
    parser.add_argument("--reuse", action="store_true", help="use cached predictions from output/gold/")
    parser.add_argument("--dataset", type=Path, help="evaluate held-out fetched JSONL (from fetch_datasets)")
    parser.add_argument("--kind", choices=["cv", "job"], help="document kind when using --dataset")
    parser.add_argument("--limit", type=int, default=10, help="max docs when using --dataset")
    parser.add_argument("--out", type=Path, default=Path("output") / "eval_report.json")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    s = Scores()
    found = dropped = 0
    if args.dataset:
        if not args.kind:
            parser.error("--kind is required when using --dataset")
        if args.reuse:
            parser.error("--reuse is only supported for the gold set, not --dataset")
        if args.limit <= 0:
            parser.error("--limit must be > 0")
        with args.dataset.open(encoding="utf-8-sig") as f:
            seen = 0
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                if seen >= args.limit:
                    break
                row = json.loads(line)
                raw_id = row.get("id")
                doc = str(raw_id) if raw_id not in (None, "") else str(i)
                print(f"{doc} ...", flush=True)
                if args.kind == "cv":
                    profile, report = extract_candidate(row["text"], f"cand_{doc}")
                else:
                    profile, report = extract_job(row["text"], f"job_{doc}", args.dataset.stem)
                found += report["evidence_found"]
                dropped += len(report["dropped"])
                score_dataset_row(s, args.kind, doc, row.get("labels") or {}, profile)
                seen += 1
    else:
        labels = json.loads((GOLD / "labels.json").read_text(encoding="utf-8"))
        for kind, scorer in (("cv", score_cv), ("job", score_job)):
            for doc, gold in labels[kind].items():
                print(f"{doc} ...", flush=True)
                result = predict(kind, doc, args.reuse)
                found += result["report"]["evidence_found"]
                dropped += len(result["report"]["dropped"])
                scorer(s, doc, gold, result["profile"])

    lines = [f"Model: {MODEL}", "", f"{'list field':32} {'P':>5} {'R':>5} {'F1':>5}   (tp/pred/gold)"]
    summary = {"model": MODEL, "lists": {}, "accuracy": {}}
    for field, (tp, n_pred, n_gold) in s.prf.items():
        p = tp / n_pred if n_pred else 1.0
        r = tp / n_gold if n_gold else 1.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        summary["lists"][field] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "pred": n_pred, "gold": n_gold}
        lines.append(f"{field:32} {p:5.2f} {r:5.2f} {f1:5.2f}   ({tp}/{n_pred}/{n_gold})")
    lines += ["", f"{'value':32} {'acc':>5}   (correct/total)"]
    for field, (ok, n) in s.acc.items():
        summary["accuracy"][field] = {"accuracy": ok / n, "correct": ok, "total": n}
        lines.append(f"{field:32} {ok / n:5.2f}   ({ok}/{n})")
    grounded = found / (found + dropped) if found + dropped else 1.0
    summary["evidence"] = {"found": found, "dropped": dropped, "grounded_rate": grounded}
    summary["errors"] = s.errors
    lines += ["", f"Evidence quotes grounded: {found}/{found + dropped} ({grounded:.0%})",
              "", f"Errors ({len(s.errors)}):"] + [f"  {e}" for e in s.errors]
    print("\n".join(lines))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
