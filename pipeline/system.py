"""First integrated version of the system: CV text -> RecommendationResponse.

Every step calls the owning group's code; this module only passes the JSON contract along:

    Group 1  extraction.extract_candidate / extract_job   text -> CandidateProfile / JobProfile
    Group 2  group02/normalize.normalize_profile           profile -> NormalizedProfile (ESCO)
    Group 3  retrieval.JobIndex + retrieve                 candidate -> top-k jobs (FAISS)
    Group 4  matching.features / constraints / explain     pairs -> MatchResult -> response
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "group02"))  # group02 is a folder of scripts, not a package

import schemas.models as models  # noqa: E402
from esco_embeddings import load_embeddings  # noqa: E402
from esco_loader import load_esco_index  # noqa: E402
from extraction.datasets import load_documents  # noqa: E402
from extraction.extractor import MODEL as LLM_MODEL, extract_candidate, extract_job  # noqa: E402
from matching.recommend import match_and_rank
from normalize import normalize_profile  # noqa: E402
from retrieval import JobIndex, retrieve  # noqa: E402

ESCO_DIR = ROOT / "data" / "esco"
CATALOG_DIR = ROOT / "output" / "catalog"
JOBS_FILE = "jobs.jsonl"
INDEX_DIR = "faiss_index"


class Esco:
    """Group 2's ESCO indexes, loaded once. Without data/esco/*.csv every term stays UNMAPPED,
    and the pipeline still runs (skills are then compared by name only)."""

    def __init__(self, esco_dir=ESCO_DIR, embeddings=True):
        skills_csv, occupations_csv = Path(esco_dir) / "skills_en.csv", Path(esco_dir) / "occupations_en.csv"
        self.available = skills_csv.exists()
        self.skills = load_esco_index(skills_csv) if skills_csv.exists() else {}
        self.occupations = load_esco_index(occupations_csv) if occupations_csv.exists() else {}
        use_emb = embeddings and self.available
        self.skills_emb = load_embeddings(skills_csv) if use_emb else None
        self.occupations_emb = load_embeddings(occupations_csv) if use_emb and occupations_csv.exists() else None

    def normalize(self, profile: dict) -> dict:
        return normalize_profile(profile, self.skills, self.occupations, self.skills_emb, self.occupations_emb)


def _read_json_objects(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data if isinstance(data, list) else [data]


def load_jobs(profiles=(), ads=()):
    """Jobs for the catalog. `profiles`: .json/.jsonl with JobProfile or NormalizedProfile objects
    (no LLM needed). `ads`: raw job ads in any format Group 1 reads; they are extracted with the LLM."""
    jobs = [obj for path in profiles for obj in _read_json_objects(path)]
    for path in ads:
        for doc_id, text in load_documents(path):
            job_id = doc_id if doc_id.startswith("job_") else f"job_{doc_id}"
            print(f"extracting {job_id} ...", flush=True)
            job, _ = extract_job(text, job_id, dataset=Path(path).stem)
            jobs.append(job)
    return jobs


def build_catalog(jobs, esco, out_dir=CATALOG_DIR):
    """Normalize the jobs (Group 2), check them against the contract and build the FAISS
    index (Group 3). Saves out_dir/jobs.jsonl and out_dir/faiss_index/."""
    normalized = [job if "entity_type" in job else esco.normalize(job) for job in jobs]
    ids = [models.NormalizedProfile.model_validate(n).entity_id for n in normalized]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate job ids in the catalog: {duplicates}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    JobIndex.build(normalized).save(out_dir / INDEX_DIR)
    lines = [json.dumps(n, ensure_ascii=False) for n in normalized]
    (out_dir / JOBS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(normalized)


class Recommender:
    """Loads the catalog and ESCO once; recommend() runs the whole pipeline for one CV."""

    def __init__(self, catalog_dir=CATALOG_DIR, esco=None):
        catalog_dir = Path(catalog_dir)
        self.esco = esco or Esco()
        self.jobs = {}
        for obj in _read_json_objects(catalog_dir / JOBS_FILE):
            job = models.NormalizedProfile.model_validate(obj)
            self.jobs[job.entity_id] = job
        self.index = JobIndex.load(catalog_dir / INDEX_DIR)

    def recommend(self, cv_text, candidate_id="cand_input", preferences=None, k=20, top_n=5,
                  explain=True, language="en"):
        """Returns the intermediate result of every group plus the final RecommendationResponse."""
        profile, report = extract_candidate(cv_text, candidate_id, preferences_override=preferences)
        normalized = self.esco.normalize(profile)
        candidate = models.NormalizedProfile.model_validate(normalized)
        retrieval = retrieve(normalized, self.index, k)
        response = match_and_rank(candidate, retrieval, self.jobs, top_n, explain, language)
        return {
            "candidate": normalized,
            "extraction_report": report,
            "retrieval": retrieval,
            "response": response.model_dump(mode="json"),
        }
