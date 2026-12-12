# Integration v1: the whole system in one call

The first version in which all four groups work together. `pipeline/` does not change any group's
code; it only passes the JSON contract (schema v1.0) from one group to the next:

```
CV (.pdf/.docx/.txt) ─► Group 1 extract_candidate ─► CandidateProfile
                     ─► Group 2 normalize_profile  ─► NormalizedProfile
                     ─► Group 3 retrieve (FAISS)   ─► RetrievalResult (top k)
                     ─► Group 4 build_features + calculate_score + check_constraints
                                + describe_match   ─► RecommendationResponse
```

| File | What it does |
|---|---|
| `pipeline/system.py` | `Esco` (Group 2's ESCO indexes), `build_catalog()` (job ads → normalization → FAISS), `Recommender.recommend()` (the whole chain for one CV) |
| `pipeline/__main__.py` | command line: `build-catalog` and `recommend` |
| `ui/app.py` | local desktop UI (Tkinter, no server or browser) |
| `run.ps1` / `run.bat` | starts everything with one command |

## Quick start

Double-click `run.bat` (or run `.\run.ps1` in PowerShell from the repo root). It:

1. creates `.venv` and installs `requirements.txt` if packages are missing,
2. starts Ollama if it is not running and pulls `qwen3:4b-instruct` if needed,
3. builds the job catalog if `output/catalog/` does not exist (~3 min; `.\run.ps1 -RebuildCatalog` rebuilds it),
4. opens the app window.

Ollama itself must be installed (`winget install --id Ollama.Ollama -e`). The encoder
`all-MiniLM-L6-v2` is downloaded automatically on first use.

**ESCO (optional, recommended):** put `skills_en.csv` and `occupations_en.csv` (ESCO v1.2.1, English)
in `data/esco/`, see `group02/README.md`. Without them the system still runs, but every skill stays
UNMAPPED and skills are compared by name only.

## Manual steps (from the repo root)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. Job catalog: raw ads go through LLM extraction, ready profiles (JobProfile or NormalizedProfile) are only normalized
.\.venv\Scripts\python.exe -m pipeline build-catalog --ads extraction/gold/job --profiles matching/mock_data/jobs.json

# 2a. Desktop UI
.\.venv\Scripts\python.exe ui/app.py

# 2b. Command line
.\.venv\Scripts\python.exe -m pipeline recommend extraction/gold/cv/cv_01.txt --top 3
.\.venv\Scripts\python.exe -m pipeline recommend my_cv.pdf --preferences prefs.json --language hr
```

The catalog is saved to `output/catalog/` (`jobs.jsonl` + `faiss_index/`, both git-ignored). With the
example above it has 13 jobs (5 Group 1 gold ads + 8 Group 4 mock jobs).

In the app: load a CV or paste its text, optionally fill in preferences and click "Preporuči poslove".
The tabs show the ranked jobs (explanation, skill coverage, constraints ✅ ❌ ❔), the excluded jobs with
the reason, and the extracted candidate profile. The full result can be saved as JSON.

`--preferences` is a JSON file with `target_roles`, `interests`, `locations`, `remote_mode`, `job_types`
(it overrides what the LLM extracted from the CV). The CLI writes `output/recommendation_<name>.json`
with every group's intermediate result: `candidate`, `extraction_report`, `retrieval` and `response`.

Timing on an RTX 3050 4 GB: ~35 s extraction + ~10 s per explanation (turn explanations off to skip them).

## Known limitations of v1

- The catalog is small (13 jobs), so retrieval with `k=20` returns all of them and Group 4 does the real work.
- One missing required skill excludes a job (Group 4's rule), so most jobs get excluded. Without ESCO
  this is even stricter, since "Excel" and "spreadsheets" are not recognized as the same skill.
- The explanation for a job with no required skills can be confusing (Group 4's prompt).
- The ranking loop repeats the logic of `matching/recommend.py`, which is a script over mock data.
  Once Group 4 turns it into a function, `Recommender.recommend()` should call it.
- `retrieval/examples/*.json` do not validate against `schemas/models.py` (missing `source`), so the
  catalog uses Group 4's mock data.
