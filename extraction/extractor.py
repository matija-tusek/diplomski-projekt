"""Turn a raw CV / job ad into a CandidateProfile / JobProfile (shared schema v1.0).

Steps for one document:
1. Ollama + Qwen3-4B fills the Llm* schema (structured output, temperature 0).
2. Every evidence quote is located in the source text (evidence.locate). Items whose quote
   cannot be found are dropped and reported in `warnings`, because they may be hallucinated.
3. Values the LLM is bad at (experience months, empty lists vs. unknown) are derived in code.
4. The result is validated against the contract model before it is returned.
"""
import os
import re
import time
from datetime import date

import ollama

from .evidence import locate
from .prompts import CV_PROMPT, JOB_PROMPT
from .schemas import (
    SCHEMA_VERSION,
    CandidateProfile,
    JobProfile,
    LlmCandidate,
    LlmJob,
    LlmSkills,
    Preferences,
)

MODEL = os.environ.get("EXTRACTION_MODEL", "qwen3:4b-instruct")
OPTIONS = {"temperature": 0, "num_ctx": 8192}


def call_llm(system_prompt, text, schema, model=None, retries=2):
    """One structured-output call with retries on transient/parse failures."""
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    model_name = model or MODEL
    for attempt in range(retries + 1):
        try:
            response = ollama.chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                format=schema.model_json_schema(),
                options=OPTIONS,
            )
            return schema.model_validate_json(response.message.content)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise AssertionError("unreachable")


class _Grounder:
    """Locates evidence for one document and records what had to be dropped."""

    def __init__(self, source, source_field):
        self.source = source
        self.source_field = source_field
        self.found = 0
        self.dropped = []

    def __call__(self, quote, what):
        evidence = locate(quote, self.source, self.source_field)
        if evidence is None:
            self.dropped.append({"item": what, "quote": quote})
        else:
            self.found += 1
        return evidence

    def report(self):
        return {"evidence_found": self.found, "dropped": self.dropped}


def _months(start, end, stated, today=None):
    """Experience length in months, or None when the text is not precise enough.

    "2025-03" .. "2025-08" counts both ends (6 months). Year-only dates give None
    ("2024 - 2025" could be 2 or 24 months: unknown is not false).
    """
    if stated is not None:
        return stated if stated >= 0 else None
    today = today or date.today()
    ym = re.compile(r"^(\d{4})-(\d{2})$")

    def parse(value):
        if value and value.strip().lower() in ("present", "now", "danas", "sada"):
            return today.year, today.month
        m = ym.match(value or "")
        return (int(m.group(1)), int(m.group(2))) if m else None

    s, e = parse(start), parse(end)
    if not s or not e:
        return None
    months = (e[0] - s[0]) * 12 + (e[1] - s[1]) + 1
    return months if months > 0 else None


_NATIVE = re.compile(r"native|mother tongue|first language|materinsk|izvorn", re.I)
_NUMBER_OR_NEGATION = re.compile(
    r"\d|\b(zero|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|jedn\w*|dvij\w*|dva|tri|četiri|pet|šest|sedam|osam|devet|deset"
    r"|no|not|without|none|bez|ne|nije|nisu)\b", re.I)
_STACK_CONTEXT = re.compile(r"\b(our\s+(?:tech\s+)?stack|we\s+use|naš\s+stack|koristimo)\b", re.I)
_REQ_SIGNAL = re.compile(
    r"\b(required|must|need|mandatory|strong|solid|experience|knowledge|familiarity|proficient"
    r"|obavezn\w*|tražimo|poznavanj\w*|znanj\w*|iskustv\w*)\b", re.I)
_SENIORITY_RE = re.compile(
    r"(?:\(\s*m\s*/\s*[žzf]\s*\)"
    r"|\b(?:jr|sr)(?:\.(?!\w)|\b)"
    r"|\b(?:studentsk\w*\s+praks\w*|praks\w*|pripravnik|intern(?:ship)?|"
    r"junior|senior|trainee|entry[- ]level|staff|principal)\b"
    r"|(?<!\bteam\s)(?<!\btech\s)(?<!\bproduct\s)(?<!\bproject\s)(?<!\bengineering\s)(?<!\bqa\s)\blead\b(?=\s+\w))",
    re.I,
)


def _grounded_level(level, evidence):
    """Keep a language level only if the evidence actually writes it ("fluent" is not C1).

    A sanity check, not proof: on a shared line "English (C1), German (A2)" a swapped level
    would still pass.
    """
    if level is None or evidence is None:
        return None
    if level == "native":
        return level if _NATIVE.search(evidence["text"]) else None
    pattern = rf"(?<![A-Za-z0-9]){level[0]}\s*-?\s*{level[1]}(?![A-Za-z0-9])"
    return level if re.search(pattern, evidence["text"], re.I) else None


_DEGREE = {
    "high_school": r"high school|secondary|gymnasium|gimnazij|srednj|matur|strukovn|tehničk\w*\s+škol",
    "bsc": r"bachelor|\bb\.?sc|\bb\.?a\b|undergraduate|preddiplom|prvostup|bacc",
    "msc": r"master|\bm\.?sc|\bm\.?a\b|\bgraduate\s+(?:student|degree|program|programme|studies|studij)|(?<!pred)diplomsk|magist",
    "phd": r"ph\.?d|doctor|doktor",
}


def _grounded_degree(level, evidence):
    """Keep an education level only if the evidence names a degree ("student" is not a degree)."""
    if level is None or evidence is None:
        return None
    return level if re.search(_DEGREE[level], evidence["text"], re.I) else None


def _refine_skill_modality(modality: str, evidence_text: str) -> str:
    """Downgrade pure company-stack mentions erroneously tagged as 'required' to 'unspecified'."""
    if modality == "required" and _STACK_CONTEXT.search(evidence_text) and not _REQ_SIGNAL.search(evidence_text):
        return "unspecified"
    return modality


def _strip_seniority(value: str) -> str:
    cleaned = _SENIORITY_RE.sub(" ", value)
    cleaned = re.sub(r"\(\s*\)", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return re.sub(r"^[\s:\-,–—|/]+|[\s:\-,–—|/]+$", "", cleaned)


def _clean_occupation(occupation: str | None, title: str) -> str | None:
    """Strip seniority/gender markers from occupation, falling back to cleaned title."""
    for candidate in (occupation, title):
        if candidate and candidate.strip():
            cleaned = _strip_seniority(candidate.strip())
            if cleaned:
                return cleaned
    raw = (occupation or "").strip() or (title or "").strip()
    return raw or None


def _skills(ground, groups, with_modality):
    """Expand {evidence, names[, modality]} groups into one contract item per skill."""
    items, seen = [], set()
    for group in groups:
        names = [n.strip() for n in group.names if n.strip() and n.strip().lower() not in seen]
        if not names:
            continue
        ev = ground(group.evidence, "skills: " + ", ".join(names))
        if ev is None:
            continue
        modality = _refine_skill_modality(group.modality, ev["text"]) if with_modality else None
        for name in names:
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            item = {"name": name}
            if with_modality:
                item["modality"] = modality
            item["evidence"] = ev
            items.append(item)
    return items


def _or_none(values):
    """Empty list from the LLM means "not stated", which the contract writes as null."""
    return values or None


_PREF_LIST_FIELDS = ("target_roles", "interests", "locations", "job_types")
_PREF_FIELDS = set(_PREF_LIST_FIELDS) | {"remote_mode"}


def _clean_str_list(values):
    if not values:
        return None
    cleaned = list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))
    return cleaned or None


def validate_preferences_override(override: dict | None) -> dict | None:
    """Validate and normalize manual preferences upfront (fail fast before any LLM call)."""
    if override is None:
        return None
    if not isinstance(override, dict):
        raise ValueError("preferences_override must be a dict")
    unknown = set(override) - _PREF_FIELDS
    if unknown:
        raise ValueError(f"Unknown preference field(s): {', '.join(sorted(unknown))}")
    normalized = {}
    for key, val in override.items():
        if val is None:
            continue
        if key in _PREF_LIST_FIELDS:
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(f"Preference '{key}' must be a list of strings")
            normalized[key] = _clean_str_list(val)
        else:
            normalized[key] = val
    # Validate enum values (remote_mode, job_types) via the contract model
    Preferences.model_validate({k: normalized.get(k) for k in _PREF_FIELDS})
    return normalized


def _merge_preferences(extracted: dict, override: dict | None) -> dict:
    """Overlay validated user-supplied preferences onto CV-extracted preferences."""
    if not override:
        return extracted
    return {**extracted, **override}


def _graduation(value):
    if value and re.fullmatch(r"\d{4}(-(0[1-9]|1[0-2]))?", value.strip()):
        return value.strip()
    return None


def extract_candidate(text, candidate_id, today=None, preferences_override=None, model=None, retries=2):
    """CV text -> (CandidateProfile dict, report dict)."""
    validated_override = validate_preferences_override(preferences_override)
    llm = call_llm(CV_PROMPT, text, LlmCandidate, model=model, retries=retries)
    ground = _Grounder(text, "cv_text")

    status_evidence = None
    if llm.student_status.is_student is not None:
        status_evidence = ground(llm.student_status.evidence, "student_status")
    student_status = {
        "is_student": llm.student_status.is_student if status_evidence else None,
        "evidence": status_evidence,
    }

    education = []
    for e in llm.education:
        ev = ground(e.evidence, f"education: {e.level} {e.field}")
        if ev:
            education.append({
                "level": _grounded_degree(e.level, ev), "field": e.field, "institution": e.institution,
                "status": e.status, "expected_graduation": _graduation(e.expected_graduation),
                "evidence": ev,
            })

    experience, from_experience = [], []
    for x in llm.experience:
        ev = ground(x.evidence, f"experience: {x.title}")
        if ev:
            experience.append({
                "title": x.title, "organization": x.organization,
                "months": _months(x.start, x.end, x.stated_duration_months, today),
                "description": x.description, "evidence": ev,
            })
            if x.description and x.skills_used:
                from_experience.append(LlmSkills(evidence=x.description, names=x.skills_used))

    # Skills from the skills section, plus skills named in grounded experience descriptions.
    skills = _skills(ground, llm.skills + from_experience, with_modality=False)

    languages = []
    for lang in llm.languages:
        if not lang.language.strip():
            continue
        ev = ground(lang.evidence, f"language: {lang.language}")
        if ev:
            languages.append({"language": lang.language.strip(), "level": _grounded_level(lang.level, ev),
                              "evidence": ev})

    p = llm.preferences
    preferences = _merge_preferences({
        "target_roles": _clean_str_list(p.target_roles),
        "interests": _clean_str_list(p.interests),
        "locations": _clean_str_list(p.locations),
        "remote_mode": p.remote_mode,
        "job_types": _or_none(list(dict.fromkeys(p.job_types))),
    }, validated_override)
    profile = {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "source": {"type": "cv", "raw_text": text},
        "student_status": student_status,
        "education": education,
        "skills": skills,
        "experience": experience,
        "languages": languages,
        "preferences": preferences,
    }
    return CandidateProfile.model_validate(profile).model_dump(), ground.report()


def _requirement(ground, item, what, **values):
    """A single-object job requirement, or None if the ad does not state it."""
    if all(v is None for v in values.values()):
        return None
    ev = ground(item.evidence, what)
    if ev is None:
        return None
    return {**values, "modality": item.modality, "evidence": ev}


def extract_job(text, job_id, dataset="manual", model=None, retries=2):
    """Job ad text -> (JobProfile dict, report dict)."""
    llm = call_llm(JOB_PROMPT, text, LlmJob, model=model, retries=retries)
    ground = _Grounder(text, "job_text")

    skills = _skills(ground, llm.skills, with_modality=True)

    languages = []
    for lang in llm.languages:
        if not lang.language.strip():
            continue
        ev = ground(lang.evidence, f"language: {lang.language}")
        if ev:
            languages.append({
                "language": lang.language.strip(), "level": _grounded_level(lang.level, ev),
                "modality": lang.modality, "evidence": ev,
            })

    min_years = llm.experience.min_years
    if min_years is not None and min_years < 0:
        min_years = None
    experience = _requirement(ground, llm.experience, "experience", min_years=min_years)
    if experience and not _NUMBER_OR_NEGATION.search(experience["evidence"]["text"]):
        ground.found -= 1  # the quote exists, but it does not state a number of years
        ground.dropped.append({"item": "experience (no number in evidence)",
                               "quote": experience["evidence"]["text"]})
        experience = None

    education = _requirement(ground, llm.education, "education",
                             level=llm.education.level, field=llm.education.field)
    if education:
        education["level"] = _grounded_degree(education["level"], education["evidence"])
        if education["level"] is None and education["field"] is None:
            ground.found -= 1
            ground.dropped.append({"item": "education (no degree in evidence)",
                                   "quote": education["evidence"]["text"]})
            education = None

    country = llm.location.country.strip().upper() if llm.location.country else None
    profile = {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "source": {"dataset": dataset, "raw_text": text},
        "title": llm.title,
        "occupation": _clean_occupation(llm.occupation, llm.title),
        "company": llm.company,
        "job_type": llm.job_type,
        "location": {
            "city": llm.location.city,
            "country": country if country and re.fullmatch(r"[A-Z]{2}", country) else None,
        },
        "remote_mode": _requirement(ground, llm.remote_mode, "remote_mode",
                                    value=llm.remote_mode.value),
        "skills": skills,
        "education": education,
        "student_status_required": _requirement(ground, llm.student_status_required,
                                                "student_status_required",
                                                value=llm.student_status_required.value),
        "experience": experience,
        "languages": languages,
    }
    return JobProfile.model_validate(profile).model_dump(), ground.report()
