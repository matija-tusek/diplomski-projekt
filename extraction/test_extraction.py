"""Offline tests (no Ollama needed): python -m unittest extraction.test_extraction"""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from . import cli, evaluate, extractor, fetch_datasets
from .datasets import load_documents
from .evidence import locate
from .schemas import Evidence, LlmCandidate, LlmExperience, LlmJob, LlmJobExperience

SOURCE = "LANGUAGES\nCroatian (native), English (C1), German (A2).\nDeveloped machine-learning models in Python."


class LocateTest(unittest.TestCase):
    def test_exact(self):
        ev = locate("English (C1)", SOURCE, "cv_text")
        self.assertEqual(SOURCE[ev["char_start"]:ev["char_end"]], "English (C1)")

    def test_relaxed_slip_returns_real_source_slice(self):
        ev = locate("German (A-2)", SOURCE, "cv_text")
        self.assertEqual(ev["text"], SOURCE[ev["char_start"]:ev["char_end"]])
        self.assertTrue(ev["text"].startswith("German (A2"))

    def test_case_and_hyphen(self):
        ev = locate("developed Machine Learning models", SOURCE, "cv_text")
        self.assertEqual(ev["text"], "Developed machine-learning models")

    def test_not_found(self):
        self.assertIsNone(locate("French (B1)", SOURCE, "cv_text"))
        self.assertIsNone(locate("  ", SOURCE, "cv_text"))

    def test_symbols_and_word_boundaries(self):
        src = "Croatian developer. Experience with C++ and C#, plus Go."
        self.assertEqual(locate("c++", src, "cv_text")["text"], "C++")
        self.assertEqual(locate("c#", src, "cv_text")["text"], "C#")
        self.assertIsNone(locate("C", src, "cv_text"))  # must not match C inside C++/C#
        self.assertIsNone(locate("++", src, "cv_text"))  # must not split C++
        self.assertIsNone(locate("c++", "Croatian developer with Python.", "cv_text"))
        self.assertIsNone(locate("go", "Designed algorithms for routing.", "cv_text"))
        self.assertEqual(locate("go", src, "cv_text")["text"], "Go")
        # Multi-word quotes truncated mid-word by 4B LLM should still ground cleanly
        ad = "Work from home or from our Ljubljana office, whatever suits you."
        self.assertEqual(locate("work from home or from our Ljub", ad, "job_text")["text"],
                         "Work from home or from our Ljub")


class MonthsTest(unittest.TestCase):
    today = date(2026, 11, 11)

    def test_month_range_inclusive(self):
        self.assertEqual(extractor._months("2025-03", "2025-08", None, self.today), 6)

    def test_present(self):
        self.assertEqual(extractor._months("2026-01", "present", None, self.today), 11)

    def test_year_only_is_unknown(self):
        self.assertIsNone(extractor._months("2024", "2025", None, self.today))

    def test_stated_duration_wins(self):
        self.assertEqual(extractor._months(None, None, 6, self.today), 6)
        self.assertIsNone(extractor._months(None, None, -3, self.today))


class LevelTest(unittest.TestCase):
    def ev(self, text):
        return {"text": text}

    def test_level_must_be_written(self):
        self.assertEqual(extractor._grounded_level("B2", self.ev("English (B2 or higher)")), "B2")
        self.assertEqual(extractor._grounded_level("A2", self.ev("German (A-2)")), "A2")
        self.assertIsNone(extractor._grounded_level("B2", self.ev("B2B SaaS sales platform")))
        self.assertIsNone(extractor._grounded_level("C1", self.ev("fluent English")))
        self.assertEqual(extractor._grounded_level("native", self.ev("Hrvatski (materinski)")), "native")
        self.assertIsNone(extractor._grounded_level("native", self.ev("Croatian, fluent")))

    def test_degree_must_be_named(self):
        self.assertEqual(extractor._grounded_degree("msc", self.ev("Current MSc student")), "msc")
        self.assertEqual(extractor._grounded_degree("msc", self.ev("Diplomski studij Računarstva")), "msc")
        self.assertIsNone(extractor._grounded_degree("msc", self.ev("Fresh BSc graduate in CS")))
        self.assertEqual(extractor._grounded_degree("high_school", self.ev("Tehnička škola Zagreb, matura")), "high_school")
        self.assertIsNone(extractor._grounded_degree("high_school", self.ev("Tehničko veleučilište u Zagrebu")))
        self.assertIsNone(extractor._grounded_degree("msc", self.ev("Preddiplomski studij Računarstva")))
        self.assertIsNone(extractor._grounded_degree("msc", self.ev("Third-year undergraduate student")))
        self.assertIsNone(extractor._grounded_degree("bsc", self.ev("Status redovnog studenta je obavezan.")))
        for phrase in ("Zero years needed", "Ne tražimo prethodno iskustvo", "Sedam godina iskustva"):
            self.assertIsNotNone(extractor._NUMBER_OR_NEGATION.search(phrase))

    def test_occupation_and_stack_modality_refinement(self):
        self.assertEqual(extractor._clean_occupation("Machine Learning Intern", "ML Intern"), "Machine Learning")
        self.assertEqual(extractor._clean_occupation(None, "Studentska praksa: Data Analyst (m/ž)"), "Data Analyst")
        self.assertEqual(extractor._clean_occupation("Jr. Backend Developer", "x"), "Backend Developer")
        self.assertEqual(extractor._clean_occupation("Backend Developer (Junior)", "x"), "Backend Developer")
        self.assertEqual(extractor._clean_occupation("Team Lead", "Team Lead"), "Team Lead")
        self.assertEqual(extractor._clean_occupation("Intern", "Backend Intern"), "Backend")
        self.assertEqual(
            extractor._refine_skill_modality("required", "Our stack: Python, Apache Airflow and Spark."),
            "unspecified",
        )
        self.assertEqual(
            extractor._refine_skill_modality("required", "We use Python and strong Python skills are required."),
            "required",
        )

    def test_schema_numeric_and_span_validators(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            Evidence(text="ab", source_field="cv_text", char_start=5, char_end=2)
        with self.assertRaises(ValidationError):
            LlmExperience(evidence="x", title="Dev", organization=None, start=None, end=None,
                          stated_duration_months=-1, description=None, skills_used=[])
        with self.assertRaises(ValidationError):
            LlmJobExperience(evidence="x", min_years=-2, modality="required")


class DatasetsTest(unittest.TestCase):
    def test_csv_and_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "jobs.csv"
            csv_path.write_text('id,description\n7,"Python, SQL"\n8,\n', encoding="utf-8")
            self.assertEqual(list(load_documents(csv_path, "description", "id")), [("7", "Python, SQL")])
            jl = Path(d) / "cvs.jsonl"
            jl.write_text(json.dumps({"text": "a"}) + "\n" + json.dumps({"text": "b"}) + "\n", encoding="utf-8")
            self.assertEqual(list(load_documents(jl, limit=1)), [("0", "a")])

    def test_docx_pdf_and_folder_skip_empty(self):
        from docx import Document
        from pypdf import PdfWriter

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            doc = Document()
            doc.add_paragraph("Ana Horvat - MSc Computer Science student.")
            tbl = doc.add_table(rows=1, cols=2)
            tbl.cell(0, 0).text = "Skills"
            tbl.cell(0, 1).text = "Python, SQL, Docker"
            docx_path = folder / "cv_docx.docx"
            doc.save(str(docx_path))

            # Empty/scanned PDF (blank page) should be skipped in folder mode and rejected standalone
            blank_pdf = folder / "scanned.pdf"
            w = PdfWriter()
            w.add_blank_page(width=200, height=200)
            with blank_pdf.open("wb") as f:
                w.write(f)

            # Corrupt PDF should be skipped cleanly in folder mode
            (folder / "broken.pdf").write_bytes(b"not a pdf")

            cp_txt = folder / "hr_cv.txt"
            cp_txt.write_bytes("Diplomski studij Računarstva, Zagreb. Vještine: Python, SQL.".encode("cp1250"))

            docs = dict(load_documents(folder))
            self.assertIn("cv_docx", docs)
            self.assertIn("Python, SQL, Docker", docs["cv_docx"])
            self.assertIn("hr_cv", docs)
            self.assertIn("Računarstva", docs["hr_cv"])
            self.assertNotIn("scanned", docs)
            self.assertNotIn("broken", docs)

            with self.assertRaises(ValueError):
                list(load_documents(blank_pdf))
            with self.assertRaises(FileNotFoundError):
                list(load_documents(folder / "does_not_exist"))

            # Real non-empty PDF text extraction (mocked PdfReader page stream to stay pure offline)
            real_pdf = folder / "cv_real.pdf"
            real_pdf.write_bytes(b"%PDF-1.4")
            fake_page = mock.MagicMock()
            fake_page.extract_text.return_value = "Ana Horvat\nMSc Computer Science, Python, SQL"
            fake_reader = mock.MagicMock(pages=[fake_page])
            with mock.patch("pypdf.PdfReader", return_value=fake_reader):
                loaded = list(load_documents(real_pdf))
            self.assertEqual(loaded, [("cv_real", "Ana Horvat\nMSc Computer Science, Python, SQL")])


def fake_llm(obj):
    return mock.patch.object(extractor, "call_llm", lambda prompt, text, schema, **_: schema.model_validate(obj))


class PipelineTest(unittest.TestCase):
    """The LLM is mocked; checks grounding, dropping and contract validation."""

    def test_job(self):
        text = "ML Intern - Acme\nStrong Python skills. Docker is a plus. Hybrid in Zagreb. German is a plus."
        llm = {
            "title": "ML Intern", "occupation": "Machine Learning Engineer", "company": "Acme",
            "job_type": "internship", "location": {"city": "Zagreb", "country": "hr"},
            "remote_mode": {"evidence": "Hybrid in Zagreb", "value": "hybrid", "modality": "required"},
            "skills": [
                {"evidence": "Strong Python skills", "names": ["Python"], "modality": "required"},
                {"evidence": "Docker is a plus", "names": ["Docker"], "modality": "preferred"},
                {"evidence": "Kubernetes experience", "names": ["Kubernetes"], "modality": "required"},
            ],
            "education": {"evidence": None, "level": None, "field": None, "modality": "unspecified"},
            "student_status_required": {"evidence": None, "value": None, "modality": "unspecified"},
            # quote exists but states no number of years -> dropped
            "experience": {"evidence": "Docker is a plus", "min_years": 0, "modality": "preferred"},
            # level "B2" is not written in the evidence -> null
            "languages": [{"evidence": "German is a plus", "language": "German", "level": "B2",
                           "modality": "preferred"}],
        }
        LlmJob.model_validate(llm)
        with fake_llm(llm):
            profile, report = extractor.extract_job(text, "job_1", "test")
        self.assertEqual([s["name"] for s in profile["skills"]], ["Python", "Docker"])  # Kubernetes dropped
        self.assertEqual(report["dropped"][0]["item"], "skills: Kubernetes")
        self.assertIsNone(profile["experience"])
        self.assertIsNone(profile["languages"][0]["level"])
        self.assertIsNone(profile["education"])
        self.assertEqual(profile["location"]["country"], "HR")
        for s in profile["skills"]:
            ev = s["evidence"]
            self.assertEqual(text[ev["char_start"]:ev["char_end"]], ev["text"])

    def test_candidate_unknowns_are_null(self):
        text = "Ana\nTA (2024)\nRan lab sessions in C.\nSKILLS: Python, SQL\nEnglish (fluent)"
        llm = {
            "student_status": {"evidence": None, "is_student": None},
            "education": [],
            "skills": [{"evidence": "Python, SQL", "names": ["Python", "SQL"]},
                       {"evidence": "Python, SQL", "names": ["python"]}],
            "experience": [{"evidence": "TA (2024)", "title": "TA", "organization": None, "start": "2024",
                            "end": "2024", "stated_duration_months": None,
                            "description": "Ran lab sessions in C.", "skills_used": ["C", "Python"]}],
            "languages": [{"evidence": "English (fluent)", "language": "English", "level": None}],
            "preferences": {"target_roles": [], "interests": [], "locations": [], "remote_mode": None,
                            "job_types": []},
        }
        LlmCandidate.model_validate(llm)
        with fake_llm(llm):
            profile, _ = extractor.extract_candidate(text, "cand_1")
        self.assertEqual(profile["student_status"], {"is_student": None, "evidence": None})
        # duplicates removed; "C" comes from the experience description and is grounded there
        self.assertEqual([s["name"] for s in profile["skills"]], ["Python", "SQL", "C"])
        self.assertEqual(profile["skills"][2]["evidence"]["text"], "Ran lab sessions in C.")
        self.assertIsNone(profile["experience"][0]["months"])  # year-only dates
        self.assertIsNone(profile["languages"][0]["level"])
        self.assertIsNone(profile["preferences"]["target_roles"])

    def test_preferences_override_and_llm_retry(self):
        text = "Ana\nSKILLS: Python"
        llm = {
            "student_status": {"evidence": None, "is_student": None},
            "education": [], "experience": [], "languages": [],
            "skills": [{"evidence": "Python", "names": ["Python"]}],
            "preferences": {"target_roles": ["data analyst"], "interests": [], "locations": [],
                            "remote_mode": "onsite", "job_types": []},
        }
        with fake_llm(llm):
            profile, _ = extractor.extract_candidate(
                text, "cand_2",
                preferences_override={"locations": ["Zagreb", "Zagreb"], "remote_mode": "hybrid",
                                      "job_types": ["internship"], "interests": []},
            )
        self.assertEqual(profile["preferences"]["target_roles"], ["data analyst"])  # preserved
        self.assertEqual(profile["preferences"]["locations"], ["Zagreb"])  # overlaid + deduped
        self.assertEqual(profile["preferences"]["remote_mode"], "hybrid")
        self.assertEqual(profile["preferences"]["job_types"], ["internship"])
        self.assertIsNone(profile["preferences"]["interests"])  # [] clears to None

        # Fail fast BEFORE calling LLM on bad preference types or unknown keys
        with mock.patch.object(extractor, "call_llm") as llm_mock:
            for bad in ({"bad_key": 1}, {"locations": "Zagreb"}, {"locations": [123]}, {"remote_mode": "mars"}):
                with self.assertRaises(ValueError):
                    extractor.extract_candidate(text, "cand_2", preferences_override=bad)
            self.assertEqual(llm_mock.call_count, 0)

        resp = mock.MagicMock()
        resp.message.content = json.dumps(llm)
        with mock.patch.object(extractor.ollama, "chat", side_effect=[RuntimeError("busy"), resp]) as m, \
             mock.patch.object(extractor.time, "sleep"):
            parsed = extractor.call_llm("sys", text, LlmCandidate, model="custom:1b", retries=2)
            self.assertEqual(parsed.skills[0].names, ["Python"])
            self.assertEqual(m.call_count, 2)
            self.assertEqual(m.call_args.kwargs["model"], "custom:1b")

        with mock.patch.object(extractor.ollama, "chat", side_effect=RuntimeError("down")), \
             mock.patch.object(extractor.time, "sleep"), \
             self.assertRaises(RuntimeError):
            extractor.call_llm("sys", text, LlmCandidate, retries=1)

        with self.assertRaises(ValueError):
            extractor.call_llm("sys", text, LlmCandidate, retries=-1)

    def test_dropped_experience_and_education_accounting(self):
        # Ungrounded experience must NOT leak its skills_used into candidate skills
        cv_text = "Ana\nSKILLS: Python\nBuilt apps in Rust."
        cv_llm = {
            "student_status": {"evidence": None, "is_student": None},
            "education": [], "languages": [],
            "skills": [{"evidence": "Python", "names": ["Python"]}],
            "experience": [{"evidence": "Hallucinated Role 2020", "title": "Dev", "organization": None,
                            "start": None, "end": None, "stated_duration_months": None,
                            "description": "Built apps in Rust.", "skills_used": ["Rust"]}],
            "preferences": {"target_roles": [], "interests": [], "locations": [], "remote_mode": None, "job_types": []},
        }
        with fake_llm(cv_llm):
            profile, report = extractor.extract_candidate(cv_text, "cand_drop")
        self.assertEqual([s["name"] for s in profile["skills"]], ["Python"])
        self.assertEqual(len(report["dropped"]), 1)

        # Job education dropped by _grounded_degree must be accounted for in report
        job_text = "Data Intern\nStatus redovnog studenta je obavezan.\nOur stack: Python, Spark."
        job_llm = {
            "title": "Data Intern", "occupation": "Data Intern", "company": None, "job_type": "internship",
            "location": {"city": None, "country": None},
            "remote_mode": {"evidence": None, "value": None, "modality": "unspecified"},
            "skills": [{"evidence": "Our stack: Python, Spark.", "names": ["Python", "Spark"], "modality": "required"}],
            "education": {"evidence": "Status redovnog studenta je obavezan.", "level": "bsc", "field": None, "modality": "required"},
            "student_status_required": {"evidence": "Status redovnog studenta je obavezan.", "value": True, "modality": "required"},
            "experience": {"evidence": None, "min_years": None, "modality": "unspecified"},
            "languages": [{"evidence": "", "language": "", "level": None, "modality": "unspecified"}],
        }
        with fake_llm(job_llm):
            job_prof, job_rep = extractor.extract_job(job_text, "job_drop", "test")
        self.assertIsNone(job_prof["education"])
        self.assertEqual(job_prof["occupation"], "Data")
        self.assertEqual([s["modality"] for s in job_prof["skills"]], ["unspecified", "unspecified"])
        self.assertTrue(any("education" in d["item"] for d in job_rep["dropped"]))
        self.assertEqual(job_rep["evidence_found"], 2)  # skills + student_status; education decremented


class EvaluateHelpersTest(unittest.TestCase):
    def test_norm_preserves_symbols_and_dataset_scoring(self):
        self.assertNotEqual(evaluate.norm("C++"), evaluate.norm("C"))
        self.assertNotEqual(evaluate.norm("C#"), evaluate.norm("C"))
        s = evaluate.Scores()
        evaluate.score_dataset_row(s, "cv", "R1", {"skills": ["Python", "C++"], "education": "BSc"}, {
            "skills": [{"name": "Python"}, {"name": "C++"}],
            "education": [{"level": "bsc"}],
        })
        self.assertEqual(s.prf["dataset.cv.skills"], [2, 2, 2])
        self.assertEqual(s.acc["dataset.cv.education_level"], [1, 1])

        evaluate.score_dataset_row(s, "job", "J1", {
            "country_code": "HR", "workplace_type": "hybrid", "title": "Backend Intern", "company": "Acme",
        }, {
            "location": {"country": "HR"}, "remote_mode": {"value": "hybrid"},
            "title": "Backend Intern", "company": "Acme d.o.o.",
        })
        self.assertEqual(s.acc["dataset.job.country"], [1, 1])
        self.assertEqual(s.acc["dataset.job.remote_mode"], [1, 1])

        # score_job checks education modality when provided in gold
        s2 = evaluate.Scores()
        evaluate.score_job(s2, "j", {
            "job_type": "internship", "remote_mode": None, "city": None, "country": None,
            "skills": [], "skills_optional": [], "languages": [],
            "education": {"level": "msc", "modality": "required"},
            "student_status_required": None, "experience_min_years": None,
        }, {
            "job_type": "internship", "remote_mode": None, "location": {"city": None, "country": None},
            "skills": [], "languages": [],
            "education": {"level": "msc", "modality": "preferred"},
            "student_status_required": None, "experience": None,
        })
        self.assertEqual(s2.acc["job.education.modality"], [0, 1])

        # evaluate.main --dataset mode runs end-to-end with mocked extractor
        with tempfile.TemporaryDirectory() as d:
            ds_path = Path(d) / "resumes.jsonl"
            ds_path.write_text(json.dumps({
                "id": 0, "text": "BSc developer with Python", "labels": {"skills": ["Python"], "education": "BSc"},
            }) + "\n", encoding="utf-8")
            fake_prof = ({"skills": [{"name": "Python"}], "education": [{"level": "bsc"}]},
                         {"evidence_found": 2, "dropped": []})
            with mock.patch.object(evaluate, "extract_candidate", return_value=fake_prof) as m:
                evaluate.main(["--dataset", str(ds_path), "--kind", "cv", "--limit", "1", "--out", str(Path(d) / "r.json")])
            self.assertEqual(m.call_args.args[1], "cand_0")
            with self.assertRaises(SystemExit):
                evaluate.main(["--dataset", str(ds_path), "--kind", "cv", "--reuse"])


class CliBatchTest(unittest.TestCase):
    def test_streaming_resume_error_isolation_and_prefs(self):
        llm = {
            "student_status": {"evidence": None, "is_student": None},
            "education": [], "experience": [], "languages": [],
            "skills": [{"evidence": "Python", "names": ["Python"]}],
            "preferences": {"target_roles": [], "interests": [], "locations": [], "remote_mode": None, "job_types": []},
        }
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            inp = tmp / "cvs.jsonl"
            inp.write_text("\n".join([
                json.dumps({"id": "1", "text": "CV one with Python"}),
                json.dumps({"id": "2", "text": "CV two with Python"}),
                json.dumps({"id": "3", "text": "CV three with Python"}),
            ]) + "\n", encoding="utf-8")
            prefs = tmp / "prefs.json"
            prefs.write_text(json.dumps({"locations": ["Zagreb"], "remote_mode": "remote"}), encoding="utf-8-sig")
            out = tmp / "out.jsonl"
            err = tmp / "err.jsonl"

            def flaky_call(prompt, text, schema, **_):
                if "two" in text:
                    raise RuntimeError("simulated crash")
                return schema.model_validate(llm)

            with mock.patch.object(extractor, "call_llm", side_effect=flaky_call):
                cli.main(["cv", str(inp), "--id-column", "id", "--out", str(out),
                          "--preferences", str(prefs), "--errors", str(err), "--retries", "0"])

            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["candidate_id"] for r in rows], ["cand_1", "cand_3"])
            self.assertEqual(rows[0]["preferences"]["locations"], ["Zagreb"])
            errs = [json.loads(l) for l in err.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errs[0]["doc_id"], "2")

            # Corrupt trailing line in JSONL shouldn't break --resume
            with out.open("a", encoding="utf-8") as f:
                f.write("{broken json\n")

            # Resume with --limit 1 should run the next pending doc (cand_2)
            seen_texts = []
            def ok_call(prompt, text, schema, **_):
                seen_texts.append(text)
                return schema.model_validate(llm)

            with mock.patch.object(extractor, "call_llm", side_effect=ok_call):
                cli.main(["cv", str(inp), "--id-column", "id", "--out", str(out), "--resume", "--limit", "1"])
            self.assertEqual(seen_texts, ["CV two with Python"])
            valid_rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.startswith('{"schema')]
            self.assertEqual([r["candidate_id"] for r in valid_rows], ["cand_1", "cand_3", "cand_2"])

            # Single-file output mode + safe filename + --preferences rejected for job
            single_txt = tmp / "my_cv.txt"
            single_txt.write_text("Ana Horvat, MSc Computer Science student, skills: Python", encoding="utf-8")
            single_out = tmp / "single.json"
            with mock.patch.object(extractor, "call_llm", side_effect=ok_call):
                cli.main(["cv", str(single_txt), "--out", str(single_out)])
            self.assertEqual(json.loads(single_out.read_text(encoding="utf-8"))["candidate_id"], "cand_my_cv")
            self.assertEqual(cli._safe_filename("a/b:c"), "a_b_c")
            with self.assertRaises(SystemExit):
                cli.main(["job", str(single_txt), "--preferences", str(prefs)])


class FetchDatasetsTest(unittest.TestCase):
    def test_formatters_handle_values_and_nulls(self):
        res = fetch_datasets.format_synthetic_resume({
            "resume_id": "R_1", "role": "ML Engineer", "seniority": None,
            "years_experience": 1, "education": "MSc", "skills": ["Python", "SQL"],
            "summary": "Built ML models.", "experience_bullets": ["Trained classifiers"],
        })
        self.assertEqual(res["id"], "R_1")
        self.assertNotIn("None", res["text"])
        self.assertIn("Python, SQL", res["text"])

        empty_res = fetch_datasets.format_synthetic_resume({"resume_id": None, "role": None})
        self.assertEqual(empty_res["id"], "")
        self.assertEqual(empty_res["text"], "")

        job = fetch_datasets.format_tech_job({"job_id": None, "description": "Strong Python required."})
        self.assertEqual(job["id"], "")
        self.assertEqual(job["text"], "Strong Python required.")  # no leading newline

    def test_pagination_idempotency_force_and_limits(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            tree = json.dumps([
                {"type": "file", "path": "it-domain/a.pdf"},
                {"type": "file", "path": "it-domain/b.PDF"},
                {"type": "file", "path": "it-domain/readme.txt"},
            ]).encode()
            calls = []

            def fake_get(url, **_):
                calls.append(url)
                if "/tree/main/" in url:
                    return tree
                if url.lower().endswith(".pdf"):
                    return b"%PDF-1.4 mock"
                offset = int(url.split("offset=")[1].split("&")[0])
                rows = [{"row": {"job_id": f"J{i}", "title": "Dev", "description": "Python"}}
                        for i in range(offset, min(offset + 2, 3))]
                return json.dumps({"rows": rows}).encode()

            with mock.patch.object(fetch_datasets, "_http_get", side_effect=fake_get):
                fetch_datasets.fetch_resumes_pdf(out, limit=1)
                self.assertEqual(len(list((out / "resumes_pdf").iterdir())), 1)
                fetch_datasets.fetch_resumes_pdf(out, limit=2)  # downloads only missing 2nd PDF
                self.assertEqual(len(list((out / "resumes_pdf").iterdir())), 2)
                n = len(calls)
                fetch_datasets.fetch_resumes_pdf(out, limit=2)  # case-insensitive skip
                self.assertEqual(len(calls), n)

                orig_fetch = fetch_datasets._fetch_hf_rows
                with mock.patch.object(fetch_datasets, "_fetch_hf_rows",
                                       side_effect=lambda ds, cfg, sp, lim: orig_fetch(ds, cfg, sp, lim, page_size=2)):
                    jobs_path = fetch_datasets.fetch_hf_tech_jobs(out, limit=3)
                lines = [json.loads(l) for l in jobs_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([r["id"] for r in lines], ["J0", "J1", "J2"])
                n = len(calls)
                fetch_datasets.fetch_hf_tech_jobs(out, limit=3)
                self.assertEqual(len(calls), n)
                fetch_datasets.fetch_hf_tech_jobs(out, limit=1, force=True)
                self.assertGreater(len(calls), n)

            with self.assertRaises(ValueError):
                fetch_datasets.fetch_resumes_pdf(out, limit=0)
            with self.assertRaises(ValueError):
                fetch_datasets.fetch_hf_tech_jobs(out, limit=-1)

    def test_atomic_cleanup_and_http_retry(self):
        import urllib.error

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "jobs.jsonl"
            with self.assertRaises(RuntimeError):
                fetch_datasets._write_jsonl_atomic(p, iter([]))
            self.assertFalse(p.exists())
            self.assertFalse(p.with_suffix(".jsonl.tmp").exists())

            def boom():
                yield {"id": "1"}
                raise OSError("network dropped")

            with self.assertRaises(OSError):
                fetch_datasets._write_jsonl_atomic(p, boom())
            self.assertFalse(p.exists())
            self.assertFalse(p.with_suffix(".jsonl.tmp").exists())

        err404 = urllib.error.HTTPError("http://x", 404, "Not Found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err404) as m:
            with self.assertRaises(urllib.error.HTTPError):
                fetch_datasets._http_get("http://x", retries=2)
            self.assertEqual(m.call_count, 1)  # 4xx not retried

        err503 = urllib.error.HTTPError("http://x", 503, "Unavailable", {}, None)
        ok_resp = mock.MagicMock()
        ok_resp.__enter__.return_value.read.return_value = b"ok"
        with mock.patch("urllib.request.urlopen", side_effect=[err503, ok_resp]) as m, \
             mock.patch.object(fetch_datasets.time, "sleep"):
            self.assertEqual(fetch_datasets._http_get("http://x", retries=2), b"ok")
            self.assertEqual(m.call_count, 2)


if __name__ == "__main__":
    unittest.main()
