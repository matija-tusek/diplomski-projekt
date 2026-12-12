"""Local desktop UI (Tkinter) for the integrated pipeline.

    python ui/app.py      (from the repo root, after python -m pipeline build-catalog ...)
"""
import json
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from extraction.datasets import read_document_file  # noqa: E402
from pipeline.system import CATALOG_DIR, JOBS_FILE, LLM_MODEL, Recommender  # noqa: E402

STATUS_ICON = {"PASS": "✅", "FAIL": "❌", "UNKNOWN": "❔"}
REMOTE_CHOICES = ["(iz CV-a)", "onsite", "hybrid", "remote", "any"]


def _split(text):
    return [x.strip() for x in text.split(",") if x.strip()] or None


class App:
    def __init__(self, root):
        self.root = root
        self.recommender = None
        self.result = None
        self.events = queue.Queue()  # worker threads -> UI thread (Tkinter is not thread-safe)
        root.title("Preporuka praksi i junior poslova")
        root.geometry("1200x760")

        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(root, padding=8)
        right.pack(side="left", fill="both", expand=True)

        # --- left: input ---
        ttk.Label(left, text="1. Životopis", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Button(left, text="Učitaj CV (.pdf, .docx, .txt)...", command=self.load_cv).pack(anchor="w", pady=4)
        ttk.Label(left, text="...ili zalijepi tekst:").pack(anchor="w")
        self.cv_text = scrolledtext.ScrolledText(left, width=60, height=18, wrap="word")
        self.cv_text.pack(fill="x")

        ttk.Label(left, text="2. Preferencije (neobavezno)", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        form = ttk.Frame(left)
        form.pack(fill="x")
        self.roles = tk.StringVar()
        self.locations = tk.StringVar()
        self.remote = tk.StringVar(value=REMOTE_CHOICES[0])
        self.job_types = {t: tk.BooleanVar() for t in ("internship", "junior", "other")}
        ttk.Label(form, text="Željene uloge (zarezom):").grid(row=0, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.roles, width=40).grid(row=0, column=1, sticky="we", pady=2)
        ttk.Label(form, text="Lokacije (zarezom):").grid(row=1, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.locations, width=40).grid(row=1, column=1, sticky="we", pady=2)
        ttk.Label(form, text="Način rada:").grid(row=2, column=0, sticky="w")
        ttk.Combobox(form, textvariable=self.remote, values=REMOTE_CHOICES, state="readonly",
                     width=15).grid(row=2, column=1, sticky="w", pady=2)
        ttk.Label(form, text="Vrsta posla:").grid(row=3, column=0, sticky="w")
        types = ttk.Frame(form)
        types.grid(row=3, column=1, sticky="w")
        for name, var in self.job_types.items():
            ttk.Checkbutton(types, text=name, variable=var).pack(side="left")

        ttk.Label(left, text="3. Postavke", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        opts = ttk.Frame(left)
        opts.pack(fill="x")
        self.k = tk.IntVar(value=20)
        self.top_n = tk.IntVar(value=5)
        self.explain = tk.BooleanVar(value=True)
        self.language = tk.StringVar(value="en")
        ttk.Label(opts, text="Oglasa iz retrievala (k):").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(opts, from_=1, to=100, textvariable=self.k, width=5).grid(row=0, column=1, sticky="w")
        ttk.Label(opts, text="Broj preporuka:").grid(row=1, column=0, sticky="w")
        ttk.Spinbox(opts, from_=1, to=20, textvariable=self.top_n, width=5).grid(row=1, column=1, sticky="w")
        ttk.Checkbutton(opts, text="LLM objašnjenja (sporije)", variable=self.explain).grid(row=2, column=0, sticky="w")
        ttk.Label(opts, text="Jezik objašnjenja:").grid(row=3, column=0, sticky="w")
        ttk.Combobox(opts, textvariable=self.language, values=["en", "hr"], state="readonly",
                     width=5).grid(row=3, column=1, sticky="w")

        self.run_button = ttk.Button(left, text="Preporuči poslove", command=self.run, state="disabled")
        self.run_button.pack(fill="x", pady=(12, 4))
        self.status = tk.StringVar(value="Učitavam katalog, ESCO i encoder...")
        ttk.Label(left, textvariable=self.status, wraplength=420, foreground="#555").pack(anchor="w")

        # --- right: results ---
        tabs = ttk.Notebook(right)
        tabs.pack(fill="both", expand=True)
        self.out = {}
        for key, title in (("recs", "Preporuke"), ("excluded", "Isključeni oglasi"), ("profile", "Profil kandidata")):
            text = scrolledtext.ScrolledText(tabs, wrap="word", font=("Segoe UI", 10), state="disabled")
            text.tag_configure("h", font=("Segoe UI", 12, "bold"), spacing1=10)
            text.tag_configure("b", font=("Segoe UI", 10, "bold"))
            text.tag_configure("dim", foreground="#666")
            tabs.add(text, text=title)
            self.out[key] = text
        self.save_button = ttk.Button(right, text="Spremi cijeli rezultat (JSON)...", command=self.save, state="disabled")
        self.save_button.pack(anchor="e", pady=(6, 0))

        threading.Thread(target=self._load_recommender, daemon=True).start()
        root.after(200, self._poll)

    # --- background work ---
    def _load_recommender(self):
        try:
            self.events.put(("loaded", Recommender()))
        except Exception as exc:
            self.events.put(("error", f"Ne mogu učitati katalog: {exc}"))

    def _recommend(self, args):
        try:
            self.events.put(("result", self.recommender.recommend(**args)))
        except Exception as exc:  # e.g. Ollama not running
            self.events.put(("error", f"Greška u pipelineu: {exc}"))

    def _poll(self):
        while not self.events.empty():
            kind, payload = self.events.get()
            if kind == "loaded":
                self.recommender = payload
                esco = "ESCO uključen" if payload.esco.available else "ESCO podaci nisu u data/esco/ (vještine po nazivu)"
                self.status.set(f"Spremno. Oglasa u katalogu: {len(payload.jobs)} · LLM: {LLM_MODEL} · {esco}")
                self.run_button.configure(state="normal")
            elif kind == "result":
                self.result = payload
                self.show(payload)
                self.status.set("Gotovo.")
                self.run_button.configure(state="normal")
                self.save_button.configure(state="normal")
            else:
                self.status.set(payload)
                messagebox.showerror("Greška", payload)
                if self.recommender:
                    self.run_button.configure(state="normal")
        self.root.after(200, self._poll)

    # --- actions ---
    def load_cv(self):
        path = filedialog.askopenfilename(filetypes=[("CV", "*.pdf *.docx *.txt"), ("Sve datoteke", "*.*")])
        if not path:
            return
        try:
            text = read_document_file(Path(path))
        except Exception as exc:
            messagebox.showerror("Greška", f"Ne mogu pročitati {path}: {exc}")
            return
        self.cv_text.delete("1.0", "end")
        self.cv_text.insert("1.0", text)
        self.status.set(f"Učitano: {Path(path).name}")

    def run(self):
        cv = self.cv_text.get("1.0", "end").strip()
        if not cv:
            messagebox.showwarning("Nema CV-a", "Učitaj CV ili zalijepi tekst.")
            return
        prefs = {key: value for key, value in {
            "target_roles": _split(self.roles.get()),
            "locations": _split(self.locations.get()),
            "remote_mode": None if self.remote.get().startswith("(") else self.remote.get(),
            "job_types": [t for t, var in self.job_types.items() if var.get()] or None,
        }.items() if value}
        args = dict(cv_text=cv, preferences=prefs or None, k=self.k.get(), top_n=self.top_n.get(),
                    explain=self.explain.get(), language=self.language.get())
        self.run_button.configure(state="disabled")
        self.status.set("Radim: ekstrakcija → normalizacija → retrieval → rangiranje → objašnjenja "
                        "(~1 min)...")
        threading.Thread(target=self._recommend, args=(args,), daemon=True).start()

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")],
                                            initialfile=f"{self.result['response']['candidate_id']}_recommendations.json")
        if path:
            Path(path).write_text(json.dumps(self.result, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.set(f"Spremljeno: {path}")

    # --- rendering ---
    def _write(self, key, parts):
        text = self.out[key]
        text.configure(state="normal")
        text.delete("1.0", "end")
        for chunk, tag in parts:
            text.insert("end", chunk, tag)
        text.configure(state="disabled")

    def show(self, result):
        response = result["response"]
        jobs = self.recommender.jobs

        parts = []
        if not response["recommendations"]:
            parts.append(("Nijedan oglas ne zadovoljava obavezne uvjete. Pogledaj karticu „Isključeni oglasi”.\n", ""))
        for rec in response["recommendations"]:
            m, f = rec["match"], rec["match"]["features"]
            job = jobs[m["job_id"]].profile
            place = ", ".join(x for x in (job.location.city, job.location.country) if x) if job.location else ""
            parts.append((f"#{rec['final_rank']}  {job.title}" + (f" · {job.company}" if job.company else "")
                          + f"   (score {m['match_score']:.2f})\n", "h"))
            parts.append((f"{job.job_type.value} · {place or 'lokacija nepoznata'} · {m['job_id']}\n", "dim"))
            if m["explanation"]:
                parts.append((m["explanation"]["text"].strip() + "\n", ""))
            parts.append((f"Obavezne vještine {f['required_skill_coverage']:.0%} · poželjne "
                          f"{f['preferred_skill_coverage']:.0%} · semantička sličnost {f['semantic_similarity']:.2f}\n", "b"))
            missing = f["missing_required_skills"] + [f"{s} (poželjno)" for s in f["missing_preferred_skills"]]
            if missing:
                parts.append(("Nedostaje: " + ", ".join(missing) + "\n", ""))
            checks = [f"{STATUS_ICON[c['status']]} {c['constraint'].replace('_', ' ')}"
                      for c in m["constraints"]["checks"] if c["status"] in STATUS_ICON]
            parts.append(("Uvjeti: " + (" · ".join(checks) or "oglas nema obaveznih uvjeta") + "\n", ""))
        self._write("recs", parts)

        parts = []
        for ex in response["excluded"]:
            parts += [(f"❌ {jobs[ex['job_id']].profile.title}: ", "b"), (ex["reason"] + "\n", "")]
        self._write("excluded", parts or [("Nema isključenih oglasa.\n", "")])

        p = result["candidate"]["profile"]
        skills = [s["source_term"] + (f" → {s['esco_concept']['preferred_label']}" if s["esco_concept"] else "")
                  for s in result["candidate"]["normalized"]["skills"]]
        rows = [
            ("Student", {True: "da", False: "ne", None: "nepoznato"}[p["student_status"]["is_student"]]),
            ("Vještine", ", ".join(skills) or "nijedna"),
            ("Obrazovanje", "; ".join(" ".join(str(x) for x in (e["level"], e["field"], e["institution"], e["status"]) if x)
                                      for e in p["education"]) or "nije navedeno"),
            ("Iskustvo", "; ".join(e["title"] + (f" ({e['months']} mj.)" if e["months"] else "")
                                   for e in p["experience"]) or "nije navedeno"),
            ("Jezici", ", ".join(l["language"] + (f" {l['level']}" if l["level"] else "")
                                 for l in p["languages"]) or "nije navedeno"),
            ("Preferencije", json.dumps(p["preferences"], ensure_ascii=False)),
        ]
        self._write("profile", [part for name, value in rows for part in ((f"{name}: ", "b"), (value + "\n\n", ""))])


def main():
    if not (CATALOG_DIR / JOBS_FILE).exists():
        tk.Tk().withdraw()
        messagebox.showerror("Nema kataloga", "Katalog oglasa ne postoji. Prvo pokreni:\n\n"
                             "python -m pipeline build-catalog --ads extraction/gold/job "
                             "--profiles matching/mock_data/jobs.json")
        return
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
