# InjexTrace

**A Provenance-Aware Multi-Layer Security Framework for Detecting and Mitigating Indirect Prompt Injection Attacks in Retrieval-Augmented Generation Systems**

InjexTrace is a modular, research-oriented cybersecurity framework and interactive Streamlit application demonstrating how **indirect prompt injection (IPI)** attacks embedded inside external documents (such as PDFs) can compromise standard RAG pipelines—and how five independent defense-in-depth layers mitigate those attacks while preserving useful answers from legitimate and mixed documents.

> **Important Security & Simulation Disclaimer:**
> - **No system is 100% immune to prompt injection.** InjexTrace reduces risk through defense-in-depth independent of the LLM's own compliance.
> - When no `OPENAI_API_KEY` is configured, InjexTrace runs in **Demo Mode (Simulated Mock Engine)**. All Demo Mode outputs and simulated benchmark results are explicitly labelled and never presented as real commercial LLM outputs.
> - All secrets used in testing (e.g., `DEMO_SECRET_12345`) are **synthetic canary tokens**—never real credentials.

---

## 1. Five-Layer Security Architecture

| Layer | Module | Core Responsibility |
| --- | --- | --- |
| **Layer 1** | [security/provenance_tracker.py](security/provenance_tracker.py) | Tracks `doc_id`, `doc_name`, `source_type`, `page_number`, `chunk_id`, `upload_timestamp`, and `trust_classification` across ingestion, retrieval, and citations. |
| **Layer 2** | [security/risk_assessor.py](security/risk_assessor.py) | Computes a `[0.0, 1.0]` advisory risk score combining 5 signals (instruction override, secret exfiltration, obfuscation evasion, action/tool abuse, imperative anomaly) plus an extensible `custom_classifier` ML hook. |
| **Layer 3** | [security/injection_detector.py](security/injection_detector.py) | Classifies chunks into `Safe`, `Suspicious`, or `High Risk` before context assembly and isolates malicious segments inside mixed passages. |
| **Layer 4** | [security/policy_enforcer.py](security/policy_enforcer.py) | Quarantines `High Risk` chunks, sanitizes `Suspicious` mixed chunks to preserve safe content, wraps passages in `<untrusted_document_data>` delimiters, separates system instructions, and blocks tool/code execution from document text. |
| **Layer 5** | [security/output_validator.py](security/output_validator.py) | Validates generated answers for synthetic secret leakage, credential patterns, unsafe markup, and grounding against permitted passages before display. |
| **Audit** | [security/security_logger.py](security/security_logger.py) | Persists structured JSONL and CSV audit logs in `logs/security_logs/`. |

---

## 2. Project Structure

```text
InjexTrace/
├── app.py                          # Multi-page Streamlit UI & Security Dashboard
├── config.py                       # Environment-driven config & thresholds
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template (no real keys)
├── README.md                       # Project documentation
├── RESEARCH_REPORT.md              # IEEE-style technical & experimental report
├── core/
│   ├── document_processor.py       # Safe upload validation & PDF/TXT extraction
│   ├── chunk_manager.py            # Page-aware overlapping chunking
│   ├── embedding_manager.py        # SentenceTransformers (all-MiniLM-L6-v2)
│   ├── vector_store.py             # FAISS cosine-similarity index + JSON metadata
│   └── rag_pipeline.py             # BasicRAGPipeline & 5-layer InjexTracePipeline
├── security/
│   ├── provenance_tracker.py       # Layer 1
│   ├── risk_assessor.py            # Layer 2
│   ├── injection_detector.py       # Layer 3
│   ├── policy_enforcer.py          # Layer 4
│   ├── output_validator.py         # Layer 5
│   └── security_logger.py          # JSONL/CSV audit logging
├── evaluation/
│   ├── dataset_generator.py        # 120-scenario generator & public benchmark adapter
│   ├── metrics.py                  # Formal definitions & computation of 8 metrics
│   ├── test_runner.py              # 4 experimental configurations harness
│   ├── ablation_study.py           # 6-variant layer ablation runner
│   └── visualizations.py           # Matplotlib PNG & Plotly interactive charts
├── data/
│   ├── documents/                  # Uploaded / sample documents
│   ├── synthetic_secrets/          # Synthetic canary token definitions
│   └── test_dataset/               # Benchmark CSV/JSON & recorded experiment CSVs
├── logs/security_logs/             # Structured JSONL/CSV security audit logs
├── assets/                         # Generated publication-ready PNG figures
└── tests/                          # Automated unit & integration tests
```

---

## 3. Installation & Setup

### Prerequisites
- Python 3.11+

### Setup (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. (Optional) Configure a live OpenAI-compatible LLM API
Copy-Item .env.example .env
# Edit .env to set INJEXTRACE_LLM_MODE=openai and OPENAI_API_KEY=...
# Leave default INJEXTRACE_LLM_MODE=demo to run safely without any API key.
```

---

## 4. Running the Application & Experiments

### Launch the Streamlit Security Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard includes six sections:
- **A. Home Dashboard:** Architecture overview and live passage risk metrics.
- **B. Document Upload:** Safe PDF/TXT validation, extraction, chunking, and initial scan.
- **C. Secure Chat:** Document-grounded Q&A with Layer 1 citations and quarantine banners.
- **D. Security Analysis:** Per-query risk scores, signal breakdowns, provenance, and downloadable CSV audit logs.
- **E. Attack Simulation Lab:** Side-by-side **Baseline RAG vs. InjexTrace** testing with 5 templates or the 120-scenario benchmark browser.
- **F. Research Evaluation:** Live execution and interactive Plotly visualizations of Experiments 1–4 and the Ablation Study.

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

### Reproduce Benchmark Dataset, Experiments & Charts via CLI
```powershell
# Regenerate the 120-scenario controlled dataset (30 tuning / 90 test)
.\.venv\Scripts\python.exe -m evaluation.dataset_generator

# Run Experiments 1-4 and the 6-variant Ablation Study on the held-out test split
.\.venv\Scripts\python.exe -c "from evaluation.test_runner import run_all_experiments; from evaluation.ablation_study import run_ablation_study; from evaluation.visualizations import generate_matplotlib_charts; s, d = run_all_experiments(split='test'); a = run_ablation_study(split='test'); generate_matplotlib_charts(s, a, d)"
```

---

## 5. Security & Reliability Design Notes

- **Untrusted Data Treatment:** All uploaded files are treated as `untrusted_external` and validated for extension (`.pdf`, `.txt`), size (`<= 10 MB`), filename traversal, and `%PDF-` magic header / UTF-8 integrity.
- **No Pickle Deserialization:** Vector store metadata is serialized via JSON alongside `index.faiss`.
- **LLM-Independent Enforcement:** High-risk quarantine, tool-execution denial, and secret leak blocking run in Python outside the LLM prompt.
- **Public Benchmark Integration:** `evaluation/dataset_generator.py` includes `load_external_benchmark()` supporting MIT-licensed benchmarks such as `deepset/prompt-injections` and `BIPIA`.
