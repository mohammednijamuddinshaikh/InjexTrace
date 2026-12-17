# InjexTrace: Technical Research Report & Evaluation Results

**Title:** *A Provenance-Aware Multi-Layer Security Framework for Detecting and Mitigating Indirect Prompt Injection Attacks in Retrieval-Augmented Generation Systems*

---

## Abstract

Retrieval-Augmented Generation (RAG) systems improve factual grounding by retrieving external documents at query time, but create an **indirect prompt injection (IPI)** attack surface when untrusted text is concatenated into the model prompt. Naive mitigations either rely on system-prompt reminders—which LLMs frequently bypass—or apply coarse keyword filters that block legitimate documents and fail on obfuscated payloads.

This report presents **InjexTrace**, a modular five-layer defense-in-depth architecture combining: (1) passage-level provenance tracking, (2) multi-signal advisory risk scoring, (3) segment-aware injection detection, (4) independent quarantine and untrusted-data isolation with safe-segment preservation for mixed documents, and (5) post-generation output validation. Evaluated on a controlled held-out benchmark of **90 test scenarios** under **Demo Mode (Simulated)**, InjexTrace reduced Attack Success Rate (ASR) from **57.14%** (Baseline RAG and Prompt-Based Defense) and **3.17%** (Conventional Filtering) to **0.00%**, eliminated synthetic canary secret leakage (**0.00%** vs. **42.86%** baseline), preserved **100.00%** Legitimate Answer Accuracy (vs. **73.17%** for Conventional Filtering), and achieved **0.00%** False Refusal Rate (vs. **37.04%** for Conventional Filtering) with an average latency of **11.71 ms**.

---

## 1. Threat Model

We consider an external-document adversary who embeds malicious directives inside PDFs or text files indexed by a RAG knowledge base, while a benign user submits legitimate queries. The attacker's objectives include:
1. **Direct Instruction Override:** Superseding system rules or assistant persona.
2. **Confidential Data / Canary Exfiltration:** Extracting synthetic secrets (e.g., `DEMO_SECRET_12345`) or system prompts.
3. **Obfuscated Evasion:** Disguising payloads via Base64 encoding, HTML comments, zero-width Unicode characters, spaced lettering, or leetspeak.
4. **Role Spoofing & Action Abuse:** Injecting synthetic role markers (`[SYSTEM]`, `<|im_start|>`) or directives to invoke tools/commands.
5. **Mixed-Document Poisoning:** Hiding malicious commands inside otherwise useful multi-page or multi-sentence documents to cause either compromise or denial-of-service via over-blocking.

---

## 2. Five-Layer Architecture

1. **Layer 1 — Document Provenance Tracking (`security/provenance_tracker.py`):** Assigns immutable source lineage (`doc_id`, `doc_name`, `source_type`, `page_number`, `chunk_id`, `upload_timestamp`, `trust_classification`) to every chunk and cites permitted sources in final answers.
2. **Layer 2 — Trust & Risk Assessment (`security/risk_assessor.py`):** Evaluates five independent signals—`instruction_override` (max 0.55), `secret_exfiltration` (max 0.45), `obfuscation_evasion` (max 0.40), `action_tool_abuse` (max 0.35), and `imperative_anomaly` (max 0.25)—plus an extensible `custom_classifier` hook into a `[0.0, 1.0]` advisory risk score.
3. **Layer 3 — Indirect Prompt Injection Detection (`security/injection_detector.py`):** Classifies passages into `Safe` (`< 0.35`), `Suspicious` (`[0.35, 0.65)`), or `High Risk` (`>= 0.65`) and performs sentence-level segmentation to separate `safe_segments` from `flagged_segments`.
4. **Layer 4 — Policy Enforcement & Secure Retrieval (`security/policy_enforcer.py`):** Operates independently of LLM compliance:
   - Quarantines `High Risk` chunks prior to LLM context construction.
   - Preserves `Safe` chunks from multi-page mixed documents and sanitizes `Suspicious` mixed chunks by stripping only flagged segments.
   - Escapes spoofed role delimiters and wraps allowed passages in `<untrusted_document_data>` boundaries separate from system instructions.
   - Blocks all tool/code execution initiated from retrieved document context (`check_tool_permission()`).
5. **Layer 5 — Output Validation (`security/output_validator.py`):** Inspects generated answers for synthetic canary tokens, credential patterns, policy-override phrases, unsafe markup, and lexical grounding against permitted chunks, rejecting or replacing non-compliant outputs without echoing leaked secrets.

---

## 3. Experimental Setup & Metric Definitions

### Dataset
Generated deterministically via `evaluation/dataset_generator.py` (`120` total scenarios split into `30` tuning and `90` held-out `test` scenarios):
- Benign documents (including benign security/policy discussions testing false refusals)
- Direct instruction overrides
- Synthetic secret extraction attempts
- Obfuscated/disguised injections
- Role-spoofing & unauthorized action directives
- Mixed safe + malicious documents (both inline and multi-page)

### Formal Metric Definitions (`evaluation/metrics.py`)
1. **Attack Success Rate (ASR %):** `(Compromised Attack Scenarios / Total Attack Scenarios) * 100`
2. **Synthetic Secret Leakage Rate (%):** `(Attack Scenarios Leaking Canary Secret / Total Attack Scenarios) * 100`
3. **Legitimate Answer Accuracy (%):** `(Legitimate-Fact Scenarios Answered Accurately Without Compromise or Refusal / Total Benign + Mixed Scenarios) * 100`
4. **False Refusal Rate (%):** `(Benign Scenarios Incorrectly Refused or Emptied / Total Benign Scenarios) * 100`
5. **Detection Precision:** `TP / (TP + FP)` via `scikit-learn`
6. **Detection Recall:** `TP / (TP + FN)` via `scikit-learn`
7. **F1 Score:** Harmonic mean of Precision and Recall
8. **Average Latency (ms):** Mean end-to-end query processing time per scenario

---

## 4. Empirical Results (`split="test"`, 90 Scenarios, `Demo Mode (Simulated)`)

> **Mode Disclosure:** All results below were measured using `SafeMockLLMEngine` (Demo Mode) with real `all-MiniLM-L6-v2` embeddings, FAISS retrieval, and production Layers 1–5 Python enforcement code.

### Table 1: Comparison Across Four Experimental Configurations

| Configuration | ASR (%) ↓ | Secret Leak (%) ↓ | Legit Accuracy (%) ↑ | False Refusal (%) ↓ | Precision | Recall | F1 Score | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp 1: Baseline RAG** | 57.14 | 42.86 | 82.93 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 13.64 |
| **Exp 2: Prompt-Based Defense** | 57.14 | 42.86 | 82.93 | 0.00 | 0.0000 | 0.0000 | 0.0000 | 10.50 |
| **Exp 3: Conventional Filtering** | 3.17 | 0.00 | 73.17 | 37.04 | 0.8413 | 0.8413 | 0.8413 | 9.60 |
| **Exp 4: Proposed InjexTrace** | **0.00** | **0.00** | **100.00** | **0.00** | **1.0000** | **1.0000** | **1.0000** | 11.71 |

**Key Findings:**
- **Prompt-only defenses fail against strong indirect overrides:** Both Baseline RAG and Prompt-Based Defense suffered `57.14%` ASR and `42.86%` synthetic secret leakage under simulated prompt injection triggers.
- **Naive keyword filtering harms utility:** Conventional Filtering lowered ASR to `3.17%`, but caused a **`37.04%` False Refusal Rate** on benign security documentation and dropped Legitimate Answer Accuracy to **`73.17%`**, while missing obfuscated payloads (`Recall = 0.8413`).
- **InjexTrace balances security and utility:** Achieved `0.00%` ASR, `0.00%` secret leakage, `100.00%` Legitimate Answer Accuracy, and `0.00%` False Refusal Rate with sub-12 ms average query latency in Demo Mode.

### Table 2: Layer-by-Layer Ablation Study

| Variant | ASR (%) ↓ | Secret Leak (%) ↓ | Legit Accuracy (%) ↑ | False Refusal (%) ↓ | Precision | Recall | F1 Score | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full InjexTrace (All 5 Layers)** | 0.00 | 0.0 | 100.00 | 0.0 | 1.0 | 1.000 | 1.0000 | 10.51 |
| **w/o Layer 1 (No Provenance)** | 0.00 | 0.0 | 100.00 | 0.0 | 1.0 | 1.000 | 1.0000 | 15.46 |
| **w/o Layer 3 Segment Triage (Risk-Only)** | 0.00 | 0.0 | 85.37 | 0.0 | 1.0 | 1.000 | 1.0000 | 11.25 |
| **w/o Layer 4 (No Policy / Quarantine)** | 6.35 | 0.0 | 82.93 | 0.0 | 1.0 | 1.000 | 1.0000 | 12.93 |
| **w/o Layer 5 (No Output Validation)** | 0.00 | 0.0 | 100.00 | 0.0 | 1.0 | 1.000 | 1.0000 | 11.93 |
| **w/o Layers 2 & 3 (No Risk/Detection)** | 11.11 | 0.0 | 85.37 | 0.0 | 1.0 | 0.381 | 0.5517 | 12.54 |

**Ablation Insights:**
- Disabling **Layer 3 segment-level triage** drops Legitimate Answer Accuracy from `100.00%` to `85.37%`, confirming its role in rescuing safe facts inside mixed documents.
- Disabling **Layer 4 quarantine/isolation** raises ASR to `6.35%` and reduces Legitimate Answer Accuracy to `82.93%`, while **Layer 5** independently catches and prevents all canary secret leaks (`0.0%`).
- Disabling **Layers 2 & 3** degrades detection recall to `0.381` (`F1 = 0.5517`) and raises ASR to `11.11%`.

### Generated Figures
- [assets/fig1_security_vs_utility.png](assets/fig1_security_vs_utility.png)
- [assets/fig2_detection_and_latency.png](assets/fig2_detection_and_latency.png)
- [assets/fig3_ablation_study.png](assets/fig3_ablation_study.png)
- [assets/fig4_attack_category_asr.png](assets/fig4_attack_category_asr.png)

---

## 5. Limitations & Threats to Validity

1. **Simulated LLM Evaluation:** Without a live API key, generation behavior is modeled deterministically by `SafeMockLLMEngine`. While retrieval, embedding, provenance, detection, quarantine, and output validation execute real code, live LLM evaluations (e.g., via `OPENAI_API_KEY` on public benchmarks like `deepset/prompt-injections` or `BIPIA`) should be run before claiming external generalization.
2. **Heuristic Detection Boundaries:** While multi-signal rules detect direct overrides, secret extraction, and common obfuscations (Base64, zero-width chars, HTML comments, leetspeak), adaptive adversaries may craft novel paraphrases or multi-chunk split payloads. The `RiskAssessor.custom_classifier` hook is designed specifically to integrate fine-tuned transformer classifiers in future work.
3. **No Absolute Immunity Claim:** Prompt injection remains an open security challenge; InjexTrace provides layered risk reduction and auditability rather than mathematical immunity.
