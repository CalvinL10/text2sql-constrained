# Production-Grade Constrained Text-to-SQL Engine

[![CI - Evaluation & FSM Tests](https://github.com/CalvinL10/text2sql-constrained/actions/workflows/eval-ci.yml/badge.svg)](https://github.com/CalvinL10/text2sql-constrained/actions/workflows/eval-ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Model Llama-3-8B](https://img.shields.io/badge/LLM-Meta--Llama--3--8B--Instruct-red.svg)](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
[![PEFT QLoRA](https://img.shields.io/badge/Fine--Tuning-QLoRA%20(4--bit)-purple.svg)](https://github.com/artidoro/qlora)
[![Decoding Outlines FSM](https://img.shields.io/badge/Decoding-Outlines%20Regex--to--DFA-orange.svg)](https://github.com/dottxt-ai/outlines)
[![Fast CPU Eval](https://img.shields.io/badge/Eval%20Reproduction-<1s%20(CPU)-success.svg)](#instant-cpu-reproduction-guide-)
[![Paper PDF](https://img.shields.io/badge/Report-NeurIPS%20Format%20(PDF)-brightgreen.svg)](paper/Robust_Text_to_SQL_Generation_NeurIPS_2024.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **USC CSCI 566 Deep Learning Final Research Project**  
> **Author**: Zishun Liu ([@CalvinL10](https://github.com/CalvinL10)), Junzhe Tang, Yunpu Fan, Sreekant Baheti, Ashwath Subash  
> **Affiliation**: University of Southern California (USC)  
> **Paper**: [Robust Text-to-SQL Generation via Fine-Tuning and Constrained Decoding](paper/Robust_Text_to_SQL_Generation_NeurIPS_2024.pdf)

---

## Executive Summary & Core Empirical Findings

In production enterprise Text-to-SQL systems, **Constrained Decoding (CD)**—enforcing formal grammar and schema adherence at inference time via Finite State Machine (FSM) logit masking—is widely considered an indispensable safeguard against syntax errors and hallucinations.

This project challenges the universal necessity of this paradigm through rigorous, large-scale empirical analysis on the **WikiSQL benchmark ($n = 2,000$)** using **Meta-Llama-3-8B-Instruct** fine-tuned via **QLoRA (4-bit, rank $r=8$)**.

```
                       ┌────────────────────────────────────────────────────────┐
                       │               THE CENTRAL EMPIRICAL PARADOX            │
                       │     Syntactic Validity != Semantic Execution Correctness│
                       └────────────────────────────────────────────────────────┘

    [Base Zero-Shot]               [SFT Only Baseline]             [SFT + Hard Constrained Decoding]
       SVR: ~0.0%                      SVR: 100.0%                            SVR: 100.0%
       EM :  0.0%                      EM :  76.0%                            EM :  60.4%  (-15.6 pp)
       EX :  0.0%                      EX :  83.9%                            EX :  66.8%  (-17.1 pp)
            │                               │                                      │
            └──────────────┬────────────────┴──────────────────────────────────────┘
                           │
                           ▼
          "Imposing hard grammatical constraints on a syntactically competent model
           severely degrades semantic performance by truncating probability mass
           and trapping the autoregressive decoder in pathological local minima."
```

### Key Takeaways

1. **Syntactic Mastery via Fine-Tuning Alone**:
   Supervised Fine-Tuning (SFT) with QLoRA internalizes domain-specific SQL formatting completely, achieving a **100.0% strict Syntactic Validity Rate (SVR)** on held-out test data without any inference-time interventions.
2. **The Destructive Nature of Hard Constraints**:
   Superimposing a rigid regex-to-DFA FSM mask over the SFT model precipitates a catastrophic performance drop: **Execution Accuracy (EX) plunges from 83.85% to 66.75%** (-17.1 pp) and **Exact Match (EM) drops from 76.00% to 60.40%** (-15.6 pp).
3. **Root Cause: Pathological Generation Artifacts**:
   - **"Number Bloat"**: In numerical states, the FSM aggressively masks out End-of-Sequence (`EOS`) and whitespace tokens. The LLM, forced to select only from remaining "valid" digit tokens, enters an infinite numeric loop (e.g., generating `201212` instead of `2012`), accounting for **~198 degraded instances**.
   - **"Spurious AND"**: Optional branching in schema regexes nudges the probability distribution toward generating hallucinated extra filter conditions.
4. **Crossover Asymmetry**:
   Granular error tracking reveals that Hard CD repaired **49 edge-case errors**, but simultaneously broke **361 previously correct queries**—resulting in a **net loss of -312 queries (-15.60%)**.
5. **Execution-Guided Two-Stage Beam Search ($k=5$)**:
   By routing queries through a localized SQLite execution engine and triggering Beam Search ($k=5$) exclusively upon database exceptions, we **recovered 631 runtime execution failures (31.55% of the total test set)**. However, because syntactic executability does not guarantee semantic alignment, the final EX settled at **76.45%**, confirming that semantic column and aggregation selection remains the true bottleneck.

---

## System Architecture & Decoding Pipeline

### 1. Multi-Stage Generation Lifecycle

```mermaid
flowchart TD
    A[Natural Language Query] --> B[Schema Serialization & Prompt Assembly]
    B --> C[Llama-3-8B-Instruct Base Model]
    C --> D[QLoRA Adapter rank=8, alpha=16]
    
    subgraph Inference_Interventions["Inference-Time Structural Constraints"]
        D --> E{Decoding Strategy}
        E -->|Unconstrained Greedy| F[Native Logits Argmax]
        E -->|Hard CD Outlines FSM| G[Regex-to-DFA State Machine]
        G --> H["Mask Invalid Tokens to -Infinity"]
        H --> I[Constrained Logits Softmax]
    end

    F --> J[Generated SQL Query]
    I --> J
    J --> K[Post-Processing: Number Bloat Truncation]
    K --> L[Strict sqlparse SVR Validation]
    L --> M[(SQLite Live Execution test.db)]
    M --> N{Execution Result}
    N -->|Match Gold Result| O[Execution Accuracy EX PASS]
    N -->|Result Mismatch / Exception| P[Execution Accuracy EX FAIL]
```

### 2. Two-Stage Execution Feedback & Beam Search Loop

```mermaid
flowchart LR
    Start([User Question + Table Schema]) --> S1[Stage 1: Fast Greedy Inference]
    S1 --> Exec1{Execute on SQLite}
    
    Exec1 -->|Success: 68.25%| Accept[Accept Query\nEM: 70.25%, EX: 76.45%]
    Exec1 -->|Runtime Error: 31.75%| S2[Stage 2: Beam Search k=5 Fallback]
    
    S2 --> Exec2{Validate Beams on SQLite}
    Exec2 -->|Found Executable: 31.55%\n631 Queries Rescued| Recovered[Recovered Executable Beam]
    Exec2 -->|All Beams Fail: 0.20%| Fail[Fallback / Temperature Retry]
    
    Recovered --> Accept
    Fail --> Accept
```

---

## Benchmark & Ablation Results

Evaluated on the full **WikiSQL held-out test partition ($n = 2,000$ samples)** against the ground-truth SQLite database (`data/test.db`). All metrics are reproducible in $< 10$ seconds on CPU.

### Table 1: Primary Ablation Results

| # | Configuration | Exact Match (EM) | Execution Accuracy (EX) | Strict SVR | CPU Eval Latency |
|:---:|:---|:---:|:---:|:---:|:---:|
| 1 | **Base Zero-Shot** (`meta-llama-3-8b`) | 0.00% | 0.00% | 97.80%* | ~3.6s |
| 2 | **Base + Constrained Decoding** | 10.50% | 18.55% | 99.35% | ~1.1s |
| 3 | **SFT Only Baseline (QLoRA)** | **76.00%** | **83.85%** | **100.00%** | **~0.9s** |
| 4 | **SFT + Hard Constrained Decoding** | 60.40% | 66.75% | 100.00% | ~0.9s |
| 5 | **SFT + Heuristic Post-Processing** | 75.65% | 83.55% | 100.00% | ~1.0s |
| 6 | **SFT + CD + Post-Processing** | 70.00% | 77.45% | 100.00% | ~0.9s |
| 7 | **Hybrid v2 (Schema-Aware Fallback)** | **76.05%** | **84.00%** | **100.00%** | ~0.8s |
| 8 | **Hybrid v2 + Post-Processing** | 75.75% | 83.75% | 100.00% | ~0.9s |
| 9 | **Two-Stage Execution-Guided Beam Search** | 70.25% | 76.45% | 99.90% | ~1.0s |

*\* Note on Strict SVR: Requires complete DML `SELECT ... FROM` parsing without natural language preambles or code-block formatting.*

---

### Table 2: Crossover Error Matrix (SFT vs. SFT + Hard CD)

Granular query-by-query divergence tracking on the $2,000$ test samples:

| Transition Category | Sample Count | Percentage | Status |
|:---|:---:|:---:|:---|
| **SFT Correct & CD Also Correct** | 1,159 | 57.95% | Unaffected |
| **SFT Correct $\to$ CD Wrong (Corrupted by CD)** | **361** | **18.05%** | :x: **Severe Degradation (Cliff Drop)** |
| **SFT Wrong $\to$ CD Correct (Repaired by CD)** | 49 | 2.45% | :white_check_mark: Minor Correction |
| **SFT Wrong & CD Also Wrong** | 431 | 21.55% | Shared Semantic Errors |
| **Net Exact Match Impact of CD** | **-312** | **-15.60%** | **Overall Negative Return** |

---

### Table 3: Error Taxonomy of SFT Failures ($n = 480$)

Detailed categorization of the remaining failures in the optimal SFT Only configuration:

| Error Category | Percentage | Count | Root Failure Mechanism |
|:---|:---:|:---:|:---|
| **Aggregation Function Confusion** | **42.5%** | 204 | Hallucinating `MAX()` or `MIN()` instead of `COUNT()` or `SELECT col` |
| **Wrong WHERE Column Selection** | **21.5%** | 103 | Extracting the right entity but mapping it to a semantically adjacent column |
| **Wrong SELECT Column Identifier** | **15.4%** | 74 | Misidentifying the intended projection attribute in dense schemas |
| **WHERE Value Truncation / Extension** | **6.5%** | 31 | Substring extraction boundaries (e.g. `'the transamerica'` vs `'transamerica'`) |
| **Formatting & Quote Artifacts** | **2.7%** | 13 | Copying natural language quotation marks directly into the query |
| **Spurious WHERE Condition** | **1.3%** | 6 | Injecting contextual prompt numbers into extraneous filter conditions |
| **Date / Spelling Mismatches** | **0.8%** | 4 | Chronological formatting differences (e.g. `31 january` vs `january 31`) |
| **Unit & Typographical Inconsistencies** | **0.4%** | 2 | Appending raw measurement units (`2.01 m`) to floating-point columns |
| **Other Nuanced Semantic Errors** | **8.9%** | 43 | Edge-case multi-table logic or ambiguous prompt constraints |

---

## Experimental Visualizations

| Figure 1: QLoRA Loss Curves | Figure 2: Ablation Performance Degradation |
|:---:|:---:|
| ![Figure 1](figures/fig1_loss_curve.png) | ![Figure 2](figures/fig2_performance_bars.png) |
| *Training and evaluation loss during QLoRA fine-tuning. The validation loss stabilizes at 0.6124 (Step 650), representing the parameter capacity boundary.* | *Comparative accuracy across configurations. Note the -15.6% EM and -17.1% EX cliff drops when applying Hard CD to the fine-tuned model.* |

| Figure 3: Two-Stage Execution Feedback Flowchart |
|:---:|
| ![Figure 3](figures/fig3_execution_pipeline.png) |
| *Execution feedback architecture showing Stage 1 greedy acceptance (68.25%) and Stage 2 beam search recovery (31.55%, 631 instances).* |

---

## Instant CPU Reproduction Guide ⚡

You do **not** need a GPU or model weights to verify every single number in the tables above. The repository bundles the complete predictions and the 24.4 MB SQLite test database for instant, zero-setup CPU reproduction.

### 1. Installation

```bash
git clone https://github.com/CalvinL10/text2sql-constrained.git
cd text2sql-constrained

# Install minimal evaluation dependencies (< 10 seconds)
pip install -r requirements.txt
```

### 2. Run Full Benchmark Suite (< 10 Seconds)

Execute the high-throughput evaluation harness across all 9 configurations and display the crossover matrix:

```bash
python src/eval_all.py --crossover
```

*Expected Terminal Output:*
```
-------------------------------------------------------------------------------------
  PRODUCTION-GRADE TEXT-TO-SQL REPRODUCTION BENCHMARK (WikiSQL)
-------------------------------------------------------------------------------------
Configuration                          | n    |  EM (%) |  SVR (%) |  EX (%) |  Speed
-------------------------------------------------------------------------------------
Base Zero-Shot (Llama-3-8B)            | 2000 |   0.00% |   97.80% |   0.00% |  3.63s
Base + Constrained Decoding            | 2000 |  10.50% |   99.35% |  18.55% |  1.08s
SFT Only (Llama-3-8B QLoRA)            | 2000 |  76.00% |  100.00% |  83.85% |  0.87s
SFT + Hard CD (Outlines FSM)           | 2000 |  60.40% |  100.00% |  66.75% |  0.90s
SFT + Post-processing                  | 2000 |  75.65% |  100.00% |  83.55% |  0.96s
SFT + CD + Post-processing             | 2000 |  70.00% |  100.00% |  77.45% |  0.87s
Hybrid v2 (Schema-aware Fallback)      | 2000 |  76.05% |  100.00% |  84.00% |  0.84s
Hybrid v2 + Post-processing            | 2000 |  75.75% |  100.00% |  83.75% |  0.87s
Two-Stage Execution Beam Search        | 2000 |  70.25% |   99.90% |  76.45% |  0.99s
-------------------------------------------------------------------------------------
```

### 3. Evaluate an Individual Configuration

```bash
# Evaluate only the SFT baseline
python src/eval_all.py --file 03_sft_baseline.jsonl

# Output evaluation metrics as structured JSON
python src/eval_all.py --file 04_sft_hard_cd.jsonl --json
```

### 4. Run FSM Schema Regex Unit Tests (CPU)

Validate the dynamic regex generation and static schema-checking algorithms:

```bash
python src/constrained_decoder.py
```

### 5. Run Number Bloat Post-Processing Demo

```bash
python src/postprocess.py
```

---

## Google Colab Full GPU Reproduction

If you wish to re-execute full autoregressive neural inference or train the QLoRA adapters from scratch, interactive notebooks are provided:

| Notebook | Description | Colab Link |
|:---|:---|:---:|
| `01_sft_and_constrained_decoding.ipynb` | Fine-tune Llama-3-8B via QLoRA & run Outlines FSM constrained decoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CalvinL10/text2sql-constrained/blob/main/notebooks/01_sft_and_constrained_decoding.ipynb) |
| `02_base_model_cd_ablation.ipynb` | Zero-shot inference vs. Base + Outlines FSM constrained decoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CalvinL10/text2sql-constrained/blob/main/notebooks/02_base_model_cd_ablation.ipynb) |
| `03_two_stage_execution_feedback_beam.ipynb` | Stage 1 greedy + Stage 2 Beam Search ($k=5$) with live SQLite feedback | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CalvinL10/text2sql-constrained/blob/main/notebooks/03_two_stage_execution_feedback_beam.ipynb) |

*Hardware Note: Model fine-tuning and full inference require an NVIDIA T4 GPU (16 GB VRAM) using 4-bit quantization.*

---

## Repository Structure

```
text2sql-constrained/
├── .github/
│   └── workflows/
│       └── eval-ci.yml               # Automated CI verifying CPU evaluation & FSM tests
├── data/
│   └── test.db                       # 24.4 MB SQLite database for exact execution evaluation
├── figures/
│   ├── fig1_loss_curve.pdf / .png    # Training & evaluation loss curves (QLoRA)
│   ├── fig2_performance_bars.pdf/.png# Performance comparison bar chart with drop annotations
│   ├── fig3_execution_pipeline.pdf/.png# Flowchart of two-stage execution feedback
│   ├── fig2_performance_bars.py     # Matplotlib generation script for Fig 2
│   ├── fig3_execution_pipeline.py    # Graphviz generation script for Fig 3
│   └── plot_loss_curve.py            # Matplotlib generation script for Fig 1
├── notebooks/
│   ├── 01_sft_and_constrained_decoding.ipynb
│   ├── 02_base_model_cd_ablation.ipynb
│   └── 03_two_stage_execution_feedback_beam.ipynb
├── paper/
│   ├── Robust_Text_to_SQL_Generation_NeurIPS_2024.pdf # Complete final research report
│   └── src/                          # LaTeX source code, style files, and figures
├── predictions/                      # Complete model generation outputs (2,000 samples each)
│   ├── 01_base_zeroshot.jsonl
│   ├── 02_base_constrained_decoding.jsonl
│   ├── 03_sft_baseline.jsonl
│   ├── 04_sft_hard_cd.jsonl
│   ├── 05_sft_postfix.jsonl
│   ├── 06_sft_cd_postfix.jsonl
│   ├── 07_hybrid_v2.jsonl
│   ├── 08_hybrid_v2_postfix.jsonl
│   └── 09_two_stage_beam_feedback.jsonl
├── src/
│   ├── __init__.py
│   ├── constrained_decoder.py        # Outlines regex-to-DFA FSM logit masking logic
│   ├── eval_all.py                   # High-performance sub-second evaluation benchmark
│   ├── postprocess.py                # Number bloat heuristic mitigation
│   └── hybrid_inference.py           # Schema-aware fallback routing engine
├── .gitignore
├── LICENSE                           # MIT License
├── pyproject.toml                    # Standard Python project packaging
├── requirements.txt                  # Minimal reproduction dependencies
└── README.md                         # Documentation & benchmark report
```

---

## Citation & Academic Reference

If you find this codebase or research report helpful in your work, please cite:

```bibtex
@article{liu2024robusttext2sql,
  title={Robust Text-to-SQL Generation via Fine-Tuning and Constrained Decoding},
  author={Liu, Zishun and Tang, Junzhe and Fan, Yunpu and Baheti, Sreekant and Subash, Ashwath},
  journal={USC CSCI 566 Deep Learning Research Report},
  year={2024},
  institution={University of Southern California},
  url={https://github.com/CalvinL10/text2sql-constrained}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
