# Indian Constitution & IPC Q&A

**Fine-tune Flan-T5 with LoRA for legal question-answering on Indian constitutional and penal law.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/im-di4blo/indian-constitution-qa-flan-t5/blob/main/Indian_Constitution_Finetune_Final.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-NyayaGPT-yellow)](https://huggingface.co/im-di4blo/NyayaGPT)

---

A single-notebook pipeline that adapts [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base) to answer questions about the Indian Constitution and Indian Penal Code (IPC). The project loads 3,311 curated instruction–response pairs, trains lightweight LoRA adapters, evaluates with multiple NLP metrics, and deploys the fine-tuned model as **[NyayaGPT](https://huggingface.co/im-di4blo/NyayaGPT)** on the Hugging Face Hub.

---

## Table of Contents

| # | Section |
|---|---------|
| 1 | [Features](#features) |
| 2 | [Tech Stack & Prerequisites](#tech-stack--prerequisites) |
| 3 | [Architecture](#architecture) |
| 4 | [Project Structure](#project-structure) |
| 5 | [User Instructions](#user-instructions) |
| 6 | [Developer Instructions](#developer-instructions) |
| 7 | [Contributor Expectations](#contributor-expectations) |
| 8 | [Known Issues](#known-issues) |

---

## Features

| Category | Capability |
|----------|------------|
| **Domain** | Indian Constitution articles, IPC clauses, landmark case summaries |
| **Training** | LoRA PEFT on Flan-T5-base — only ~5.2% of parameters updated |
| **Precision** | Native bfloat16 on supported GPUs (A100, L4) |
| **Evaluation** | ROUGE, BLEU, chrF++, Exact Match, perplexity, use-case & human-style scores |
| **Inference** | Beam-search generation with interactive Q&A cells |
| **Deployment** | Merge LoRA → push to Hugging Face Hub with auto-generated model card |
| **Portability** | Runs on Google Colab (free T4 GPU) or local Windows with CUDA |
| **Deployed model** | [`im-di4blo/NyayaGPT`](https://huggingface.co/im-di4blo/NyayaGPT) on Hugging Face Hub |

---

## Tech Stack & Prerequisites

### Stack

| Layer | Technology |
|-------|------------|
| Base model | `google/flan-t5-base` (250M, encoder–decoder) |
| Deployed model | [`im-di4blo/NyayaGPT`](https://huggingface.co/im-di4blo/NyayaGPT) |
| Fine-tuning | PEFT / LoRA (`r=32`, `alpha=64`) |
| Framework | PyTorch 2.6, Hugging Face Transformers, Datasets, Accelerate |
| Metrics | rouge-score, sacrebleu, scikit-learn |
| Runtime | Jupyter / ipykernel |
| Dataset | [`nisaar/Articles_Constitution_3300_Instruction_Set`](https://huggingface.co/datasets/nisaar/Articles_Constitution_3300_Instruction_Set) |

### Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU VRAM | 16 GB (Colab T4) | NVIDIA A100 40 GB |
| CUDA | 11.8+ (Colab) | 12.4 (local Windows) |
| RAM | 8 GB | 16 GB+ |
| Disk | 10 GB free | 15 GB+ |
| Python | 3.10+ (Colab) | **3.10** (local Windows — not 3.11+) |

### Install (local Windows)

```powershell
# 1. Create venv (Python 3.10 required — not 3.11+)
python3.10 -m venv venv310

# 2. Install PyTorch with CUDA 12.4
.\venv310\Scripts\pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124

# 3. Install project deps
.\venv310\Scripts\pip install -r requirements.txt

# 4. Register Jupyter kernel
.\venv310\Scripts\python.exe -m ipykernel install --user --name=venv310 --display-name="Python 3.10 (venv310)"
```

### Run on Google Colab (recommended)

| Step | Action |
|------|--------|
| 1 | Click **Open in Colab** badge above (or upload `Indian_Constitution_Finetune_Final.ipynb` to [colab.research.google.com](https://colab.research.google.com)) |
| 2 | Go to **Runtime → Change runtime type → GPU** (T4 or better) |
| 3 | Run the install cell, then **restart the runtime** |
| 4 | Run all cells top-to-bottom |

> Colab ships with CUDA-enabled PyTorch — no manual wheel install needed.

---

## Architecture

### End-to-end pipeline

```mermaid
flowchart TB
    subgraph INPUT["① Data Ingestion"]
        HF["Hugging Face Hub<br/>nisaar/Articles_Constitution_3300_Instruction_Set"]
        RAW["3,311 raw samples<br/>instruction · input · output"]
        MAP["Schema mapping<br/>→ Instruction + Response"]
        HF --> RAW --> MAP
    end

    subgraph SPLIT["② Split & Tokenize"]
        SPLIT_OP["90/10 split · seed=42<br/>Train: 2,979 · Val: 332"]
        ENC["Encoder input<br/>question: {Instruction} answer:"]
        DEC["Decoder target<br/>Response via text_target="]
        TOK["Tokenizer · max_length=512 · truncation"]
        MAP --> SPLIT_OP --> TOK
        TOK --> ENC
        TOK --> DEC
    end

    subgraph MODEL["③ Model & LoRA"]
        BASE["google/flan-t5-base<br/>250M params · bfloat16"]
        LORA["LoRA adapters<br/>r=32 · α=64 · dropout=0.05"]
        TARGETS["Target modules<br/>q · k · v · o · wi_0 · wi_1 · wo"]
        TRAINABLE["13.6M trainable / 261M total<br/>~5.19%"]
        BASE --> LORA --> TARGETS --> TRAINABLE
    end

    subgraph TRAIN["④ Training Loop"]
        ARGS["Seq2SeqTrainingArguments<br/>LR 2e-4 · cosine · AdamW fused<br/>batch 16 × accum 2 = eff. 32<br/>15 epochs · warmup 150"]
        TRAINER["Seq2SeqTrainer<br/>eval every 100 steps · bf16"]
        CKPT["Checkpoints → ./constitution_qa_model"]
        TRAINABLE --> ARGS --> TRAINER --> CKPT
    end

    subgraph EVAL["⑤ Evaluation"]
        METRICS["ROUGE-L/1/2 · BLEU · chrF++<br/>Exact Match · Perplexity"]
        HUMAN["Human-style proxies<br/>fluency · coherence · factual"]
        USECASE["Use-case scores<br/>relevance · completeness"]
        TRAINER --> METRICS
        TRAINER --> HUMAN
        TRAINER --> USECASE
    end

    subgraph INFER["⑥ Inference & Deploy"]
        GEN["generate() · beam=4 · no_repeat_ngram=3"]
        QA["Interactive Q&A cells"]
        MERGE["merge_and_unload() → float32"]
        HUB["NyayaGPT on Hugging Face Hub<br/>im-di4blo/NyayaGPT"]
        CKPT --> GEN --> QA
        CKPT --> MERGE --> HUB
    end

    DEC --> TRAINER
    ENC --> TRAINER

    style INPUT fill:#e8f4fd,stroke:#2196F3
    style SPLIT fill:#fff3e0,stroke:#FF9800
    style MODEL fill:#f3e5f5,stroke:#9C27B0
    style TRAIN fill:#e8f5e9,stroke:#4CAF50
    style EVAL fill:#fce4ec,stroke:#E91E63
    style INFER fill:#e0f2f1,stroke:#009688
```

### Seq2Seq data flow (per sample)

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Instruction (+ optional Context)                                       │
│  "Explain Article 21..."                                                │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  ENCODER INPUT                                                          │
│  "question: Explain Article 21... answer:"                              │
│  → tokenize(max_length=512) → input_ids, attention_mask                 │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                 ▼
┌──────────────────────────┐      ┌─────────────────────────────────────────┐
│  Flan-T5 Encoder         │      │  DECODER LABELS (separate tokenization) │
│  Self-attention + LoRA   │      │  Response text → labels (pad → -100)    │
└────────────┬─────────────┘      └─────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────┐
│  Flan-T5 Decoder + LoRA  │  ← cross-entropy loss vs. labels
│  Autoregressive generate │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Generated legal answer  │
└──────────────────────────┘
```

### Training configuration

| Parameter | Value |
|-----------|-------|
| `MAX_LENGTH` | 512 |
| `BATCH_SIZE` | 16 (effective 32 with grad accum 2) |
| `EPOCHS` | 15 (config cell shows 30; trainer uses 15) |
| `LEARNING_RATE` | 2e-4 |
| `WARMUP_STEPS` | 150 |
| `EVAL_STEPS` / `SAVE_STEPS` | 100 |
| Optimizer | `adamw_torch_fused` |
| Scheduler | Cosine annealing |
| Precision | `bf16=True` |
| Best model metric | `eval_loss` (lower is better) |

### Benchmark results (A100, best checkpoint)

| Metric | Value |
|--------|-------|
| Validation Loss | 1.485 |
| Perplexity | 4.42 |
| ROUGE-L | 28.30% |
| ROUGE-1 | 38.83% |
| ROUGE-2 | 20.42% |
| BLEU | 6.91 |
| chrF++ | 25.43 |
| Exact Match | 0.00% |
| Training time | ~1 h 22 min |
| Peak VRAM | ~34 GB |

---

## Project Structure

```
Grill-Assignment-4/
│
├── Indian_Constitution_Finetune_Final.ipynb   # Main training & evaluation notebook (15 sections)
├── requirements.txt                           # Python dependencies
├── Model.md                                   # Hugging Face model card (full specs & results)
└── README.md                                  # This file
```

### Notebook sections

| § | Section | Purpose |
|---|---------|---------|
| 0 | Install & GPU check | Verify CUDA and dependencies |
| 1 | Configuration | Hyperparameters and paths |
| 2 | Load Dataset | Fetch & map HF dataset schema |
| 3 | Preprocess Data | Tokenize encoder/decoder separately |
| 4 | Load Model | Flan-T5 + LoRA adapters |
| 5 | Evaluation Metrics | ROUGE, BLEU, chrF++, human-style |
| 6 | Training Setup | Seq2SeqTrainer configuration |
| 7 | Train Model | Full fine-tuning run |
| 8–10 | Evaluate | Validation metrics & perplexity |
| 11–12 | Predictions & Q&A | Sample and interactive inference |
| 13–14 | Save & Summary | Local checkpoint + run recap |
| 15 | Hugging Face Deploy | Merge LoRA and push to Hub |

### Generated at runtime (not in repo)

| Path | Contents |
|------|----------|
| `./constitution_qa_model/` | Training checkpoints |
| `./final_model/` | Saved merged/final weights |
| `./hf_upload_model/` | Staging dir for Hub upload |
| `./logs/` | Training logs |

---

## User Instructions

For anyone who wants to **ask legal questions** using a trained model.

### Option A — Use NyayaGPT on Hugging Face

**Model:** [`im-di4blo/NyayaGPT`](https://huggingface.co/im-di4blo/NyayaGPT)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

REPO_ID = "im-di4blo/NyayaGPT"

tokenizer = AutoTokenizer.from_pretrained(REPO_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(REPO_ID)
model.eval()

def ask(question):
    inputs = tokenizer(
        f"question: {question} answer:",
        return_tensors="pt", truncation=True, max_length=512
    )
    outputs = model.generate(
        **inputs, max_new_tokens=256,
        num_beams=4, no_repeat_ngram_size=3, early_stopping=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

print(ask("What is the significance of Article 32?"))
```

### Option B — Google Colab

| Step | Action |
|------|--------|
| 1 | Open notebook in Colab via badge at top of this README |
| 2 | Enable GPU runtime (T4) |
| 3 | Run all cells — training takes ~1–2 h on T4 |
| 4 | Use **§12 Interactive Q&A** to test questions |

### Option C — Interactive cells locally

| Step | Action |
|------|--------|
| 1 | Open `Indian_Constitution_Finetune_Final.ipynb` in VS Code / Jupyter |
| 2 | Run sections 1–7 to train (or skip to §11 if checkpoint exists) |
| 3 | Run **§12 Interactive Q&A** and pass your question string |
| 4 | Review output — always cross-check against official legal texts |

### Sample questions

| Type | Example |
|------|---------|
| Constitutional | *What does Article 21 guarantee?* |
| Fundamental Rights | *What are Fundamental Rights under the Constitution?* |
| Emergency | *Who can declare a national emergency?* |
| Case analysis | *Explain the legal reasoning in Kesavananda Bharati.* |

> **Disclaimer:** This is a research prototype. It is **not** a substitute for qualified legal counsel.

---

## Developer Instructions

For contributors extending training, evaluation, or deployment.

### Quick start

```text
1. Clone repo
2. Set up Python 3.10 venv + CUDA PyTorch (see Prerequisites)
3. pip install -r requirements.txt
4. Open notebook → select correct kernel → Run All
```

### Platform-specific notes

| Platform | Python | PyTorch wheel | Notes |
|----------|--------|---------------|-------|
| **Google Colab** | 3.10+ | Pre-installed (CUDA) | **Recommended** — free T4 GPU; use Colab badge; restart runtime after install |
| Windows local | 3.10 | `2.6.0+cu124` | Register `venv310` kernel; manual CUDA PyTorch install |

### Key development rules

| Rule | Why |
|------|-----|
| Tokenize input and label **separately** | Prevents autoencoder-style training bug |
| Use `text_target=` for decoder labels | Correct seq2seq supervision |
| Replace `-100` on padded label tokens | Excludes padding from loss |
| Use `preprocess_logits_for_metrics` | Avoids ~310 GB eval OOM on large vocab |
| Restart kernel after `pip install` | Fixes `SentencePiece library not found` |
| Run cells top-to-bottom | Prevents `NameError` on config vars |

### Hugging Face deployment (§15)

| Step | Action |
|------|--------|
| 1 | Create a [HF write token](https://huggingface.co/settings/tokens) |
| 2 | Set `HF_TOKEN` and `HF_USERNAME` in the notebook cell |
| 3 | Run merge → `merge_and_unload()` casts to float32 |
| 4 | Notebook pushes to your HF repo (deployed as [`im-di4blo/NyayaGPT`](https://huggingface.co/im-di4blo/NyayaGPT)) |
| 5 | Verify with the built-in Hub download test cell |

### Troubleshooting

| Symptom | Fix |
|---------|-----|
| `CUDA not available` | Colab: enable GPU runtime. Local: reinstall PyTorch with `cu124` index |
| OOM during training | Lower `BATCH_SIZE` to 8 or 4; enable gradient checkpointing |
| OOM during eval | Ensure `preprocess_logits_for_metrics` is wired; reduce eval batch |
| Wrong answers / prompt echo | Retrain — old autoencoder checkpoints are invalid |
| `MAX_LENGTH` undefined | Kernel restart → Run All from top |

---

## Contributor Expectations

| Area | Expectation |
|------|-------------|
| **Code style** | Match existing notebook patterns; keep cells modular by section |
| **Commits** | Small, focused changes with clear messages |
| **Docs** | Update `Model.md` when metrics or hyperparameters change |
| **Testing** | Re-run eval cells and report ROUGE/BLEU deltas |
| **Data** | Do not commit checkpoints, venvs, or HF tokens |
| **Legal safety** | Flag hallucination risks in PR descriptions |
| **Placeholders** | Replace `[PLACEHOLDER]` fields in `Model.md` before publishing |

### Team

Sagar Varshney · Saarthak Vats · Sachin Kumar · Riya Nagar · Rimjhim Tripathi · Sania Saxena · Prakhar Shukla · Alok Kumar Singh · Prince Yadav · Saksham Gupta

---

## Known Issues

| Issue | Impact | Workaround |
|-------|--------|------------|
| **Article confusion** | Model conflates related articles (e.g., 32 ↔ 21) | Break questions into single-article queries; verify against official text |
| **0% exact match** | Outputs paraphrase rather than quote statutes | Expected for generative QA; use ROUGE/chrF++ instead |
| **Factual hallucination** | Plausible but incorrect legal statements | Human review required; do not use in formal proceedings |
| **Static dataset** | No post-training legislative or case-law updates | Re-fine-tune when newer data is available |
| **English only** | Non-English queries produce unreliable output | Restrict to English prompts |
| **Notebook loads `./final_model`** | §4 expects a local checkpoint path | Change to `google/flan-t5-base` for fresh training |
| **Colab session timeout** | Long training runs may disconnect on free tier | Use Colab Pro or save checkpoints frequently (`save_steps=100`) |
| **Config vs trainer epoch mismatch** | Config prints 30 epochs; trainer runs 15 | Align `EPOCHS` and `num_train_epochs` before training |
| **PEFT re-run warning** | Re-executing §4 without restart stacks adapters | Restart kernel or call `model.unload()` first |

---

<p align="center">
  <strong>Made With 💗 by BlaZe</strong>
</p>
