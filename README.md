# Assignment 1A — Domain LLM CPT and QLoRA

This repository contains the assignment brief and working files for **Assignment 1A: Building and Fine-Tuning a Domain-Specific LLM**. The assignment has two parts:

For the JL clone workflow, launch Jupyter from the cloned repository root. The notebooks use the repository-relative data folder `step1 & 2/regcomp_llm/`.

- **Part A — Continual Pre-Training (CPT), 10 marks:** collect and clean a domain corpus, tokenize and pack it, inspect and train a base model, then evaluate domain perplexity and general-knowledge retention.
- **Part B — QLoRA Instruction Fine-Tuning, 5 marks:** create an instruction dataset, fine-tune an adapter, and evaluate its domain responses.

The shared domain corpus in this workspace is financial and regulatory material from RBI, SEBI, IRDAI, BIS, and FATF. The Step 2 notebook selects `Qwen/Qwen2.5-1.5B` and its pretrained tokenizer. Keep the same model/tokenizer through CPT and Part B unless the group documents a deliberate model change.

## Current status

| Work | Status | Evidence / next dependency |
|---|---|---|
| Part A, Step 1 — PDF extraction and cleaning | Complete | Notebook, cleaned corpus, manifest, cleaning funnel, and extraction/removal reports are under `step1 & 2/`. |
| Part A, Step 2 — tokenization and packing | Complete | Notebook, packed Parquet files, and token/packing reports are under `step1 & 2/regcomp_llm/`. |
| Part A, Step 3 — model inspection and base inference | Notebook present; outputs need a JL run | `step 3,4,5/Steps3_4_5_CPT_Training_Evaluation.ipynb` contains the Step 3 code. Re-run it against the checked-in Step 2 data and save the reports and baseline outputs. |
| Part A, Step 4 — CPT training and loss analysis | Pending run evidence/checkpoint | The training code is present, but the uploaded notebook has no saved training results or CPT checkpoint. Save the final CPT model and tokenizer for Part B. |
| Part A, Step 5 — perplexity and forgetting evaluation | Pending run evidence | Requires the CPT checkpoint and held-out eval data; save the comparisons and completed qualitative verdicts. |
| Part B1 — instruction dataset | Draft created and QC checked | 50 examples, 40 train / 10 eval, from 18 cleaned documents representing 1,299 PDF pages. Review and revise the AI-assisted drafts before submission. See `part b/README.md`. |
| Part B2 — QLoRA fine-tuning | Setup prepared; training pending | `part b/train_qlora.py` is configured for Adapter B and needs the Step 4 CPT checkpoint and a CUDA runtime. |
| Part B3 — adapter evaluation | Pending | Requires the trained adapter and the same three domain prompts used for Step 3 baseline inference. |

The assignment screenshot lists a submission deadline of **19 December 2026, 11:00 PM**. Check the course site for any updated deadline or instructions.

## Repository layout

```text
.
├── Assignment 1A - CPT and SFT.docx       # Full brief and marking breakdown
├── Enterprise_Variants_All_Assignments.pdf # Enterprise domain variants
├── Asign snip.png                          # Submission-channel requirements
├── step1 & 2/
│   ├── Step 1 guide ...docx                 # Step 1 workflow and write-up guidance
│   ├── Step 2 guide ...docx                 # Step 2 workflow and write-up guidance
│   ├── Step1_Data_Collection_Cleaning.ipynb
│   ├── Step2_Tokenization_Packing.ipynb
│   └── regcomp_llm/
│       ├── domain_corpus/                   # 54 cleaned text documents
│       ├── packed/                          # Train/eval Parquet and packing metadata
│       └── reports/                         # Cleaning and tokenization reports
├── step 3,4,5/                              # Step 3–5 notebook
└── part b/
    ├── README.md                            # Detailed Part B notes and dependencies
    ├── instruction_dataset.jsonl            # Combined 50-row B1 dataset
    ├── instruction_train.jsonl              # 40-row training split
    ├── instruction_eval.jsonl               # 10-row evaluation split
    ├── b1_source_audit.csv                   # Source mapping and row-level metadata
    ├── b1_qc_report.json                    # Computed B1 checks
    ├── b1_manual_spotcheck.md                # Seeded 15-row source spot-check record
    ├── b1_generation_prompt.md               # AI-assisted drafting prompt template
    ├── build_b1.py                           # Rebuilds B1 files from the cleaned corpus
    ├── train_qlora.py                        # Prepared B2 training entry point
    └── requirements-qlora.txt                # Python package names for GPU environment
```

## Completed Part A work

### Step 1: corpus collection and cleaning

The Step 1 notebook processed 61 PDFs and retained 54 documents. The final corpus contains 996,318 words. Deduplication removed seven near-duplicate documents and 82,536 words, the largest reduction in the reported funnel. The saved manifest and reports are in `step1 & 2/regcomp_llm/reports/`; the cleaned `.txt` files are in `step1 & 2/regcomp_llm/domain_corpus/`.

### Step 2: tokenization and packing

The Step 2 notebook uses the Qwen2.5-1.5B tokenizer, wraps documents with the configured BOS/EOS token, and splits documents into train/eval before packing. Its saved report records 1,519,837 total tokens, a 28,145-token average document length, 1,483 packed sequences at length 1,024, and 1,245 tokens dropped from final partial blocks (0.08%). The packed Parquet files and `packing_meta.json` are under `step1 & 2/regcomp_llm/packed/`.

The held-out split contains five documents, all from RBI and BIS; FATF, IRDAI, and SEBI have no document in that Part A evaluation split. Keep this limitation in mind when interpreting Step 5 results. Part B has its own separate 80/20 instruction-data split.

## Part B1 details

The B1 dataset has 50 JSONL examples with exactly `instruction` and `response` fields. It includes factual, procedural, and comparative questions across five regulator sources. The recorded checks show a 40/10 split, a 30-word minimum response, no response over three sentences, and a maximum prompt-pattern share of 14%. Its cited source files represent 1,299 PDF pages, above the 300-page requirement shown in the submission screenshot.

The examples are **AI-assisted drafts**. Fifteen seeded rows were checked against their cited source documents, but this does not substitute for reviewing every answer. Before submission, read the sources, correct any issue, and revise the responses in your own understanding. The larger cleaned corpus has 54 files; the current B1 examples use 18 of them, so source coverage is not exhaustive.

To rebuild the combined JSONL, train/eval splits, audit CSV, and QC report from the Step 1 corpus, run from the repository root:

```powershell
python "part b/build_b1.py"
```

## Remaining work and handoff dependencies

1. Complete Part A Steps 3–5 in `step 3,4,5/`. Step 3 should save the base model’s three domain prompts and baseline outputs. Step 4 must save the CPT model and tokenizer. Step 5 should use the held-out evaluation set and compare base/CPT perplexity and general-domain outputs.
2. Once Step 4’s checkpoint is available, run the Part B2 setup with that checkpoint and a compatible CUDA environment. Default choice is **Adapter B** (`r=16`, `alpha=32`, target modules `q_proj` and `v_proj`) with 4-bit NF4 quantization. Check the training/evaluation losses for overfitting; the current instruction set is small.
3. For Part B3, evaluate the trained adapter on the same three domain prompts saved in Step 3, and record observations.
4. Assemble the final submission: notebook with visible outputs, exported HTML, `instruction_dataset.jsonl`, and the cleaned `domain_corpus/*.txt`, along with the required inferences and evaluation analysis.

Do not treat the prepared QLoRA script as a completed training run: no adapter has been trained yet. The QLoRA requirements are listed in `part b/requirements-qlora.txt`; install them in a GPU environment with a compatible PyTorch CUDA build before running training.
