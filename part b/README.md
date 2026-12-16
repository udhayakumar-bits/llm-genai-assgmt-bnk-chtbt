# Part B preparation

## B1 files

- `instruction_dataset.jsonl`: 50 curated examples in the required `instruction` / `response` JSONL format.
- `instruction_train.jsonl` and `instruction_eval.jsonl`: deterministic 40 / 10 split (seed 42).
- `b1_source_audit.csv`: regulator, exact cleaned source filename, question type, prompt pattern, response length, and split for every row.
- `b1_qc_report.json`: computed counts, checks, source coverage, and page evidence.
- `build_b1.py`: reproducibly rebuilds the three JSONL files and QC artifacts from `step1 & 2/regcomp_llm/domain_corpus`.

These are AI-assisted, source-grounded draft paraphrases, and the prompt template is documented in `b1_generation_prompt.md`. The source audit maps each answer to a cleaned source document. The manifest totals 1,299 PDF pages across the 18 documents represented in these 50 examples, above the 300-page minimum. The larger Step 1 corpus has 54 cleaned files; this B1 set draws from 18 of them across RBI, BIS, IRDAI, FATF, and SEBI. It is not an exhaustive one-example-per-file coverage of all 54.

The code checks structure, source-file existence, 30-word minimum, sentence count, split sizes, and prompt-pattern frequency. A seeded 15-row source spot-check is recorded in `b1_manual_spotcheck.md`. Please review and revise the examples in your own understanding before submission, as the assignment expects your own understanding and effort.

## B2 setup

`train_qlora.py` is prepared for Adapter B (rank 16, alpha 32, `q_proj` and `v_proj`), 4-bit NF4 quantization, gradient checkpointing, and the tokenizer's chat template. It reads the B1 split files and requires `--model-path` to point to the completed Part A Step 4 CPT checkpoint. It does not run now because that checkpoint is not present yet. Defaults are deliberately modest for this 40-row training split: 50 max steps, batch size 1, gradient accumulation 8, and evaluation every 10 steps. Review the learning curve and evaluation loss when training is eventually run; adjust steps to avoid overfitting.

Install the dependencies in a CUDA-enabled runtime with a PyTorch build compatible with that GPU. The script expects the recent TRL `SFTConfig` / conversational dataset API. Do not use the original base model in place of the CPT checkpoint unless the group explicitly decides to switch models and records the rationale.

## Remaining dependency

Part B3 needs the trained adapter and should use the same three domain prompts saved for Part A Step 3 baseline inference. Those prompts are not in this repository yet.
