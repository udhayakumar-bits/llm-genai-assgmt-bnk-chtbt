"""Part B2 QLoRA training entry point; requires the completed Step 4 CPT checkpoint.

This setup is prepared but intentionally not launched until the checkpoint exists.
Install the pinned dependencies in requirements-qlora.txt in a GPU runtime.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True,
                        help="Local Step 4 CPT checkpoint directory inside the cloned repository.")
    parser.add_argument("--output-dir", default="part-b-qlora-adapter")
    parser.add_argument("--adapter", choices=["A", "B", "C"], default="B")
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    checkpoint = Path(args.model_path)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"CPT checkpoint not found: {checkpoint}. Complete Part A Step 4 and pass its saved path."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires a CUDA GPU runtime.")
    capability_major, _ = torch.cuda.get_device_capability(0)
    bfloat = capability_major >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bfloat else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), use_fast=True)
    if not tokenizer.chat_template:
        # Qwen2.5 uses ChatML markers. Some base checkpoints omit the template
        # metadata even though they use the same tokenizer control tokens.
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )
        print("Tokenizer had no saved chat template; using the Qwen ChatML template.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint), quantization_config=quant, device_map="auto",
        torch_dtype=compute_dtype,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    configs = {
        "A": dict(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
        "B": dict(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"]),
        "C": dict(r=32, lora_alpha=32, target_modules=["q_proj", "v_proj", "o_proj"]),
    }
    lora = LoraConfig(task_type=TaskType.CAUSAL_LM, lora_dropout=0.05, bias="none", **configs[args.adapter])

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = Path(__file__).resolve().parent
    ds = load_dataset("json", data_files={
        "train": str(data_dir / "instruction_train.jsonl"),
        "eval": str(data_dir / "instruction_eval.jsonl"),
    })
    if not len(ds["train"]) or not len(ds["eval"]):
        raise ValueError("Instruction train/eval JSONL files must both contain examples.")
    def to_messages(example):
        return {"messages": [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]},
        ]}
    train_ds = ds["train"].map(to_messages, remove_columns=ds["train"].column_names)
    eval_ds = ds["eval"].map(to_messages, remove_columns=ds["eval"].column_names)

    training = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=5,
        save_strategy="steps",
        save_steps=5,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bfloat,
        fp16=not bfloat,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=training,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=lora,
    )
    train_result = trainer.train()
    trainer.save_metrics("train", train_result.metrics)
    eval_metrics = trainer.evaluate()
    trainer.save_metrics("eval", eval_metrics)
    trainer.save_state()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # B3 must use exactly the same three prompts as the Step 3 base-model run.
    baseline_path = (repo_root / "step1 & 2" / "regcomp_llm" / "reports" /
                     "baseline_outputs" / "base_model_domain_baseline.json")
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Step 3 baseline prompts not found: {baseline_path}. Run the Step 3 baseline cell first."
        )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    prompts = [row["prompt"] for row in baseline]
    if len(prompts) != 3:
        raise ValueError(f"Expected 3 Step 3 domain prompts, found {len(prompts)}.")

    model = trainer.model
    model.eval()
    model.config.use_cache = True
    generated = []
    device = next(model.parameters()).device
    for prompt in prompts:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(rendered, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        generated.append({"prompt": prompt, "response": answer})
    model.config.use_cache = False
    output_dir = Path(args.output_dir)
    (output_dir / "b3_domain_outputs.json").write_text(
        json.dumps(generated, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(generated).to_csv(output_dir / "b3_domain_outputs.csv", index=False)
    print(f"Saved Adapter B, metrics, and B3 generations to {output_dir}")


if __name__ == "__main__":
    main()
