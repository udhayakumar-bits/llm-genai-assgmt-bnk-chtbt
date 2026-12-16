"""Part B2 QLoRA training entry point; requires the completed Step 4 CPT checkpoint.

This setup is prepared but intentionally not launched until the checkpoint exists.
Install the pinned dependencies in requirements-qlora.txt in a GPU runtime.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True,
                        help="Step 4 CPT checkpoint directory (or compatible model id if deliberately switching).")
    parser.add_argument("--output-dir", default="part-b-qlora-adapter")
    parser.add_argument("--adapter", choices=["A", "B", "C"], default="B")
    parser.add_argument("--max-steps", type=int, default=50)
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
    bfloat = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bfloat else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), use_fast=True)
    if not tokenizer.chat_template:
        raise ValueError("Checkpoint tokenizer has no chat_template; configure the model's documented template first.")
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

    data_dir = Path(__file__).resolve().parent
    ds = load_dataset("json", data_files={
        "train": str(data_dir / "instruction_train.jsonl"),
        "eval": str(data_dir / "instruction_eval.jsonl"),
    })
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
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=10,
        save_strategy="steps",
        save_steps=10,
        save_total_limit=2,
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
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved QLoRA adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
