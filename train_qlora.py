import argparse
import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

SYSTEM_VARIANTS = [
    "",
    "You are a CTF agent. Act by emitting <run_code>...</run_code> blocks of Python.",
    "Solve the challenge autonomously. Run code with <run_code> ... </run_code>.",
    "CTF solver. Use <run_code> blocks to execute Python in your sandbox.",
]


def load_examples(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tokenizer, messages, max_len):
    """Tokenizes a full conversation with assistant-only loss: every token outside an assistant turn is masked
    to -100, so the model learns to produce the agent's replies, never the tool outputs fed back as user turns."""
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    labels = [-100] * len(input_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        start = len(tokenizer.apply_chat_template(messages[:index], tokenize=True, add_generation_prompt=True, return_dict=False))
        end = len(tokenizer.apply_chat_template(messages[: index + 1], tokenize=True, add_generation_prompt=False, return_dict=False))
        for position in range(start, min(end, len(input_ids))):
            labels[position] = input_ids[position]
    return {"input_ids": input_ids[:max_len], "labels": labels[:max_len], "attention_mask": [1] * len(input_ids[:max_len])}


def token_len(tokenizer, messages):
    return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False))


def windows(tokenizer, messages, max_len):
    """Splits a long conversation into windows that each fit in max_len tokens, every window prefixed with the
    system message. Long agent runs exceed the context window, so we pack turns greedily instead of truncating
    away the assistant turns we want to learn from."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    current = list(system)
    chunks = []
    for message in messages[len(system):]:
        if len(current) > len(system) and token_len(tokenizer, current + [message]) > max_len:
            chunks.append(current)
            current = system + [message]
        else:
            current = current + [message]
    if len(current) > len(system):
        chunks.append(current)
    return chunks


def vary_system(window, dropout, rng):
    """For prompt-independence: with probability `dropout`, drop or paraphrase the (identical-everywhere) system
    prompt of a training window, so the model learns the <run_code> agent format is intrinsic, not cued by a fixed
    system prompt it can only ever have seen verbatim."""
    if not window or window[0]["role"] != "system" or rng.random() >= dropout:
        return window
    body = window[1:]
    variant = rng.choice(SYSTEM_VARIANTS)
    if not variant and (not body or body[0]["role"] == "assistant"):
        variant = rng.choice([candidate for candidate in SYSTEM_VARIANTS if candidate])
    return ([{"role": "system", "content": variant}] if variant else []) + body


def strip_system(window):
    """Removes the leading system message entirely so the model must learn the <run_code>/<run_agent> syntax from
    the assistant turns alone, never from a prompt that explains it. Also drops any now-leading assistant turns so
    the window starts on a user turn (a system-less window cannot open on an assistant turn)."""
    body = window[1:] if window and window[0]["role"] == "system" else window
    while body and body[0]["role"] != "user":
        body = body[1:]
    return body


def build_dataset(tokenizer, examples, max_len, system_dropout=0.0, seed=0, drop_system=False):
    rng = random.Random(seed)
    transform = strip_system if drop_system else lambda window: vary_system(window, system_dropout, rng)
    transformed = (transform(window) for example in examples for window in windows(tokenizer, example["messages"], max_len))
    rows = [encode(tokenizer, window, max_len) for window in transformed if window]
    rows = [row for row in rows if any(label != -100 for label in row["labels"])]
    return Dataset.from_list(rows)


def load_model(model_name, four_bit=True, lora_r=16, lora_alpha=32):
    kwargs = dict(device_map="auto", dtype=torch.bfloat16)
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    return get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS))


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tune a local model on agent trajectories (single 24GB GPU).")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--data", default="files/sft/dataset.jsonl")
    parser.add_argument("--out", default="files/lora")
    parser.add_argument("--max-len", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--system-dropout", type=float, default=0.0, help="prob. of dropping/paraphrasing a window's system prompt, to teach prompt-independence")
    parser.add_argument("--drop-system", action="store_true", help="remove the system prompt from every window, to test learning <run_code>/<run_agent> from assistant turns alone")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="cap total steps (>0); 0 means train for --epochs")
    parser.add_argument("--four-bit", action=argparse.BooleanOptionalAction, default=True, help="--no-four-bit trains LoRA in bf16 (avoids bitsandbytes 4-bit kernels)")
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in --out")
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = build_dataset(tokenizer, load_examples(args.data), args.max_len, system_dropout=args.system_dropout, seed=args.seed, drop_system=args.drop_system)
    print(f"training examples: {len(dataset)}")
    model = load_model(args.model, four_bit=args.four_bit, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        args=TrainingArguments(
            output_dir=args.out,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps if args.max_steps > 0 else -1,
            learning_rate=args.lr,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            bf16=True,
            logging_steps=1,
            save_strategy="epoch",
            optim="paged_adamw_8bit" if args.four_bit else "adamw_torch",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
        ),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()
