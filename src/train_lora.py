"""QLoRA SFT of Gemma-3-4B on verified PoT solutions (loss only on the assistant turn)."""
import argparse, json
from pathlib import Path
import math

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from generate import MODELS, BNB

# language model only (skip the vision tower)
LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def encode(tok, messages, max_len):
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(messages[-1]["content"] + "<end_of_turn>\n", add_special_tokens=False).input_ids
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids}

def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask,
            "token_type_ids": torch.zeros_like(ids)}  # Gemma 3 needs it in training mode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemma")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max_len", type=int, default=1024)
    a = p.parse_args()

    path = MODELS.get(a.model, a.model)
    tok = AutoTokenizer.from_pretrained(path)
    with open(a.data, encoding="utf-8") as fh:
        # drop the one-shot example: the fine-tuned model is used with the short v5 prompt
        rows = [json.loads(l)["messages"][2:] for l in fh]
    enc = [encode(tok, m, 10**6) for m in rows]
    lens = sorted(len(e["input_ids"]) for e in enc)
    data = [e for e in enc if len(e["input_ids"]) <= a.max_len]
    print(f"train examples: {len(data)} of {len(rows)} | tokens median {lens[len(lens)//2]}, max {lens[-1]}")

    model = AutoModelForCausalLM.from_pretrained(path, device_map="cuda:0", torch_dtype=torch.bfloat16,
                                                 quantization_config=BNB)
    # keep weights in bf16 (prepare_model_for_kbit_training upcasts embeddings to fp32 -> OOM on 8 GB)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    total_steps = math.ceil(len(data) / 16 * a.epochs)
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * total_steps)), bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit", logging_steps=10, save_strategy="no",
        report_to=[], seed=0, remove_unused_columns=False, disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=data,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    trainer.train()

    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(Path(a.out) / "log_history.json", "w") as fh:
        json.dump(trainer.state.log_history, fh)
    print("final train loss:", trainer.state.log_history[-1].get("train_loss"))


if __name__ == "__main__":
    main()