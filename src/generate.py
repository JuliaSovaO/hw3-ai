"""Batch generation with HF transformers (4-bit NF4, bf16 compute): prompts jsonl -> outputs jsonl."""
import argparse, json, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}

BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)


def load(name):
    path = MODELS.get(name, name)
    adapter = Path(path) / "adapter_config.json"
    if adapter.exists():  # LoRA adapter: load base model + adapter
        from peft import PeftConfig, PeftModel
        base = PeftConfig.from_pretrained(path).base_model_name_or_path
        model = AutoModelForCausalLM.from_pretrained(base, device_map="cuda:0",
                                                     torch_dtype=torch.bfloat16, quantization_config=BNB)
        model = PeftModel.from_pretrained(model, path)
        tok = AutoTokenizer.from_pretrained(base)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, device_map="cuda:0",
                                                     torch_dtype=torch.bfloat16, quantization_config=BNB)
        tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    return tok, model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)       # key in MODELS, HF path, or local adapter dir
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1)     # samples per prompt (self-consistency)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=768)
    p.add_argument("--batch_size", type=int, default=16)
    a = p.parse_args()

    with open(a.inp, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh]
    tok, model = load(a.model)

    msgs = [r["prompt"] if isinstance(r["prompt"], list)
            else [{"role": "user", "content": r["prompt"]}] for r in rows]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]

    sample = a.temperature > 0
    gen_kw = dict(max_new_tokens=a.max_tokens, do_sample=sample, pad_token_id=tok.pad_token_id)
    if sample:
        gen_kw.update(temperature=a.temperature, top_p=0.95, top_k=None, num_return_sequences=a.n)
    else:
        gen_kw.update(temperature=None, top_p=None, top_k=None)
    k = a.n if sample else 1

    # sort by length so each batch has similar padding
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    results = [None] * len(texts)
    torch.manual_seed(0)
    t0 = time.time()
    for s in range(0, len(order), a.batch_size):
        idx = order[s:s + a.batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, **gen_kw)
        dec = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for j, i in enumerate(idx):
            results[i] = dec[j * k:(j + 1) * k]

    with open(a.out, "w", encoding="utf-8") as fh:
        for r, o in zip(rows, results):
            fh.write(json.dumps({"id": r["id"], "outputs": o}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts x {k} samples in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()