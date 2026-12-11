"""Batch generation with vLLM: prompts jsonl -> outputs jsonl."""
import argparse, json, time
from vllm import LLM, SamplingParams

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)       # key in MODELS or HF/local path
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1)     # samples per prompt (self-consistency)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=768)
    p.add_argument("--quant", default="fp8")       # "none" for full precision
    p.add_argument("--max_model_len", type=int, default=2048)
    p.add_argument("--gpu_util", type=float, default=0.88)
    p.add_argument("--max_num_seqs", type=int, default=64)
    a = p.parse_args()

    with open(a.inp, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh]

    llm = LLM(
        model=MODELS.get(a.model, a.model),
        quantization=None if a.quant == "none" else a.quant,
        dtype="bfloat16",
        max_model_len=a.max_model_len,
        max_num_seqs=a.max_num_seqs,
        gpu_memory_utilization=a.gpu_util,
        enforce_eager=True,                        # no CUDA graphs, saves ~1 GB
        limit_mm_per_prompt={"image": 0},          # text only, skip vision memory
        seed=0,
    )
    sp = SamplingParams(n=a.n, temperature=a.temperature,
                        top_p=0.95 if a.temperature > 0 else 1.0,
                        max_tokens=a.max_tokens, seed=0)
    msgs = [r["prompt"] if isinstance(r["prompt"], list)
            else [{"role": "user", "content": r["prompt"]}] for r in rows]

    t0 = time.time()
    outs = llm.chat(msgs, sp, use_tqdm=False)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r, o in zip(rows, outs):
            fh.write(json.dumps({"id": r["id"], "outputs": [c.text for c in o.outputs]},
                                ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts x {a.n} samples in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()