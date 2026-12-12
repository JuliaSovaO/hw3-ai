---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Yuliia Sova
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Overview

The task is to make a 4B model (Gemma-3-4B-it or MamayLM-4B) solve grade-5 math word problems in Ukrainian. My final model is **Gemma-3-4B-it with a LoRA adapter trained on its own verified Python solutions**. The model writes a short program, I run it and take the printed number. It gets **0.970** on my validation split and **0.964** on the public leaderboard. Without fine-tuning, my best result was 0.953 on validation and 0.927 on the public leaderboard.

- Code: [github.com/JuliaSovaO/hw4-ai](https://github.com/JuliaSovaO/hw4-ai)
- Model: [yuljanvg/gemma-3-4b-it-ukr-math-pot-lora](https://huggingface.co/yuljanvg/gemma-3-4b-it-ukr-math-pot-lora)
- Selected Kaggle submissions: `submission_v3_gemma_sft_pot5_cot.csv` (fine-tuned, public 0.964) and `submission_v2_gemma_pot3_cot.csv` (best prompting, public 0.927)

## Setup

All comparisons use one fixed validation split: 300 problems from `train.csv`, stratified by skill (seed 42). The other 1,226 problems are my train split, used only for few-shot examples and fine-tuning data. The test set is used only for final predictions.

I worked on a laptop RTX 5070 with 8 GB. vLLM did not start on this GPU, so I generate with Hugging Face `transformers`: 4-bit NF4 weights, bf16 compute, greedy decoding, batching. One pass over the test set takes 30 to 40 minutes.

The answer is the number after "Відповідь" or the number the program prints, converted to the canonical format. A non-integer answer is a decimal if the statement contains a decimal number, and a fraction otherwise (for example `207 : 10` gives `207/10`). This rule matches all 160 non-integer answers in `train.csv`. It changes only the notation, never the value.

## Prompting

Table A1 has all results. **Zero-shot** (answer only) gives 0.560 for Gemma and 0.337 for MamayLM, **chain-of-thought** gives 0.850 and 0.757. **Few-shot** with three same-skill examples from the train split gives 0.733 for both. It is worse than CoT because the examples have only intermediate values from `steps`, so the models stop reasoning. With **program-of-thought (PoT)** [1] the model writes Python code and I execute it with a timeout. The first version gave 0.827 and 0.823, but 17 to 20 problems had no answer because the code crashed, mostly from library misuse like `Fraction(604.7, 10)` or `fractions.gcd`.

I improved PoT step by step, looking at the errors on validation:

- **v2**: the code runs after a short prelude with imports and a school rounding helper (Python `round` uses banker's rounding). I added explicit rules, one hand-written example, and one repair round where the error is sent back to the model. Result: 0.880 and 0.897.
- **v3**: the model always passed the wrong digits argument for hundreds, so the helper became `round_to(x, unit)` with unit 10, 100 or 1000. I also removed `Decimal` and added a short table of units. N-ROUND went from 0.25 to 0.92 for Gemma, but F-REDUCE broke: the model wrapped integers in `Fraction`, and `math.gcd` does not accept them.
- **v4**: plain `int` for whole numbers, and `gcd`/`lcm` accept whole-valued fractions. F-REDUCE recovered, but the total did not beat v3.

Two simple additions helped more. **CoT fallback** (CoT only when the code gives no answer) adds 1 to 3 points: Gemma PoT v3 + CoT reaches 0.943. **Self-consistency** [2], a majority vote over PoT v2, v3, v4 and CoT of the same model, gives **0.953** for Gemma, my best prompting result. The repair round fixed only 1 of 18 crashes. v3 and v4 differ by a few problems out of 300, so I stopped tuning prompts to avoid overfitting the validation split.

In the reference results MamayLM beats Gemma with CoT, but in my setup it was worse (0.757). Maybe 4-bit quantization hurts it more, or it follows the answer format less reliably. With PoT the two models are close.

## Error analysis

Table A2 shows accuracy per skill. PoT removes arithmetic mistakes: D-SUB goes from 0.42 (Gemma CoT) to 1.00, and D-ADD, N-ADD-MULTI, N-SUB-MULTI and D-MUL10 also reach 1.00. I matched wrong answers with `typical_errors` from the dataset: 18% (Gemma CoT) and 14% (MamayLM CoT) of wrong answers are exactly a typical student mistake, but only 4% for MamayLM PoT v2 + CoT. So the remaining errors are not calculation slips but misunderstanding of what to compute: quotient vs remainder (N-DIVREM), mass units (U-MASS), which part of a fraction is asked (F-REDUCE).

## Fine-tuning

I used **self-distillation with rejection sampling**, similar to STaR [3], without a teacher model. Gemma with the PoT v4 prompt sampled 4 programs per problem (temperature 0.7) for the 1,226 train-split problems. I ran every program and kept only correct ones, at most 2 different per problem. This gave 2,206 examples for 1,177 problems (96% coverage). The lowest coverage was N-DIVREM (49%) and F-REDUCE (71%).

Training is QLoRA [4]: 4-bit base model, LoRA with r=16 and alpha=32 on the attention and MLP layers of the language model (29.8M trainable parameters), loss only on the program, 2 epochs, effective batch 16, lr 1e-4 with a cosine schedule. I removed the one-shot example from the prompt for training and inference (short prompt v5): with it the rules appear twice and the sequences get too long for 8 GB, and the model learns the format from the data anyway. Training loss went from 0.49 to about 0.07 (Figure A1). The first try ran out of memory because `prepare_model_for_kbit_training` casts the embeddings to float32, so I enabled gradient checkpointing manually instead.

With the same short prompt, the base model gets 0.800 and the fine-tuned model **0.963**, and crashed programs drop from 19 to 2. With CoT fallback the fine-tuned model reaches **0.970**, above my best prompting result (0.953) and close to the Qwen3-4B reference (0.975). The public leaderboard score is 0.964. The only clearly worse skill is N-DIVREM (0.82 to 0.64), which also had the least training data.

## Final model and how to run

Pipeline: short PoT prompt v5, greedy generation with the fine-tuned Gemma, execution with the prelude from `src/utils.py`, CoT of the same model if the code gives no answer, answer normalization.

```bash
python3 -m venv ~/venvs/hw4 && source ~/venvs/hw4/bin/activate
pip install torch transformers accelerate bitsandbytes peft huggingface_hub pandas scikit-learn matplotlib tabulate ipykernel
hf auth login
```

Put the competition CSV files into `data/` and run the notebooks in order: `01_data` (analysis, validation split), `02_prompting` (prompting experiments), `03_sft_data` (fine-tuning data), `04_finetune` (training, evaluation, upload), `05_submission` (test predictions). Raw generations (`outputs/*.jsonl`) are not in the repository, so the notebooks generate them again. For the final submission only, download the adapter with `hf download yuljanvg/gemma-3-4b-it-ukr-math-pot-lora --local-dir models/gemma-pot4-sft` and run `05_submission`.

## References

[1] Chen et al., Program of Thoughts Prompting, 2022. [2] Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models, 2022. [3] Zelikman et al., STaR: Bootstrapping Reasoning With Reasoning, 2022. [4] Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs, 2023. Libraries: `transformers`, `peft`, `bitsandbytes`.

## Appendix

**Table A1.** Validation accuracy (300 problems) for all strategies.

| Strategy | Gemma | MamayLM |
|:--|--:|--:|
| Zero-shot | 0.560 | 0.337 |
| Few-shot (3 examples) | 0.733 | 0.733 |
| CoT | 0.850 | 0.757 |
| PoT v1 | 0.827 | 0.823 |
| PoT v1 + CoT fallback | 0.873 | 0.860 |
| PoT v2 | 0.880 | 0.897 |
| PoT v2 + CoT fallback | 0.910 | 0.920 |
| PoT v3 | 0.910 | 0.883 |
| PoT v3 + CoT fallback | 0.943 | 0.897 |
| PoT v4 | 0.920 | 0.893 |
| PoT v4 + CoT fallback | 0.930 | 0.893 |
| Majority vote (PoT v2-v4, CoT) | 0.953 | 0.910 |
| Short PoT v5, base | 0.800 | - |
| Short PoT v5, fine-tuned | 0.963 | - |
| Short PoT v5 + CoT fallback, fine-tuned | **0.970** | - |

**Table A2.** Validation accuracy per skill, sorted by the final model.

| Skill | Gemma CoT | MamayLM CoT | Gemma PoT v3 + CoT | Gemma short PoT, base | Fine-tuned PoT + CoT | n |
|:--|--:|--:|--:|--:|--:|--:|
| N-DIVREM | 0.73 | 0.91 | 0.55 | 0.82 | 0.64 | 11 |
| F-REDUCE | 0.82 | 0.64 | 0.73 | 0.64 | 0.82 | 11 |
| EQ-MUL | 1.00 | 1.00 | 1.00 | 0.91 | 0.91 | 11 |
| U-MASS | 0.64 | 0.73 | 0.73 | 0.73 | 0.91 | 11 |
| U-LEN | 1.00 | 1.00 | 0.91 | 0.82 | 0.91 | 11 |
| D-MUL10 | 0.75 | 0.75 | 1.00 | 0.50 | 1.00 | 12 |
| D-SUB | 0.42 | 0.25 | 1.00 | 0.08 | 1.00 | 12 |
| AVG | 0.92 | 0.75 | 1.00 | 0.75 | 1.00 | 12 |
| F-MIXED | 0.86 | 0.57 | 0.86 | 0.71 | 1.00 | 7 |
| G-AREA | 1.00 | 1.00 | 1.00 | 0.33 | 1.00 | 3 |
| G-VOL | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 8 |
| G-PERIM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 3 |
| MOTION | 1.00 | 1.00 | 1.00 | 0.83 | 1.00 | 12 |
| N-ADD-MULTI | 0.75 | 0.67 | 1.00 | 1.00 | 1.00 | 12 |
| EQ-ADD-SUB | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 12 |
| D-ADD | 0.73 | 0.36 | 1.00 | 0.55 | 1.00 | 11 |
| N-DIVTEST | 0.92 | 0.83 | 0.92 | 1.00 | 1.00 | 12 |
| N-DIV-MULTI | 0.64 | 0.55 | 1.00 | 1.00 | 1.00 | 11 |
| N-GCD | 0.80 | 0.60 | 1.00 | 0.50 | 1.00 | 10 |
| N-LCM | 0.75 | 0.75 | 1.00 | 1.00 | 1.00 | 8 |
| N-POWER | 1.00 | 1.00 | 1.00 | 0.88 | 1.00 | 8 |
| N-ROUND | 0.50 | 0.17 | 0.92 | 1.00 | 1.00 | 12 |
| N-MUL-MULTI | 1.00 | 0.67 | 1.00 | 1.00 | 1.00 | 12 |
| N-ORDER | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | 12 |
| P-PCT | 1.00 | 0.73 | 0.91 | 0.64 | 1.00 | 11 |
| N-SUB-MULTI | 0.92 | 0.50 | 1.00 | 1.00 | 1.00 | 12 |
| U-TIME | 0.90 | 1.00 | 1.00 | 0.90 | 1.00 | 10 |
| WORD-1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 11 |
| WORD-2 | 0.92 | 1.00 | 1.00 | 0.50 | 1.00 | 12 |

**Figure A1.** Training loss of QLoRA SFT.

![Training loss](images/sft_loss.png)