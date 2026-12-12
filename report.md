---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Yuliia Sova
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Overview

I made Gemma-3-4B-it solve grade-5 Ukrainian math problems by writing Python code that I execute. The final model is Gemma with a LoRA adapter trained on its own verified solutions: **0.970** on my validation split and **0.964** on the public leaderboard (prompting only: 0.953 and 0.927). \
[Code](https://github.com/JuliaSovaO/hw4-ai) | [Model](https://huggingface.co/yuljanvg/gemma-3-4b-it-ukr-math-pot-lora) \
Selected submissions: `submission_v3_gemma_sft_pot5_cot.csv` (fine-tuned) and `submission_v2_gemma_pot3_cot.csv` (prompting only).

## Setup

All comparisons use one stratified validation split of 300 train problems (seed 42). The other 1,226 are used for few-shot examples and fine-tuning. I generate with `transformers` on an 8 GB laptop GPU: 4-bit NF4 weights, bf16, greedy decoding (vLLM did not start on this GPU). A non-integer answer is written as a decimal if the statement has a decimal number and as a fraction otherwise. This matches all 160 such train answers and changes only the notation.

## Prompting

Table A1 compares both models. Zero-shot gives 0.560 (Gemma) and 0.337 (MamayLM), chain-of-thought 0.850 and 0.757. Few-shot with three same-skill examples is worse (0.733), because the examples show only intermediate values and the models stop reasoning. With program-of-thought (PoT) [1] the model writes code that I run: 0.827 and 0.823, with about 20 crashes from library misuse like `Fraction(604.7, 10)`.

I improved PoT from the validation errors. v2 adds a prelude with imports and a school rounding helper, rules, one example and a repair round (0.880 and 0.897). v3 simplifies the helper to `round_to(x, unit)` and adds a unit table (N-ROUND 0.25 to 0.92), but breaks F-REDUCE because `math.gcd` rejects `Fraction`. v4 fixes this without beating v3. CoT as a fallback when the code fails adds 1 to 3 points (Gemma PoT v3: 0.943). A majority vote over PoT v2 to v4 and CoT of the same model (self-consistency [2]) gives **0.953**, my best prompting result. The repair round fixed only 1 of 18 crashes, and after v4 I stopped tuning prompts to avoid overfitting the validation split.

## Error analysis

PoT removes arithmetic mistakes (Table A2): D-SUB goes from 0.42 to 1.00, and D-ADD, N-ADD-MULTI and N-SUB-MULTI also reach 1.00. With CoT, 14 to 18% of wrong answers equal a typical student mistake from `typical_errors`, with PoT only 4%. The remaining errors are about what to compute: quotient or remainder (N-DIVREM), mass units, which part of a fraction is asked.

## Fine-tuning

I used self-distillation with rejection sampling, similar to STaR [3], without a teacher model. Gemma with PoT v4 sampled 4 programs per train problem (temperature 0.7), and I kept only programs with the correct answer, at most 2 per problem: 2,206 examples for 1,177 problems. Training is QLoRA [4]: LoRA r=16 on attention and MLP layers (29.8M parameters), loss only on the program, 2 epochs, lr 1e-4, with a short prompt without the example (v5). The loss falls from 0.49 to 0.07 (Figure A1). The first run ran out of memory because `prepare_model_for_kbit_training` casts embeddings to float32, so I set up gradient checkpointing manually.

With the same short prompt, accuracy rises from 0.800 to **0.963** and crashes drop from 19 to 2. With CoT fallback the model reaches **0.970**, close to the Qwen3-4B reference (0.975). Only N-DIVREM got worse (0.82 to 0.64), the skill with the least training data.

## Final model

Pipeline: short PoT prompt, greedy generation with the fine-tuned Gemma, code execution with the prelude, CoT fallback, answer normalization. Run instructions are in Appendix A3.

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

**A3. How to run.**

```bash
python3 -m venv ~/venvs/hw4 && source ~/venvs/hw4/bin/activate
pip install torch transformers accelerate bitsandbytes peft huggingface_hub pandas scikit-learn matplotlib tabulate ipykernel
hf auth login
```

Put the competition CSV files into `data/` and run the notebooks in order: `01_data` (analysis, validation split), `02_prompting` (prompting experiments), `03_sft_data` (fine-tuning data), `04_finetune` (training, evaluation, upload to Hugging Face), `05_submission` (test predictions). Raw generations (`outputs/*.jsonl`) are not in the repository, so the notebooks generate them again. For the final submission only, run `hf download yuljanvg/gemma-3-4b-it-ukr-math-pot-lora --local-dir models/gemma-pot4-sft` and then `05_submission`.

**References.** [1] Chen et al., Program of Thoughts Prompting, 2022. [2] Wang et al., Self-Consistency Improves Chain of Thought Reasoning, 2022. [3] Zelikman et al., STaR: Bootstrapping Reasoning With Reasoning, 2022. [4] Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs, 2023.