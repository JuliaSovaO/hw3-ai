"""Prompts and solving pipelines shared by validation and test notebooks."""
from pathlib import Path

from utils import (OUTPUTS, PRELUDE, PRELUDE_V3, PRELUDE_V4, write_prompts, load_outputs, run_generation,
                   extract_answer, to_target_format, exec_code, code_answer)

COT = ("Розв'яжи задачу з математики для 5 класу. Міркуй коротко крок за кроком, "
       "усі обчислення записуй явно. В останньому рядку напиши: Відповідь: <число> "
       "(тільки число, без одиниць виміру).\n\nЗадача: {q}")

POT_RULES = (
    "Розв'яжи задачу з математики для 5 класу: напиши код Python в одному блоці ```python```.\n"
    "Правила:\n"
    "- Fraction, Decimal, math і функція round_half_up(x, ndigits) вже імпортовані.\n"
    "- Десяткові числа з умови записуй рядком з крапкою: Fraction(\"2.5\").\n"
    "- Степінь пиши через **, НСД і НСК рахуй через math.gcd і math.lcm.\n"
    "- Округлення: round_half_up(x, -1) до десятків, -2 до сотень, -3 до тисяч, 1 до десятих.\n"
    "- Наприкінці надрукуй одне число: print(answer). Якщо питають частину результату "
    "(чисельник, знаменник, цілу частину, остачу), друкуй саме її.\n"
    "- Кожен крок підпиши коротким коментарем.\n\n"
    "Задача: {q}"
)
POT_RULES_V3 = (
    "Розв'яжи задачу з математики для 5 класу: напиши код Python в одному блоці ```python```.\n"
    "Правила:\n"
    "- Fraction, math і функція round_to(x, unit) вже імпортовані. Decimal і float не використовуй.\n"
    "- Десяткові числа з умови записуй рядком з крапкою: Fraction(\"2.5\").\n"
    "- Степінь пиши через **, НСД і НСК рахуй через math.gcd і math.lcm.\n"
    "- Округлення: round_to(x, 10) до десятків, round_to(x, 100) до сотень, "
    "round_to(x, 1000) до тисяч, round_to(x, Fraction(\"0.1\")) до десятих.\n"
    "- Одиниці: 1 т = 10 ц = 1000 кг, 1 ц = 100 кг, 1 кг = 1000 г; 1 км = 1000 м, "
    "1 м = 10 дм = 100 см = 1000 мм; 1 доба = 24 год, 1 год = 60 хв, 1 хв = 60 с.\n"
    "- Наприкінці надрукуй одне число: print(answer). Якщо питають частину результату "
    "(чисельник, знаменник, цілу частину, частку, остачу), друкуй саме її.\n"
    "- Кожен крок підпиши коротким коментарем.\n\n"
    "Задача: {q}"
)

POT_RULES_V4 = POT_RULES_V3.replace(
    "- Десяткові числа з умови записуй рядком з крапкою: Fraction(\"2.5\").\n",
    "- Цілі числа пиши як звичайні int. Десяткові числа з умови записуй рядком з крапкою: Fraction(\"2.5\").\n")
assert POT_RULES_V4 != POT_RULES_V3

VERSIONS = {2: (POT_RULES, PRELUDE), 3: (POT_RULES_V3, PRELUDE_V3), 4: (POT_RULES_V4, PRELUDE_V4)}
VERSIONS[5] = (POT_RULES_V4, PRELUDE_V4)  # v4 rules without the one-shot example (fine-tuned model)
# hand-written format example (not from the dataset)
EX_Q = ("У магазині було 12,5 кг цукру. Продали 3,75 кг, а решту розклали порівну "
        "в 5 пакетів. Скільки кілограмів цукру в одному пакеті?")
EX_A = ("```python\n"
        "# було цукру, кг\n"
        "total = Fraction(\"12.5\")\n"
        "# продали, кг\n"
        "sold = Fraction(\"3.75\")\n"
        "# решту ділимо на 5 пакетів\n"
        "answer = (total - sold) / 5\n"
        "print(answer)\n"
        "```")

FIX = "Код завершився з помилкою: {err}\nВиправ код і надішли його повністю в одному блоці ```python```."


def _key(model):
    return Path(model).name if "/" in model else model


def build_pot(statement, version=2):
    rules = VERSIONS[version][0]
    task = [{"role": "user", "content": rules.format(q=statement)}]
    if version == 5:
        return task
    return [{"role": "user", "content": rules.format(q=EX_Q)},
            {"role": "assistant", "content": EX_A}] + task

def solve_cot(model, df, tag, max_tokens=768):
    inp, out = OUTPUTS / f"{tag}_cot_prompts.jsonl", OUTPUTS / f"{tag}_{_key(model)}_cot.jsonl"
    write_prompts(df, lambda r: COT.format(q=r.statement), inp)
    run_generation(model, inp, out, max_tokens=max_tokens)
    outs = load_outputs(out)
    return {i: to_target_format(extract_answer(outs[i][0]), s) for i, s in zip(df.id, df.statement)}

def solve_pot(model, df, tag, version=2, max_tokens=768):
    """PoT with one repair round: failed code is sent back to the model with the error."""
    k, prelude, v = _key(model), VERSIONS[version][1], f"pot{version}"
    inp, out = OUTPUTS / f"{tag}_{v}_prompts.jsonl", OUTPUTS / f"{tag}_{k}_{v}.jsonl"
    write_prompts(df, lambda r: build_pot(r.statement, version), inp)
    run_generation(model, inp, out, max_tokens=max_tokens)
    outs = load_outputs(out)
    res = {i: exec_code(outs[i][0], prelude=prelude) for i in df.id}
    bad = df[[res[i][1] is not None for i in df.id]]
    if len(bad):
        fix_inp = OUTPUTS / f"{tag}_{k}_{v}_fix_prompts.jsonl"
        fix_out = OUTPUTS / f"{tag}_{k}_{v}_fix.jsonl"
        write_prompts(bad, lambda r: build_pot(r.statement, version) + [
            {"role": "assistant", "content": outs[r.id][0]},
            {"role": "user", "content": FIX.format(err=res[r.id][1])}], fix_inp)
        run_generation(model, fix_inp, fix_out, max_tokens=max_tokens, batch_size=4)
        fixed = load_outputs(fix_out)
        for i in bad.id:
            res[i] = exec_code(fixed[i][0], prelude=prelude)

    ans = {i: code_answer(res[i][0], s) for i, s in zip(df.id, df.statement)}
    stats = {"failed_first": len(bad), "still_failed": sum(v is None for v in ans.values())}
    return ans, stats