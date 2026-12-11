"""Prompts and solving pipelines shared by validation and test notebooks."""
from pathlib import Path

from utils import (OUTPUTS, write_prompts, load_outputs, run_generation,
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


def build_pot(statement):
    return [{"role": "user", "content": POT_RULES.format(q=EX_Q)},
            {"role": "assistant", "content": EX_A},
            {"role": "user", "content": POT_RULES.format(q=statement)}]


def solve_cot(model, df, tag, max_tokens=768):
    inp, out = OUTPUTS / f"{tag}_cot_prompts.jsonl", OUTPUTS / f"{tag}_{_key(model)}_cot.jsonl"
    write_prompts(df, lambda r: COT.format(q=r.statement), inp)
    run_generation(model, inp, out, max_tokens=max_tokens)
    outs = load_outputs(out)
    return {i: to_target_format(extract_answer(outs[i][0]), s) for i, s in zip(df.id, df.statement)}


def solve_pot(model, df, tag, max_tokens=768):
    """PoT with one repair round: failed code is sent back to the model with the error."""
    k = _key(model)
    inp, out = OUTPUTS / f"{tag}_pot2_prompts.jsonl", OUTPUTS / f"{tag}_{k}_pot2.jsonl"
    write_prompts(df, lambda r: build_pot(r.statement), inp)
    run_generation(model, inp, out, max_tokens=max_tokens)
    outs = load_outputs(out)
    res = {i: exec_code(outs[i][0]) for i in df.id}

    bad = df[[res[i][1] is not None for i in df.id]]
    if len(bad):
        fix_inp = OUTPUTS / f"{tag}_{k}_pot2_fix_prompts.jsonl"
        fix_out = OUTPUTS / f"{tag}_{k}_pot2_fix.jsonl"
        write_prompts(bad, lambda r: build_pot(r.statement) + [
            {"role": "assistant", "content": outs[r.id][0]},
            {"role": "user", "content": FIX.format(err=res[r.id][1])}], fix_inp)
        run_generation(model, fix_inp, fix_out, max_tokens=max_tokens)
        fixed = load_outputs(fix_out)
        for i in bad.id:
            res[i] = exec_code(fixed[i][0])

    ans = {i: code_answer(res[i][0], s) for i, s in zip(df.id, df.statement)}
    stats = {"failed_first": len(bad), "still_failed": sum(v is None for v in ans.values())}
    return ans, stats