import json, os, re, subprocess, sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
OUTPUTS = ROOT / "outputs"
IMAGES = ROOT / "images"

PRELUDE = '''
import math
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP

def round_half_up(x, ndigits=0):
    """School rounding: ndigits=-1 tens, -2 hundreds, 1 tenths."""
    if isinstance(x, Fraction):
        x = Decimal(x.numerator) / Decimal(x.denominator)
    r = Decimal(str(x)).quantize(Decimal(1).scaleb(-ndigits), rounding=ROUND_HALF_UP)
    return int(r) if ndigits <= 0 else r
'''
PRELUDE_V3 = '''
import math
from fractions import Fraction

def round_to(x, unit):
    """School rounding (half up) to a place value: unit=10, 100, 1000 or Fraction("0.1")."""
    q = Fraction(x) / Fraction(unit)
    return math.floor(q + Fraction(1, 2)) * Fraction(unit)
'''
PRELUDE_V4 = PRELUDE_V3 + '''
_gcd, _lcm = math.gcd, math.lcm
math.gcd = lambda *a: _gcd(*(int(x) for x in a))   # accept whole-valued Fractions
math.lcm = lambda *a: _lcm(*(int(x) for x in a))
'''

def canon(x):
    """Convert an answer to the canonical competition format; None if not a number."""
    if x is None:
        return None
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    s = str(x).strip().replace("\u2212", "-").replace(",", ".").rstrip(" .;")
    # mixed number: "2 1/3" -> 7/3
    m = re.fullmatch(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m and int(m[4]) != 0:
        f = int(m[2]) + Fraction(int(m[3]), int(m[4]))
        return canon(-f if m[1] else f)
    s = re.sub(r"[\s\u00a0\u202f\u2009]", "", s)  # thousands separators
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        return None if int(m[2]) == 0 else canon(Fraction(int(m[1]), int(m[2])))
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        out = format(Decimal(s).normalize(), "f")
        return "0" if out == "-0" else out
    return None


_NUM = r"-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?:\s*/\s*\d+)?"


def _clean(text):
    text = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", text)  # LaTeX fractions
    return text.replace("$", "").replace("*", "").replace("\\,", "")


def extract_answer(text):
    """Number after the last 'Відповідь'; fallback: last number in the text."""
    if not text:
        return None
    t = _clean(text)
    idx = t.lower().rfind("відповідь")
    if idx != -1:
        m = re.search(_NUM, t[idx:])
        if m:
            return canon(m.group())
    nums = re.findall(_NUM, t)
    return canon(nums[-1]) if nums else None

def _is_finite_decimal(f):
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def to_target_format(ans, statement):
    """Same value, dataset format: decimal if the statement has decimals, else fraction a/b."""
    a = canon(ans)
    if a is None:
        return None
    f = Fraction(a)
    if f.denominator == 1:
        return str(f.numerator)
    has_decimal = re.search(r"\d[.,]\d", statement) is not None
    if has_decimal and _is_finite_decimal(f):
        return format((Decimal(f.numerator) / Decimal(f.denominator)).normalize(), "f")
    return canon(f)


def write_prompts(df, build, path):
    """build(row) -> str or list of chat messages."""
    with open(path, "w", encoding="utf-8") as fh:
        for r in df.itertuples():
            fh.write(json.dumps({"id": r.id, "prompt": build(r)}, ensure_ascii=False) + "\n")


def load_outputs(path):
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r["outputs"] for r in map(json.loads, fh)}


def run_generation(model, inp, out, overwrite=False, **kw):
    """Run src/generate.py in a separate process (frees GPU after each model, hides vLLM logs)."""
    if Path(out).exists() and not overwrite:
        print(f"cached: {Path(out).name}")
        return
    cmd = [sys.executable, str(ROOT / "src" / "generate.py"),
           "--model", model, "--inp", str(inp), "--out", str(out)]
    for k, v in kw.items():
        cmd += [f"--{k}", str(v)]
    env = {**os.environ,
        "VLLM_LOGGING_LEVEL": "WARNING",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",   # avoid FlashInfer JIT on this GPU
        "FLASHINFER_CUDA_ARCH_LIST": "12.0",     # fallback if FlashInfer is still used
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        print("return code:", res.returncode)
        print(res.stderr[-1500:])
        raise RuntimeError("generation failed")
    print(res.stdout.strip().splitlines()[-1])

def run_code(text, timeout=5):
    """Execute the last ```python block from model output; return the last printed line."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return None
    try:
        r = subprocess.run([sys.executable, "-c", blocks[-1]],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    lines = r.stdout.strip().splitlines()
    return lines[-1] if lines else None


def code_answer(out, statement):
    """Printed value -> canonical answer; float noise like 0.30000000000000004 is cleaned."""
    if out is None:
        return None
    s = out.strip().replace(",", ".")
    try:
        f = Fraction(s).limit_denominator(10**7)
    except (ValueError, ZeroDivisionError):
        return to_target_format(extract_answer(s), statement)
    return to_target_format(canon(f), statement)

def exec_code(text, timeout=5, prelude=PRELUDE):
    """Run the last ```python block after PRELUDE; return (last printed line, error or None)."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return None, "no python code block found"
    try:
        r = subprocess.run([sys.executable, "-c", prelude + "\n" + blocks[-1]],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if r.returncode != 0:
        return None, (r.stderr.strip().splitlines() or ["error"])[-1]
    lines = r.stdout.strip().splitlines()
    return (lines[-1], None) if lines else (None, "nothing was printed")
