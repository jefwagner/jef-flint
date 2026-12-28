"""Check the results of the elementary functions against mpmath.

Reads the files that `cargo test full_dump` writes, computes the exact range of
each function at 200 bits, and reports the results that miss a part of it or
are more than 2 ULP too wide. How to run it: notes/elementary-functions.md.

This shares no code with the functions it checks, or with CORE-MATH.
"""

import math
import multiprocessing
import struct
import sys
from collections import defaultdict

import mpmath as mp
import numpy as np

mp.mp.prec = 200
INF = mp.inf
EVERYTHING = (-INF, INF)


def number(text):
    return struct.unpack(">d", bytes.fromhex(text.zfill(16)))[0]


def monotone(f, a, b, low=-INF, high=INF):
    """Range of an increasing function whose domain is [low, high]."""
    if b < low or a > high:
        return None
    return f(max(a, low)), f(min(b, high))


def limits(f, at_minus=-INF, at_plus=INF):
    """`f`, with its limits at infinity."""

    def g(x):
        return at_plus if x == INF else at_minus if x == -INF else f(x)

    return g


def log(x):
    return -INF if x == 0 else INF if x == INF else mp.log(x)


def turns(a, b, offset):
    """The k for which offset + k*pi lies in [a, b], first and last."""
    with mp.workprec(1400):
        first = mp.ceil((a - offset()) / mp.pi)
        last = mp.floor((b - offset()) / mp.pi)
        return int(first), int(last)


def wave(f, offset):
    """Range of sin or cos, which is 1 at offset + 2*k*pi."""

    def g(a, b):
        if a == -INF or b == INF:
            return mp.mpf(-1), mp.mpf(1)
        first, last = turns(a, b, offset)
        values = [f(a), f(b)]
        values += [mp.mpf(1 if k % 2 == 0 else -1) for k in range(first, min(last, first + 1) + 1)]
        return min(values), max(values)

    return g


def half_pi():
    return mp.pi / 2


def tan(a, b):
    if a == -INF or b == INF:
        return EVERYTHING
    first, last = turns(a, b, half_pi)
    return EVERYTHING if first <= last else (mp.tan(a), mp.tan(b))


def cosh(a, b):
    values = [limits(mp.cosh, INF)(a), limits(mp.cosh, INF)(b)]
    return mp.mpf(1) if a <= 0 <= b else min(values), max(values)


def magnitude(a, b):
    return mp.mpf(0) if a <= 0 <= b else min(abs(a), abs(b)), max(abs(a), abs(b))


def acos(a, b):
    if b < -1 or a > 1:
        return None
    return mp.acos(min(b, mp.mpf(1))), mp.acos(max(a, mp.mpf(-1)))


def power(x, y):
    """x**y for x >= 0, with limits."""
    if y == 0 or x == 1:
        return mp.mpf(1)
    if x == 0:
        return mp.mpf(0) if y > 0 else INF
    if x == INF:
        return INF if y > 0 else mp.mpf(0)
    if abs(y) == INF:
        return INF if (x > 1) == (y > 0) else mp.mpf(0)
    return mp.exp(y * mp.log(x))


def integers(c, d):
    """The integers in [c, d] that matter: the two at each end.

    Each is a pair of the number and its parity. Infinity stands for large integers of
    both kinds.
    """
    found = []
    if c > -INF and d < INF:
        first, last = int(mp.ceil(c)), int(mp.floor(d))
        found = [n for n in (first, first + 1, last - 1, last) if first <= n <= last]
    elif d == INF and c > -INF:
        first = int(mp.ceil(c))
        found = [first, first + 1]
    elif d < INF:
        last = int(mp.floor(d))
        found = [last - 1, last]
    pairs = [(mp.mpf(n), n % 2) for n in found]
    for end in (c, d):
        if abs(end) == INF:
            pairs += [(end, 0), (end, 1)]
    return pairs


def powf(a, b, c, d):
    """The range of x**y over all the pairs for which it exists."""
    values = []
    if b > 0:
        values += [power(x, y) for x in (max(a, mp.mpf(0)), b) for y in (c, d)]
    elif b == 0:
        # 0 itself, with the exponents from 0 up
        values += [power(b, y) for y in (max(c, mp.mpf(0)), d) if d >= 0]
    if a < 0:
        # the negative numbers, those next to 0 included
        for size in (-a, max(-b, mp.mpf(0))):
            values += [(-1) ** parity * power(size, n) for n, parity in integers(c, d)]
    if not values and b == 0:
        return EVERYTHING
    return (min(values), max(values)) if values else None


def hypot(a, b, c, d):
    (a, b), (c, d) = magnitude(a, b), magnitude(c, d)
    return tuple(INF if INF in (x, y) else mp.sqrt(x * x + y * y) for x, y in ((a, c), (b, d)))


def angle(y, x):
    if y == INF:
        return mp.pi / 2
    if abs(x) == INF:
        return mp.mpf(0) if x > 0 else +mp.pi
    return mp.atan2(y, x)


def atan2(a, b, c, d):
    def upper(a, b):
        """Angles of the box with y in [a, b], where a >= 0."""
        corners = [(y, x) for y in (a, b) for x in (c, d)]
        corners = [(y, x) for y, x in corners if (y, x) != (0, 0) and not y == abs(x) == INF]
        values = [angle(y, x) for y, x in corners]
        return (min(values), max(values)) if values else (mp.mpf(0), mp.mpf(0))

    if a >= 0:
        return upper(a, b)
    if b < 0 or (b == 0 and c >= 0):
        low, high = upper(-b, -a)
        return -high, -low
    (above, _), (below, top) = upper(mp.mpf(0), b), upper(mp.mpf(0), -a)
    if c >= 0:
        return -top, upper(mp.mpf(0), b)[1]
    if d > 0:
        return -mp.pi, +mp.pi
    return above, 2 * mp.pi - below


def log_base(a, b, c, d):
    """The range over all bases above 0 except 1, each side of 1 on its own."""
    if b < 0 or d < 0:
        return None
    a = max(a, mp.mpf(0))
    values = []
    for sign, first, last in ((-1, max(c, mp.mpf(0)), min(d, mp.mpf(1))), (1, max(c, mp.mpf(1)), d)):
        if first > last or (first == last and first in (0, 1)):
            continue
        # the size of the base's logarithm, where 0 and INF are only approached
        sizes = (abs(log(first)), abs(log(last)))
        for x in (log(a), log(b)):
            for size in sizes:
                if x == 0:
                    values.append(mp.mpf(0))
                elif abs(x) == size == INF:
                    # anything up to the limit, but only the limit for a single number
                    values += [sign * mp.sign(x) * INF] + [mp.mpf(0)] * (a < b)
                elif abs(x) == INF or size == 0:
                    values.append(sign * mp.sign(x) * INF)
                else:
                    values.append(sign * x / size)
    return (min(values), max(values)) if values else EVERYTHING


def increasing(f, low=-INF, high=INF):
    return lambda a, b: monotone(f, a, b, low, high)


ZERO, ONE = mp.mpf(0), mp.mpf(1)
RANGES = {
    "abs": magnitude,
    "sqrt": increasing(limits(mp.sqrt), ZERO),
    "cbrt": increasing(limits(lambda x: mp.sign(x) * mp.cbrt(abs(x)))),
    "exp": increasing(limits(mp.exp, ZERO)),
    "exp2": increasing(limits(lambda x: mp.power(2, x), ZERO)),
    "exp_m1": increasing(limits(mp.expm1, -ONE)),
    "ln": increasing(log, ZERO),
    "log2": increasing(lambda x: log(x) / mp.log(2), ZERO),
    "log10": increasing(lambda x: log(x) / mp.log(10), ZERO),
    "ln_1p": increasing(lambda x: -INF if x == -1 else limits(mp.log1p)(x), -ONE),
    "sinh": increasing(limits(mp.sinh)),
    "cosh": cosh,
    "tanh": increasing(limits(mp.tanh, -ONE, ONE)),
    "asinh": increasing(limits(mp.asinh)),
    "acosh": increasing(limits(mp.acosh), ONE),
    "atanh": increasing(lambda x: x * INF if abs(x) == 1 else mp.atanh(x), -ONE, ONE),
    "sin": wave(mp.sin, half_pi),
    "cos": wave(mp.cos, lambda: mp.mpf(0)),
    "tan": tan,
    "asin": increasing(mp.asin, -ONE, ONE),
    "acos": acos,
    "atan": increasing(lambda x: mp.atan(x)),
    "powf": powf,
    "hypot": hypot,
    "atan2": atan2,
    "log": log_base,
}


def steps(x, y, kind):
    """How many floats lie between the exact number x and the float y."""
    with np.errstate(over="ignore"):
        x = float(x) if abs(x) <= sys.float_info.max else math.copysign(math.inf, x)
        x, y = kind(x), kind(y)
    size = {np.float64: np.int64, np.float32: np.int32}[kind]

    def position(v):
        bits = int(v.view(size))
        return bits if bits >= 0 else int(np.iinfo(size).min) - bits

    return abs(position(x) - position(y))


def check(line, kind):
    """The function, kind of line, verdict, size of the error, and the line."""
    name, form, *values = line.split()
    values = [number(v) for v in values]
    lb, ub = values[-2:]
    largest = float(np.finfo(kind).max)
    inputs = []
    for a, b in zip(values[:-2:2], values[1:-2:2]):
        # an infinite bound stands for numbers that are too large
        if name != "abs":
            a, b = min(a, largest), max(b, -largest)
        inputs += [mp.mpf(a), mp.mpf(b)]
    has_nan = any(math.isnan(v) for v in values[:-2])
    exact = None if has_nan else RANGES[name](*inputs)
    shown = f"{name}{[v for v in values[:-2]]} gave [{lb!r}, {ub!r}]"
    if exact is None:
        good = math.isnan(lb) or math.isnan(ub)
        return name, form, "good" if good else "miss", None, shown + ", should be NaN"
    lo, hi = exact
    shown += f", exact [{mp.nstr(lo, 17)}, {mp.nstr(hi, 17)}]"
    if math.isnan(lb) or math.isnan(ub) or not (lb <= lo and hi <= ub):
        verdict = "miss"
    else:
        width = max(steps(lo, lb, kind), steps(hi, ub, kind))
        # close to a width of pi, tan may take the wider answer
        doubtful = name == "tan" and inputs[1] - inputs[0] >= mp.pi * (1 - 4 * mp.mpf(float(np.finfo(kind).eps)))
        verdict = "wide" if width > 2 and not (doubtful and (lb, ub) == (-math.inf, math.inf)) else "good"
        if name == "log":
            # its width is only bounded in the tests, but it has to be a range
            is_wide = (lb == -math.inf and lo != -INF) or (ub == math.inf and hi != INF)
            return name, form, "wide" if is_wide else "good", width, shown
        # an odd exponent that is no float can be off by 1, which makes it wider
        a, _, c, d = inputs if name == "powf" else (0, 0, 0, 0)
        if a < 0 and c < d and max(abs(c), abs(d)) >= 2 / float(np.finfo(kind).eps):
            verdict = "good"
    error = None
    if form == "point" and np.isfinite(lb) and np.isfinite(ub) and float(np.finfo(kind).tiny) < abs(lo) < largest:
        # what the library returned lies one step inside the bounds
        with np.errstate(all="ignore"):
            middle = np.nextafter(kind(lb), kind(math.inf))
        ulp = mp.mpf(2) ** (mp.floor(mp.log(abs(lo), 2)) - np.finfo(kind).nmant)
        error = float(abs(mp.mpf(float(middle)) - lo) / ulp)
    return name, form, verdict, error, shown


def check_part(job):
    path, part, parts = job
    kind = np.float32 if path.endswith("f32.txt") else np.float64
    with open(path) as file:
        return [check(line, kind) for i, line in enumerate(file) if i % parts == part]


def main():
    total = 0
    for path in sys.argv[1:]:
        parts = multiprocessing.cpu_count()
        with multiprocessing.Pool(parts) as pool:
            results = pool.map(check_part, [(path, i, parts) for i in range(parts)])
        table = defaultdict(lambda: {"checked": 0, "good": 0, "miss": 0, "wide": 0, "error": 0.0, "shown": []})
        for name, form, verdict, error, shown in (r for part in results for r in part):
            row = table[name, form]
            row["checked"] += 1
            row[verdict] += 1
            # the middle of an exact result, or of [-1, 1], is not from the library
            if name != "abs" and verdict != "wide":
                row["error"] = max(row["error"], error or 0.0)
            if verdict != "good" and len(row["shown"]) < 3:
                row["shown"].append(f"{verdict} {shown}")
        print(path)
        for name in RANGES:
            for form in ("point", "range"):
                row = table[name, form]
                if not row["checked"]:
                    continue
                bad = row["miss"] + row["wide"]
                total += bad
                print(
                    f"  {name:7} {form}  checked {row['checked']:6}  misses {row['miss']:5}  "
                    f"wide {row['wide']:5}  worst {row['error']:.3g}"
                )
                for shown in row["shown"]:
                    print("     ", shown)
    print("failures:", total)
    return total > 0


if __name__ == "__main__":
    sys.exit(main())
