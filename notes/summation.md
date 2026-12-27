# How `sum` stays narrow and still contains the true answer

**In short:** adding with `+` rounds outward at every step, so a long sum gets wide.
`sum` instead keeps track of exactly what each rounding lost, adds that up as well, and
rounds outward only where it hardly shows. A million exact numbers then give an interval
2 ULP wide, and the exact sum is still guaranteed to be in it.

The code is `Tracked` in `crates/jef-flint/src/nd/reduce.rs`.

## The problem

An ULP is the distance from one float to the next. A single addition of floats is off by
at most half an ULP. A flint takes care of that by moving each bound one ULP outward,
which is right for one addition. For a million of them it means a million steps outward,
although the real errors mostly cancel. The interval contains the answer, but says little
about it.

These are the widths of the result in ULP, for exact random numbers:

| | 10 | 1000 | 1 million |
|---|---|---|---|
| **Numbers from 0 to 1** | | | |
| one by one with `+` | 12 | 1306 | 1,300,722 |
| in pairs with `+` | 6 | 29 | 57 |
| `sum` | 2 | 2 | 2 |
| **Numbers from -1 to 1** | | | |
| one by one with `+` | 10 | 2858 | 2,361,000 |
| in pairs with `+` | 8 | 198 | 25,244 |
| `sum` | 2 | 2 | 2 |

Adding in pairs, then pairs of pairs and so on, is what numpy does. Each number then goes
through only about 20 additions instead of a million. That helps as long as the sum is about
as large as its parts. With mixed signs the parts cancel and the sum is small, but the
widening came from the large parts, and it stays.

## The idea

**What a rounding loses is itself a float, and it can be calculated exactly.** For
two floats `s` and `x`, let `t` be `s + x` rounded to the nearest float. Then the error
`e = (s + x) - t` always fits into a float without rounding, unless `t` overflows. Six
ordinary additions and subtractions give both. This is Knuth's `two_sum`:

    t      = s + x
    x_part = t - s                        # how much of x arrived in t
    s_part = t - x_part                   # how much of s did
    e      = (s - s_part) + (x - x_part)  # what is missing

So nothing has to be lost. The sum is kept in two places: `s` holds the large part, and a
second number `E` collects the errors.

## An example to follow by hand

Take a computer that keeps three decimal digits, so that after 123 come 124 and 125, and
after 0.441 comes 0.442. Add 4.56, 7.81, 2.32 and 6.74 to 123. The exact sum is **144.43**.

With `+`, both bounds move out by one step each time:

| add | lower | upper |
|---|---|---|
| | 123 | 123 |
| 4.56 | 127 | 129 |
| 7.81 | 134 | 138 |
| 2.32 | 135 | 141 |
| 6.74 | 141 | 149 |

The result is `[141, 149]`. Now with the errors, for the lower bound:

| add | exact | `s`, to nearest | lost | `E`, one step down |
|---|---|---|---|---|
| | | 123 | | 0 |
| 4.56 | 127.56 | 128 | -0.44 | -0.441 |
| 7.81 | 135.81 | 136 | -0.19 | -0.632 |
| 2.32 | 138.32 | 138 | 0.32 | -0.313 |
| 6.74 | 144.74 | 145 | -0.26 | -0.574 |

`E` moves down one step each time, just as the bounds did above. But its steps are 0.001,
not 1. At the end `s + E` is 144.426. That is rounded to 144, and one step down gives 143. The
upper bound does the same with steps up: `E` ends at -0.566, `s + E` is 144.434, and the bound
is 145. The result is `[143, 145]`.

The errors also corrected the middle: `s` alone had drifted to 145.

## Why the true answer is always inside

Take the lower bounds `x_1 … x_n` of the numbers. The true sum can't be below their exact
sum, so it is enough to end up at or below that.

1. **No step loses anything.** Before each addition the old `s` plus `x` is exactly the new `s`
   plus `e`. Put together: `x_1 + … + x_n = s + e_1 + … + e_n`, exactly.
2. **`E` is never above the sum of the `e`.** Each step rounds `E + e` to the nearest float,
   which can be up to half an ULP too high, and then goes to the next float down. The
   result is below the exact `E + e`. If it was right before the step, it is right after.
3. **So `s + E` is not above the exact sum.** It is rounded to nearest and then stepped
   down, for the same reason as in 2. That is the lower bound.

The upper bound is the same with everything mirrored. In the code it is the lower bound
of the negated numbers, so there is only one version to get right.

Adding in another order changes nothing in this. The code runs eight sums side by side, and
then adds up their `s` and `e` by the same rules.

This depends on three things:

- **Additions round to nearest,** as they do in Rust. Step 1 needs it.
- **Nothing overflows.** Tiny numbers are no problem: adding floats never underflows.
- **The operations are done as written.** In algebra `e` is 0, so a compiler that
  simplifies float formulas would remove it. Rust doesn't do that. C compilers do
  with `-ffast-math`.

## Why it stays narrow

`E` takes as many steps outward as the bounds did before, but they are far smaller. With
`u = 2^-53`, about 1e-16, and `S` the sum of the sizes of all the numbers:

- Each `e` is at most `u * S`, so `E` is at most `n * u * S`.
- Each step moves `E` by at most 1.5 ULP of itself, which is at most `3 * u * (n * u * S)`.
- `n` steps make that `3 * n² * u² * S`.

The last rounding adds at most 1.5 ULP of the result. The tests allow, on each side,

    3 ULP + 4 n² u² S + 2 n * 5e-324

where the last term is for steps away from 0. For a million numbers `4 n² u²` is 5e-20,
some thousand times less than an ULP of `S`. The estimate assumes that all errors are as
large as possible and in the same direction, so in practice the term is much smaller.

## Where it stops working, and what happens then

- **Wide inputs give a wide sum.** That width is real: `sum` adds it up and adds nearly
  nothing of its own. `flint_array.from_numpy(x)` makes every float 2 ULP wide, so
  its sum is wider than in the table above. For a million numbers from -1 to 1, that was
  1304 ULP of the result.
- **Almost complete cancellation.** An ULP of the result can be smaller than the term
  with `n²`. The interval is then many of its own ULP wide, but still tiny compared with
  the numbers. A million numbers from -1 to 1 that cancel, plus 1e-20, gave
  `[0.99e-20, 1.01e-20]`.
- **Overflow and infinity.** The error is then NaN, and so is everything that is added to
  it. The code sees that at the end, and adds that bound up again with plain steps
  outward, which handles infinity as `+` does. The other bound stays narrow. It matters
  that the error is never infinite instead: one step down from infinity is the largest
  float, which would look like a normal number. Trying all 260 million pairs of half
  precision floats with at least one in the top two powers of 2 gave
  only NaN or the exact error.
- **`f32` alone isn't precise enough.** Its `u` is 6e-8, so for a million numbers `n * u` is no
  longer small. In a trial the lower bound was 4 ULP off. So `f32` is added up as
  `f64`, and rounded outward to `f32` once at the end.
- **`prod` doesn't do this.** Every multiplication widens the result by about an ULP on each
  side. The error of a product can be calculated exactly too, but it has to be multiplied by
  all later factors, so it can't simply be added up.

`mean` divides the sum once, so it is about 4 ULP wide.

## What it costs

For a million `f64` elements from Python, on 2026-12-27: `sum` takes 3.1 ms, `a + a` 11.8 ms, and
numpy's `sum` of plain floats 0.4 ms. In a trial in Rust, adding one by one with steps outward
took 4.7 ms, because each addition has to wait for the one before. Pairs took 1.9 ms.

## The same in Python

This is the method without the lanes and without the check for overflow. The upper bound is
`-lower([-x for x in numbers])`.

```python
import math

def lower(numbers):
    s = E = 0.0
    for x in numbers:
        t = s + x
        x_part = t - s
        lost = (s - (t - x_part)) + (x - x_part)
        s, E = t, math.nextafter(E + lost, -math.inf)
    return math.nextafter(s + E, -math.inf)
```

`math.fsum` has the same starting point, but keeps as many parts as it needs to round the
exact sum correctly. The idea goes back to Kahan, Knuth, and Neumaier. What is added here is only
that the errors are rounded in a known direction, which turns a good estimate into a
guarantee.
