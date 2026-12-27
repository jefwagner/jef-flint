# Which laws of arithmetic hold for flints

**In short:** `==` asks whether two flints could be the same number. In that sense the
usual laws hold for `+ - * /`, also around 0 and infinity. Changing a formula can make
its result wider or narrower, but not unequal, as long as a real answer exists.

This was worked out with jef on 2026-12-26, before the rules of division and `log` were
settled. The laws are tests in `crates/jef-flint/src/domain_test.rs` and
`tests/test_functions.py`.

## Why they hold

Every result contains the true answer. If two formulas are equal for real numbers, both
results contain the same true answer, so they overlap, and `==` is true.

These hold for all the inputs tried: exact and float 0, intervals that touch or cross 0,
and numbers too large for a float.

- `(a + b) + c == a + (b + c)` and `(a * b) * c == a * (b * c)`
- `a * (b + c) == a*b + a*c` and `(a + b) / c == a/c + b/c`
- `(a / b) * b == a`, `(a * b) / b == a` and `a / b == a * (1 / b)`
- `(a * c) / (b * c) == a / b` and `a / a == 1`
- `a**-1 == 1 / a`, `a**-2 == 1 / a**2` and `a**-2 * a**2 == 1`
- `log(x, b) * log(b) == log(x)`

## When there is no true answer

Then nothing is guaranteed by itself, so the result has to be chosen. The principle
(decision 16):

1. **Cut to what is valid.** The result is the interval around the answers for all valid
   pairs. So `1 / [0, 4]` is `[1/4, inf]`, and `flint(0) / [-1, 4]` is 0.
2. **No valid pair, but an input reaches the edge of the domain,** as in `1/0`, `0**-2`
   and `log(2, 0)`: `[-inf, inf]`, "no information". It overlaps every number, so it
   can't contradict a law.
3. **Entirely outside the domain,** as in `sqrt(-1)`: NaN.

An answer that looks sharper breaks a law. If `0**-2` were `[1.8e308, inf]`, then
`0**-2 * 0**2` would be 0 and not 1. If `log(2, 0)` were 0, its limit, then
`log(2, 0) * log(0)` would not equal `log(2)`.

Functions of one argument do use their limits, because there it works:
`exp(log(0)) == 0`.

## Where the laws break down

- **`==` is not transitive.** `[0, 2] == [1, 3]` and `[1, 3] == [2.5, 4]`, but
  `[0, 2] != [2.5, 4]`. For the same reason flints have no hash.
- **`<=` is not transitive either.** It means "less, or could be equal". `[2.5, 4]` is
  `<= [1, 3]`, and that is `<= [0, 2]`, but `[2.5, 4]` is greater than `[0, 2]`.
- **`<`, `==` and `>` still divide everything up.** For two flints without NaN exactly one
  of them is true: one interval is below the other, they overlap, or it is above. So
  the masks `a < x`, `a == x` and `a > x` split an array into three parts, and `a <= x` is the
  opposite of `a > x`. NaN is in none of the three.
- **`not a` means "could be 0",** not "is 0", because `bool(a)` is `a != 0`. So both
  `not a` and `a == 1` can be true.
- **Nothing can be cancelled.** `a + c == b + c` doesn't give `a == b`: the width of `c`
  can hide the difference.
- **`a - a` is not exactly 0,** and `a / a` not exactly 1. They contain it. A flint
  doesn't know that both sides are the same number.
- **NaN equals nothing.** `sqrt(a)**2 == a` is false for `a = -2`, because there is no
  real answer on the way.
- **`flint(0) / flint(0.0)` is 0,** although `flint(0) == flint(0.0)`. The float 0.0 is
  an interval around 0, and 0 divided by any other number in it is 0. The only number
  that both sides share is 0, and 0/0 has no answer.
- **`atan2` across the cut** at ±π gives one interval that runs past π. `y = [-1, 0]`
  with `x = [-2, -1]` gives `[π, 5π/4]`, which doesn't equal `atan2(-1, -1)`, or -3π/4.
  The angles are right modulo 2π.

## A narrower input can give a wider result

Usually a narrower input gives a result inside that of a wider one. The exceptions:

- **No valid pair:** `1 / [0, 0]` is `[-inf, inf]`, but `1 / [0, 4]` is `[1/4, inf]`.
- **`log` around an exact 0 or 1:** `log(1, base)` is an interval around 0 that is up to
  about 2e-308 wide on each side, where a base that touches 1 gives ±5e-324. And
  `log(0, base)` is `[big, inf]` only for a base that touches 0 or 1. For others the
  finite bound is smaller, by up to about 700 times for a very large base.
