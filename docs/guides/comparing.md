# Comparing

A comparison of two flints asks what is known about the exact numbers.

| Written | True if |
|---|---|
| `a == b` | the intervals overlap: the numbers *could be equal* |
| `a != b` | they don't overlap: the numbers are *certainly different* |
| `a < b` | all of `a` is below all of `b`: *certainly less* |
| `a <= b` | `a < b` or `a == b`: *less, or could be equal* |

```{intervals}
:alt: a from 1 to 3 and b from 2 to 4 overlap. c, from 5 to 6, is to the right of both.
a: 1 3
b: 2 4
c: 5 6
```

```{example}
:output:
from jef_flint import flint

a, b, c = flint.from_bounds(1, 3), flint.from_bounds(2, 4), flint.from_bounds(5, 6)
print(a == b, a < b, a <= b)
print(a == c, a < c, a <= c)
```

For any two flints exactly one of `<`, `==` and `>` is true, unless one of them is NaN. NaN is never equal, less or
greater, as for floats.

## `==` doesn't carry over

If `a == b` and `b == c`, then `a == c` can still be false:

```{intervals}
:alt: a from 0 to 2 overlaps b from 1 to 3, and b overlaps c from 2.5 to 4, but a and c don't overlap.
a: 0 2
b: 1 3
c: 2.5 4
```

```{example}
:output:
a, b, c = flint.from_bounds(0, 2), flint.from_bounds(1, 3), flint.from_bounds(2.5, 4)
print(a == b, b == c, a == c)
```

That has consequences:

- **Flints can't be keys** of a dict or elements of a set. `hash(a)` raises `TypeError`.
- **Sorting** puts flints that overlap in no special order.
- **`f in x`** compares `f` with the items of the list `x`. If an item is itself a list or an array, that can raise
  `ValueError`, as for numpy's numbers.
- **Don't group by `==`** with neighbors. Compare all with the same value.

## `if a:`

As for floats, `if a:` means `if a != 0:`. For a flint, that is true only if it is certainly not 0. So this never
divides by something that could be 0:

```{example}
:output:
x = flint(0.1) * 3 - flint(0.3)
if x:
    print(1 / x)
else:
    print("x could be 0")
```

`not a` means "could be 0", and not "is 0".

An array has no single answer. Compare it, and use `all` or `any`:

```{example}
:output:
from jef_flint import flint_array

x = flint_array.from_list([0.1, 0.2]) * 3
print((x == flint_array.from_list([0.3, 0.6])).all())
```

## The laws of arithmetic hold

With `==`, two ways to write the same calculation agree, although their bounds differ:

```{example}
:output:
a, b, c = flint(0.1), flint(0.2), flint(0.3)
print((a + b) + c == a + (b + c))
print((a / c) * c == a)
```

Both results contain the exact answer, so they overlap. That also holds around 0 and infinity.
[Which laws hold](https://github.com/jefwagner/jef-flint/blob/main/notes/arithmetic.md) has the details.

What doesn't work is to cancel something. `a - a` contains 0, but is as wide as twice `a`, because a flint
doesn't know that both sides are the same number:

```{example}
:output:
a = flint.from_bounds(1, 2)
difference = a - a
print(difference == 0)
print(difference.lb, difference.ub)
```

So write formulas in which each variable occurs as few times as possible.
