# Goal: `sum` and the other reductions

**Status:** approved by jef on 2026-12-27.
**Slug:** `reductions`. **Base branch:** `dev`. **Spend cap:** $15.

Read `AGENTS.md` first, then `notes/nd-arrays.md`, `notes/arithmetic.md` and decisions
12, 14 and 16 to 18 in `notes/decisions.md`.

## What should be true at the end

1. `sum`, `prod`, `mean`, `min` and `max` work on every `ND` type in the Rust core and on
   `flint_array` in Python, over all elements or along chosen axes.
2. `sum` always contains the true answer and yet stays a few ULP wide, however many
   elements it adds.
3. A note in prose, `notes/summation.md`, explains how both can be true. jef asked for it
   specifically: it is a main result of this run, not an afterthought.

## Part 1: `sum`

**The problem.** `+` rounds each bound outward by one ULP. That is right for one addition,
but adding a million numbers in [0, 1] one by one gives a sum 1.3 million ULP wide.

**The method (decided).** Calculate the rounding error of each addition exactly, add up
those errors too, and round outward once at the end. For the lower bounds `x_1 … x_n`:

    s = 0, E = 0
    for each x:
        s, e = two_sum(s, x)     # s is rounded to nearest; e is exactly what was lost
        E = nd(E + e)            # rounded down, so E is never above the true sum of the e
    lb = nd(s + E)

The upper bounds do the same with `nu`. `two_sum` is Knuth's, six additions without a
branch.

**Why it contains the answer.** Without overflow, no step loses anything:
`x_1 + … + x_n = s + e_1 + … + e_n` holds exactly. Only adding up the `e` and
the last step round, and both round outward. The errors are about 1e16 times smaller than
the sum, so rounding *them* outward a million times costs almost nothing.

**Measured in a trial** (f64, 8 lanes; the width of the result, exact inputs):

| Method | 1000 in [0, 1] | 1 million in [0, 1] | 1 million in [-1, 1] | Time for 1 million |
|---|---|---|---|---|
| one by one with `+` | 1316 ULP | 1.3 million ULP | 1.9 million ULP | 4.7 ms |
| pairwise | 40 ULP | 60 ULP | 8723 ULP | 1.9 ms |
| **errors tracked** | 2 ULP | 2 ULP | 2 ULP | 3.1 ms |

**Rules:**

- **`f32` is added up in `f64`,** with the same method, and rounded outward to `f32` at the
  end. Tracking the errors in `f32` itself isn't enough: in a trial with a million elements
  the lower bound was already 4 ULP off, because `n * 6e-8` is no longer small.
- **Overflow and infinity.** `two_sum` is only exact without overflow; otherwise its error
  is NaN. If a result isn't finite, calculate it again with plain interval addition, which
  handles infinity by decision 12. The result must still contain the true answer, also if
  only a partial sum overflows. No `[inf, inf]` or `[-inf, -inf]` may come out.
- **NaN** in any element makes both bounds NaN.
- **One element** is returned unchanged, because nothing is added. **No elements** give
  exactly 0.
- Splitting the work into lanes or blocks is fine. The same elements with the same shape
  must give the same bits, whether they are contiguous, sliced or transposed. A sum along
  an axis needn't have the same bits as the sum of that slice alone.

**How narrow it must be.** With `L` the exact sum of the `n` lower bounds, `u = 2^-53`, and
without overflow:

    L - lb  <=  3 ULP(L) + 4 n² u² Σ|x_i| + 2 n * 5e-324

and the same for the upper bounds. The last two terms matter only if the terms cancel
almost completely, or are subnormal. For `f32`, ULP is that of `f32`, and the other terms
are far below it.

## Part 2: the others

- **`mean`** is `a.sum() / n`, with the normal division and `n` as an exact flint (widened
  if the float type can't hold it). So the mean of no elements is `flint(0) / 0`, which is
  `[-inf, inf]` (decision 16). numpy gives NaN with a warning there.
- **`prod`** multiplies with the normal rule, so it widens by about an ULP at each end per
  element. That is accepted: tracking errors for products is out of scope. The product of no
  elements is exactly 1, and one element is returned unchanged.
- **`min`** is `[smallest lb, smallest ub]`, and `max` is `[largest lb, largest ub]`. That
  is exactly the interval of the true minimum or maximum, without rounding. It needn't be
  one of the elements: the minimum of `[0, 4]` and `[1, 2]` is `[0, 2]`. Python's own
  `min(a)` returns an element instead; the docstring says so.
- **NaN** in any element makes the result of all of these NaN. Rust's `f64::min` drops NaN,
  so check for it.
- **`min` and `max` of no elements:** `None` in Rust, `ValueError` in Python.

## Part 3: the API

**Python:** `a.sum(axis=None, *, keepdims=False, dtype=None, out=None)`, and the same for
the other four.

- `axis` is `None`, an integer (anything with `__index__`, negative ones count from the
  end), or a tuple of them. `axis=()` reduces nothing. `keepdims=True` keeps reduced axes
  with length 1.
- A result without dimensions is a `flint`, otherwise a `flint_array`.
- **`np.sum(a)`, `np.prod`, `np.mean`, `np.min` and `np.max` work,** also with `axis` and
  `keepdims`. numpy hands these to the method with `out=None`, and `np.mean` also with
  `dtype=None`; this was checked for numpy 1.23.2, 2.0.2 and 2.5.5. That is the only reason
  for these two arguments: any value but `None` raises `TypeError`.
- **Errors as in numpy:** an axis out of range raises numpy's own `AxisError`
  (`numpy.exceptions.AxisError`, or `numpy.AxisError` in versions without it), a repeated
  axis `ValueError`, and a float, a list or a `bool` as axis `TypeError`. As in numpy, an
  array without dimensions accepts the integers 0 and -1.
- `min` and `max` raise `ValueError` if elements of the result would come from no elements.
  Follow numpy where the result itself is empty: `(0, 3)` along axis 1 gives shape `(0,)`,
  but `(0, 0)` along axis 1 raises.
- A result too large for memory raises `MemoryError`, by the check that broadcasting
  already uses: for example shape `(10**13, 0)` summed along axis 1.
- **No module functions** (`jef_flint.sum`): `from jef_flint import *` would replace
  Python's own `sum`, `min` and `max`.

**Rust:** methods for all elements that return a `Flint`, and methods for a list of axes
that return a `FlintNDVec`, or `None` for an axis that is out of range or repeated. Choose
names that fit the crate; put the code in `src/nd/`. Nothing panics on bad axes.

## Part 4: the note, `notes/summation.md`

Written for someone who knows floats but not this trick, in plain prose, about one to two
pages. It covers:

- **The problem:** why the plain way explodes, with numbers, and why pairwise addition only
  helps when the terms don't cancel.
- **The idea:** the error of an addition is itself a float and can be calculated exactly.
  So nothing is lost, only written down in a second place.
- **A small example** with actual numbers that can be followed by hand, checked by running
  it.
- **Why the interval still contains the true answer:** the argument step by step, saying
  where rounding happens and in which direction. State what it depends on: rounding to
  nearest, no overflow, and that the compiler doesn't reorder float operations.
- **Why it stays narrow:** the bound above, derived in words and one or two formulas.
- **Where it stops working,** and what happens then: overflow and infinity, `f32`, near
  complete cancellation, inputs that are wide themselves, and `prod`.
- **Measured widths and times** of the final code, not of the trial.

The code has a shorter version as comments at the place where it happens, and points to the
note. If the argument above turns out wrong in some detail, correct it and say so in the
summary.

## Constraints

- No existing result changes. No change to scalar arithmetic, `src/arith.rs`,
  `src/math.rs`, `math_lib.rs` or the `pxfm` version. No new dependency.
- Existing tests don't change.
- Don't reformat existing core files in bulk. New code is fmt-clean and clippy-clean.
- **Out of scope:** `cumsum`, `dot` and `@`, `std`, `var`, `argmin`, `argmax`, `any`, `all`,
  values for `dtype`, `out`, `where` or `initial`, reductions for the flat types, changes to
  `linalg.rs`, and multiple threads.
- Stop as `blocked` if two rules here contradict each other in a way that matters.

## Definition of done

**Core tests,** for f32 and f64

- [ ] `sum` against exact arithmetic (integers or fractions, in a test helper or in Python):
      it contains the exact sum and meets the bound above. Inputs: random with one sign and
      with mixed signs, almost complete cancellation, very different sizes in one array,
      subnormal numbers, and wide intervals; lengths from 0 to 100, and 1 million.
- [ ] Overflow of the result and only of a partial sum, infinite bounds, NaN at every
      position of a short array.
- [ ] `prod`, `mean`, `min` and `max` contain the exact answer; `min` and `max` equal it.
- [ ] Every reduction along every set of axes of small arrays with up to 4 dimensions,
      and an example with 8, compared with adding up the right elements exactly. The same
      bits for a view and its copy, also sliced, reversed, transposed and broadcast.

**Python tests**

- [ ] Shapes and errors agree with numpy for many random shapes and axes, with lengths 0
      and 1, 0 to 8 dimensions, negative axes, tuples and `keepdims`.
- [ ] `sum`, `prod` and `mean` contain the answer calculated with `fractions.Fraction`; `min`
      and `max` equal it.
- [ ] `a.sum() == a[0] + a[1] + …` and `a.mean() * n == a.sum()`, by overlap.
- [ ] The five numpy functions, the refused arguments, `MemoryError`, and that
      `from jef_flint import *` leaves `sum`, `min` and `max` alone.

**Checks**

- [ ] Speed from Python: `sum` of 1 million elements takes no longer than `a + a` (11 ms
      here). `(1000, 1000)` along each axis takes at most twice as long as the whole sum. If
      an aim isn't met, the summary says why. Also report all five for 10, 1000 and 1
      million elements.
- [ ] `cargo test --workspace` and `uv run pytest` pass.
- [ ] The built wheel passes the Python tests with numpy 1.23.2, 2.0 and the newest, as
      `AGENTS.md` describes.
- [ ] `cargo clippy --workspace` has at most the 6 baseline warnings, and
      `cargo fmt --check -p jef-flint-py` is clean.

**Documents**

- [ ] `notes/summation.md`, as Part 4 says.
- [ ] `notes/decisions.md`: 19, how `sum` is calculated; 20, the rules of the other
      reductions, for empty arrays, and why there are no module functions.
- [ ] `notes/nd-arrays.md`, `README.md` (a short example that shows the width of a long
      sum, with a link to the note), `crates/jef-flint/notes.md`, doc comments and
      docstrings, `backlog.md`, `changelog.md`, and `AGENTS.md` (the new note, status, next
      step, layout, test counts).

**End of the run**

- [ ] Summary in `notes/unsupervised-<date>-reductions.md` and this goal as
      `notes/goal-<date>-reductions.md`, both committed.
- [ ] Branch pushed, and a PR to `dev` opened but not merged.
- [ ] Exactly one `notify-jef`, with the PR's URL in the subject.
