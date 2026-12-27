# Goal: `dot` and `@`

**Status:** approved by jef on 2026-12-27.
**Slug:** `dot-matmul`. **Base branch:** `dev`. **Spend cap:** $15.

Read `AGENTS.md` first, then `notes/summation.md`, `crates/jef-flint/src/nd/reduce.rs`,
`notes/nd-arrays.md`, and decisions 14, 18, 19 and 20 in `notes/decisions.md`.

## What should be true at the end

1. In Python, `a @ b` works for `flint_array` by numpy's rules, and `a.dot(b)` for one and two
   dimensions.
2. In Rust, the `ND` types have `dot` and `matmul`, for f32 and f64.
3. The results contain the exact answer and stay narrow, because the rounding errors of the
   products and of the sums are both tracked.
4. The notes explain in prose why that is safe, as they do for `sum`.

## The method (decided)

`Tracked` in `reduce.rs` keeps a sum `s`, rounded to nearest, and a sum `E` of what the roundings
lost, rounded down. A product adds a second loss.

- **The lower bound of a product** of `[al, au]` and `[bl, bu]` is the smallest of the four
  products `al*bl`, `al*bu`, `au*bl`, `au*bu`. Let `p` be the smallest of the four after rounding to
  nearest. Rounding keeps the order, so `p` is the rounded smallest product.
- **What it lost** is the smallest of the four `fma(x, y, -p)`. An FMA (fused multiply-add)
  calculates `x*y - p` with one rounding. The smallest is the exact smallest product
  minus `p`, also if several products round to the same `p`.
- **Then** `p` is added to `s` with `two_sum`, and both losses go to `E`, each followed by a step
  down.
- **The upper bound** is the lower bound of the negated products, as in `sum`.
- **f32:** the product of two f32 is exact in f64, so it needs no FMA. Add up in f64 and round
  outward to f32 once at the end, as `sum` does.

**Tiny products need care.** If a product is near the smallest floats, the FMA result is itself
rounded, by at most half of 5e-324. The argument to check: the step down after adding to `E`
moves by at least 5e-324, and `E + e` is exact when it is small, so the step also covers
this. Check that it holds, also where `E + e` is not small, write it down, and test
it. If it doesn't hold, widen by a safe amount, and say so in the notes.

**Overflow, infinity and NaN:** if a tracked bound isn't finite at the end, calculate that bound
again with the plain `*` and `+` of flints, so that decision 14 and the rules for infinity
hold. The other bound stays narrow. Check that no infinite error can turn into a normal number:
one step down from infinity is the largest float. In `matmul` only the results that need it are
calculated again.

**No elements** give exactly 0, as in `sum`.

## FMA when the code runs (decided)

- The wheel is built for every x86-64, without FMA. So the core checks for `avx2` and `fma` with
  `is_x86_feature_detected!` and then calls a version compiled with
  `#[target_feature(enable = "avx2,fma")]`. Otherwise the same code runs with `mul_add`, which is
  correct but slower. Other processors use the same general code.
- **Both versions give the same bounds, bit for bit.** Test this. Each must be callable by the tests
  whatever the processor has.
- Keep the `unsafe` to that one call, with a comment that says why it is safe. Check once per call
  of `dot` or `matmul`, not for each element.
- The check needs `std`. Note in `crates/jef-flint/notes.md` that a `no_std` build would use the slow
  version and needs an FMA from somewhere.
- No global compiler flags such as `target-cpu`, and nothing that lets the compiler simplify float
  formulas.

## Part 1: Rust

In `crates/jef-flint/src/nd/`, sharing the code of `sum` where that makes it simpler:

- **`FlintND::dot(&rhs) -> Option<Flint<T>>`** for two arrays with one axis of the same length.
  `None` for anything else.
- **`FlintND::matmul(&rhs) -> Option<FlintNDVec<T>>`** by the rules of numpy's `@`:
  - An array with one axis counts as a row on the left and as a column on the right, and that
    axis is dropped from the result. Two of them give a result without axes.
  - With more than two dimensions, the last two are the matrices and the others broadcast.
  - `None` if either has no axes, the shapes don't fit, or the result has more than 8 dimensions or
    is too big for a `Shape`.
- Both take any `FlintND` on the right, including sliced, reversed, transposed and broadcast
  views. The result must not depend on the layout, bit for bit.
- `matmul` calculates several columns side by side. Its results needn't be bit for bit those of
  `dot`, because the order of adding may differ. Say so if they aren't.
- The 4×4 functions in `linalg.rs` (`mat_mul`, `apply`, `dot` and the others) stay as they are.

## Part 2: Python

- **`a @ b`** and the reflected form. One side is a `flint_array`, the other a `flint_array` or a
  numpy array of a type that `+` accepts now, converted the same way. Two arrays with one axis
  give a `flint`, everything else a `flint_array`.
- **`a @= b`** makes a new array, as `+=` does.
- **`a.dot(b)`** takes the same operands and is the same as `@` for one and two dimensions, also
  mixed. If either has more than two dimensions it raises `ValueError`, with a message that says to
  use `@`, because numpy's `dot` combines the axes differently there.
- **Errors:**
  - Shapes that don't fit raise `ValueError` that names both shapes.
  - A scalar on either side, a flint or an array without axes: `@` raises the same kind of error as
    numpy, `ValueError` for an array without axes and `TypeError` for a scalar. `a.dot(2)` is
    refused too: the message suggests `*`.
  - Lists raise `TypeError`, as for the other operators.
  - More than 8 dimensions in the result raises `ValueError`. A result too large for memory raises
    `MemoryError` and doesn't abort the process.
- Release the GIL only if the other operators do. Python signals needn't interrupt a long product.

## Constraints

- No existing result changes, including `sum` and `mean`, bit for bit.
- `sum` over a million elements is at most 5% slower than on `dev`. If noise makes this hard to
  decide, say so with numbers.
- No new dependency. `num-bigint`, `fractions` and the like aren't needed in Rust: exact checks can
  be done in Python with `fractions.Fraction`, or in Rust with integers.
- No change to `src/arith.rs`, `src/math.rs`, `math_lib.rs`, `linalg.rs` or the `pxfm` version.
- Don't reformat existing core files in bulk. New code is fmt-clean and clippy-clean.
- **Accepted:** large matrices are far slower than numpy's, about 4 s against 0.02 s for 1000×1000.
- **Out of scope:** `np.dot(a, b)` and `np.matmul(a, b)` as functions, `einsum`, `vecdot`, inverses and
  solving, threads, products by midpoint and radius with numpy's `@`, `cumsum`, `std` and `var`.
- Stop as `blocked` if two rules here contradict each other in a way that matters.

## Definition of done

**Core tests,** for f32 and f64

- [ ] `dot` contains the exact result, checked with exact arithmetic, for exact and for wide inputs:
      random signs, intervals that contain 0, ties between rounded products, almost complete
      cancellation, very different sizes, and lengths 0, 1, and around the number of lanes.
- [ ] Tiny products, where the FMA result is rounded, and results below the smallest normal float.
- [ ] Overflow, infinite bounds, `[-inf, inf] * 0` and NaN: the same as with plain `*` and `+` for
      the bound that needs it, and the other bound stays narrow.
- [ ] A limit on the width, derived in the notes and tested, as for `sum`.
- [ ] The versions with and without the processor's FMA give the same bits.
- [ ] `matmul` for all combinations of dimensions up to 4 and an example with 8, against `dot`-like
      exact results for each element, with lengths 0 and 1, and with every kind of view.
- [ ] Every `None` case.

**Python tests**

- [ ] Random shapes against numpy, up to 8 dimensions and with lengths 0 and 1: shape, whether the
      result is a scalar, and the kind of error. Values against `fractions.Fraction`.
- [ ] numpy arrays on either side, of every type that `+` accepts; `@=`; `a @ a`; transposed, sliced
      and read-only numpy arrays.
- [ ] `dot` against `@`, and every refused operand above with its message.
- [ ] `MemoryError` for a result too large for memory, such as `(n, 1) @ (1, n)`.

**Checks**

- [ ] Break the code on purpose in several places, such as the direction of a step, a dropped loss
      and a tie: the tests notice each one, or the summary says why it makes no difference.
- [ ] Speed from Python, next to numpy: `dot` of 1000 and of a million elements, and `@` for
      `(3, 3)`, `(100, 100)`, `(1000, 1000)`, and `(1000, 1000)` with a vector. Also the version without
      the processor's FMA, from Rust. **Aim:** at most 6 ns per product with FMA for a million
      elements and for `(1000, 1000)`. If it isn't met, the summary says why.
- [ ] Width of the results for a million elements, next to adding up with `*` and `+`. The trial gave
      2 ULP for exact numbers from 0 to 1, 7 ULP after `from_numpy`, and 2607 ULP for mixed signs after
      `from_numpy`.
- [ ] `sum` against `dev`, as above.
- [ ] `cargo test --workspace` and `uv run pytest` pass.
- [ ] The built wheel passes the Python tests with numpy 1.23.2, 2.0 and the newest, as
      `AGENTS.md` describes.
- [ ] `cargo clippy --workspace` has at most the 6 baseline warnings, and
      `cargo fmt --check -p jef-flint-py` is clean.

**Documents**

- [ ] `notes/summation.md`: a section on products, in the same style as the rest: the idea, why the
      exact answer is always inside, tiny products, where it stops working, and measured widths and
      times.
- [ ] `notes/decisions.md`: 22, `dot` and `@` track the errors of products with FMA, chosen when the
      code runs. Include what was rejected: Dekker's splitting (slower with FMA, and it overflows for
      large numbers), midpoint and radius (wider), and numpy's `dot` for more than two dimensions.
- [ ] `notes/nd-arrays.md` (the rules for shapes), `README.md` (an example, and that large matrices are
      slow), `crates/jef-flint/notes.md`, doc comments and docstrings, `backlog.md`, `changelog.md`,
      and `AGENTS.md` (status, next step, layout, test counts).

**End of the run**

- [ ] Summary in `notes/unsupervised-<date>-dot-matmul.md` and this goal as
      `notes/goal-<date>-dot-matmul.md`, both committed.
- [ ] Branch pushed, and a PR to `dev` opened but not merged.
- [ ] Exactly one `notify-jef`, with the PR's URL in the subject.
