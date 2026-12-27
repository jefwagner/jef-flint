# Run summary: `dot` and `@`

**Status:** done. Branch `agent/2026-12-27-dot-matmul`, from `dev`. The goal is in
`notes/goal-2026-12-27-dot-matmul.md`.

## What was done

- **Python:** `a @ b` by numpy's rules for shapes, with a `flint_array` or a numpy array on either
  side, and `a.dot(b)` for one and two dimensions. `a @= b` makes a new array.
- **Rust:** `dot` and `matmul` on the `ND` types, for f32 and f64, and `Shape::matmul`.
- **The errors of the products are tracked** with a fused multiply-add (FMA) and added to those
  that `sum` tracks. The code asks for the processor's FMA when it runs. Without one, the results
  have the same bits.
- **The explanation** is in `notes/summation.md`, in a new second half about products, and the
  decision is number 22.

## Results

| From Python, float64 | time | for each product | numpy |
|---|---|---|---|
| `dot` of 1000 | 5.3 µs | 5.3 ns | 1.5 µs |
| `dot` of a million | 5.1 ms | 5.1 ns | 0.05 ms |
| `(3, 3) @ (3, 3)` | 1.9 µs | 69 ns | 1.7 µs |
| `(100, 100) @ (100, 100)` | 5.3 ms | 5.3 ns | 0.07 ms |
| `(1000, 1000) @ (1000,)` | 5.3 ms | 5.3 ns | 0.03 ms |
| `(1000, 1000) @ (1000, 1000)` | 5.2 s | 5.2 ns | 0.015 s |

- **The aim of 6 ns is met.** The goal estimated 4 s for the largest one, and it is 5.2 s: the trial
  used a simpler step down and didn't handle infinity.
- **Without the processor's FMA:** 30 ns for each product, against 5.5 ns, measured in Rust.
- **`sum` is unchanged:** 3.03 to 3.10 ms for a million, against 3.05 to 3.11 ms on `dev`, and `sum` and
  `mean` of 3000 random arrays have the same bits.

Widths in ULP, for a million products:

| | `a @ b` | one by one with `*` and `+` |
|---|---|---|
| exact numbers from 0 to 1 | 2 | 1,300,124 |
| exact numbers from -1 to 1 | 2 | 1,530,067 |
| 0 to 1, after `from_numpy` | 7 | 1,301,211 |
| -1 to 1, after `from_numpy` | 5210 | 820,386 |

The last one differs from the 2607 in the goal because the random numbers are others: the sum
cancels, so its ULP depends on them.

## Test results

- `cargo test --workspace`: 533 passed (513 before). clippy: the 6 old warnings. Formatting is
  clean for the binding and `nd/`.
- `uv run pytest`: 747 passed (732 before). The wheel passes all 747 with numpy 1.23.2, 2.0.2 and
  2.5.5.
- Eleven mistakes put into the code on purpose: the tests caught ten. The other one changes only
  padding that is never read.

## What was learned

- **Tiny products are covered.** The step down after adding a loss is always enough for the
  FMA's own rounding near 5e-324. The proof is in `notes/summation.md`.
- **The tests found a wrong result during the run.** To save time, the smallest of the four
  products was found by comparing in pairs. A NaN from infinity times 0 could then replace the
  smallest number and be skipped itself. It is fixed, and the notes explain it.

## Worth checking in the review

- **A scalar beside `@` raises `TypeError`,** as the goal says. numpy raises `ValueError`, so the
  goal's "same kind of error as numpy" doesn't hold there.
- **`x @= b` with a numpy array `x`** raises `TypeError`, because numpy doesn't ask `flint_array`.
  `x = x @ b` works.
- **A long product can't be interrupted** with Ctrl-C, and other Python threads wait for it, as for
  the other operators. Only here can it take seconds.
- **The exact arithmetic of the `sum` tests** moved to `nd/exact.rs`, and now also takes products.

## Next steps

Pickling and `copy`. Then `cumsum`, `std` and `var`, and faster products of large matrices.
All are in `backlog.md`.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

- `jef_flint.flint_array` has `@` and `dot`. The results contain the exact answer and stay about 2 ULP
  wide for exact inputs, because the rounding errors of products and sums are tracked.
