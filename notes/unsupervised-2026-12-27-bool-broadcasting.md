# `bool` of a flint, and numpy's broadcasting

Run of 2026-12-27 on `agent/2026-12-27-bool-broadcasting`, from
`goal-2026-12-27-bool-broadcasting.md`. **Status: done.**

- **`bool(a)`** is `a != 0`: `False` if the interval contains 0.
- **Arrays broadcast by numpy's rule** in operators, comparisons, `**`, `log`, `atan2`,
  `hypot` and assignment. A `(100, 3)` array plus a `(3,)` array works, in both orders,
  and with numpy arrays.

## What to know

- **A short last axis is slower.** `(333333, 3) + (3,)` takes 2.6 times as long as two
  arrays of that size, and `==` 3.3 times. The goal set no limit for this case. numpy
  takes about twice as long there.
- **`MemoryError` is only raised if the system refuses the memory at once,** as with
  numpy. Linux can still promise more than it has. The check asks for up to three times
  the size of the result, because repeated operands may be copied too.

## What was done

- **Core:** `Shape::broadcast`, `Shape::can_be_assigned_to`, and `broadcast_to` for shared
  views. Repeated axes have stride 0, and mutable views can't have them.
- **Speed of broadcasting:** my first version was up to 10 times as slow as equal shapes,
  for f32. Copying the whole repeated operand needed new memory, which took longer than
  the arithmetic. It is now copied in blocks of about 1000 elements.
- **Copying strided views,** such as a transposed array, now goes row by row too.
- **Existing tests that changed,** all because shapes now fit or the message is new:
  - Rust: `test_views_of_different_shape`, `test_no_broadcasting` (now
    `test_vecs_of_different_shape`), `test_compare_different_shape`,
    `test_different_shapes` and `test_assign_different_shape`.
  - Python: `test_different_shapes_raise` in two files (one is now
    `test_shapes_that_do_not_fit_raise`) and `test_failed_assignment_changes_nothing`.
    `test_truth_value_raises` got one more shape.

## Speed

Time after divided by time before, for `+ - * /` on equal shapes or with a scalar:

| | f64 | f32 |
|---|---|---|
| 1 million elements | 0.99–1.01 | 0.97–1.02 |
| 10 elements | 0.91–1.05 | 0.87–1.03 |

Single runs vary by about 5% for 10 elements, more in a few cases.

Broadcasting in Rust, compared with two `(1000, 1000)` arrays:

| Shapes | f64 | f32 |
|---|---|---|
| `(1000, 1000)` with `(1000,)` or `(1000, 1)` | 1.02–1.06 | 1.36–1.49 |

From Python, `+` took 3.1 ms for equal shapes and 4.4 ms with `(1000,)`: 1.4 times as
long. The full table is in `notes/nd-arrays.md`.

## Test results

- `cargo test --workspace`: 468 passed (451 before).
- `uv run pytest`: 674 passed (618 before).
- The wheel passes the same tests with numpy 1.23.2 (Python 3.11), 2.0.2 (3.12) and
  2.5.5 (3.14).
- `cargo clippy --workspace`: the 6 baseline warnings. `cargo fmt --check -p jef-flint-py`:
  clean.
- **Same bits as `dev`** for equal shapes and scalars: 210 comparisons of 1 million
  elements each for f32 and for f64, over all operators, comparisons and functions of two
  arguments. None differ.

## Next steps

1. Review and merge this PR.
2. Choose what is next from `backlog.md`: `sum` and other reductions, or indexing with
   masks and integer arrays.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- jef-flint's arrays now broadcast like numpy's, and `if a:` on a flint means "certainly
  not 0". Nothing is released yet.
