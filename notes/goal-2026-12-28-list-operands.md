# Goal: lists in all operators, and `+a`

**Status:** approved by jef on 2026-12-28.
**Base branch:** `dev`. **Branch:** `agent/<date>-list-operands`. **Spend cap:** $5.

Read `AGENTS.md` and `crates/jef-flint-py/src/operand.rs`, `list.rs`, `array.rs` and `scalar.rs` first.

## Goal

In Python, a list or tuple can stand on either side of every operator of `flint` and `flint_array`, and is read as
`flint_array.from_list` reads it. Unary `+` works too. This has to come before 0.1.0, because today `a == [1, 2]` is silently
`False`, and changing that later could break code.

## What changes

1. **Operators:** `+ - * / **`, `@`, and `== != < <= > >=`, with the list on the left or the right. The result is the same,
   bit for bit, as with `flint_array.from_list(the_list)` in its place. Each number keeps its own type, so ints stay exact.
2. **Single flints too:** `flint(1) + [1, 2]` gives an array, and `flint(1) == [1, 2]` a numpy array of bools, as with a
   numpy array now.
3. **Assigning and `dot`:** `a[0:2] = [5, 6]`, with every kind of index, and `a.dot([1, 2])`. The rules for shapes are
   those for arrays.
4. **In place:** `a += [1, 1]` works like `a += array`. For a list `l`, `l += a` gives the elementwise sum, a new `flint_array`,
   where it now appends the flints to the list. `l *= a` gives the product.
5. **`+a` and `+flint(1)`:** the same bounds, bit for bit. `+a` is an independent array, as `a.copy()` is.

## Errors

- An element that can't become a flint, as in `a == ['x']` or `a == [None]`: `TypeError`, also for `==` and `!=`.
- Uneven lists, too many levels, and shapes that don't fit, also for `a == [1, 2, 3]` and `a == []`: `ValueError`, as for
  arrays.
- A failed assignment changes nothing.
- **Unchanged:** `a == None`, `a == "ab"`, sets, ranges, dicts and other types still give `False`, or `TypeError` for operators
  other than `==` and `!=`.

## Known consequences

Agreed with jef; describe them where they matter:

- `flint(1) in [[1, 2], flint(1)]` raises `ValueError`, because the array of bools has no single truth value. numpy's numbers do the same.
- numpy gives `False` for each element for `x == ['a', 'b']`, and here it is an error.

## Constraints

- Only the binding changes, and not the core crate. No results change for operands that aren't lists or tuples.
- The interval logic and the reading of lists stay in one place: use what `Operand::from_argument` and `array_from_list` do now, and
  don't write a second version.
- No loss of speed for numbers, flints, numpy scalars and arrays: look for lists last. Measure `flint + float`, `flint == flint`,
  `flint + int`, `small array + small array` and `a[0] = 1` before and after, alternating between the two builds.
- A list can change while it is read, for example by the `__index__` or another thread. It is copied first, as now.
- Nothing else is added: no `//`, `%`, `round`, `cumsum`, and no lists in `from_numpy`, `from_bounds` or `flint(...)`.
- Publish nothing: no tags, no PR to `main`. Don't change `.github/workflows/`.

## Tests

- Every operator with lists and tuples, nested and flat, on both sides, compared with the same calculation with `from_list`, for
  `flint` and for arrays of several shapes, with broadcasting. Mixed ints and floats, flints and numpy scalars in the lists.
- The in-place forms, and that the original list isn't changed by `l += a`.
- Assigning a list with plain indexes, masks and integer arrays.
- All the errors above, also with the list on the left, and that the types under "Unchanged" behave as before.
- `+a` keeps NaN, infinite bounds and -0.0, and writing to the result doesn't change `a`.
- Tests that say the opposite today are changed, and named in the summary.

## Documents

- **Site:** `docs/guides/arrays.md` (the paragraph that says a list has to become an array first), `docs/from-numpy.md` ("A list is not an
  array"), the operators in `docs/reference/flint.md` and `flint_array.md`, `docs/guides/comparing.md` if it helps, and every other place that this makes
  wrong. New examples are `{example}` blocks.
- **Docstrings** of `flint`, `flint_array` and `dot`, where they say what an operand can be.
- **README** if something in it becomes wrong. It stays short.
- `backlog.md` (remove the two items), `notes/decisions.md`, `changelog.md`, `AGENTS.md` (test counts).

## Definition of done

1. Everything under "What changes" and "Errors" works and is tested.
2. `cargo test --workspace`, `uv run pytest` and `uv run pytest ci` pass. The site builds without warnings, and its tests pass with the `docs` group.
3. The wheel passes with the three numpy versions (`ci/install_and_test.py`).
4. No new clippy warnings, and `cargo fmt --check -p jef-flint-py` passes.
5. The measurements show no loss of speed beyond noise, or the summary says how much.
6. The summary and a copy of this goal are in `notes/`, the branch is pushed, the PR to `dev` is open, CI on it has been looked at and
   its result reported, and jef has been notified once.

`UV_PROJECT_ENVIRONMENT` is `/workspace/.venv` for all worktrees. Runs side by side need another folder each, or they damage it.
