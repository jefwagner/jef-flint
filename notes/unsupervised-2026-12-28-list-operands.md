# Run summary: lists in all operators, and `+a`

**Status:** done. Branch `agent/2026-12-28-list-operands`, from `dev`. The goal is in
`notes/goal-2026-12-28-list-operands.md`. jef only has to review and merge: there is no workflow file to move.

## What was done

- **A list or tuple can stand on either side of every operator** of `flint` and `flint_array`: `+ - * / **`, `@` for arrays, and all
  comparisons. The result has the same bits as with `flint_array.from_list(the_list)`.
- **Assigning** a list works with every kind of index, and `a.dot([1, 2])` works.
- **`x += a` for a list `x`** gives the sum as a new flint array. The old list isn't changed.
- **`+a`** gives an independent copy, and `+flint(1)` the flint.
- **How:** all operators already read their operand in one place, `Operand::new`. It now tries a list last. The core crate is unchanged.
- **The site** says so in "Arrays", "Comparing", "Coming from numpy" and the reference. The README needed no change.

## What now raises an error

- `a == ['x']` and `a == [None]`: `TypeError`. `a == [1, 2, 3]` for two elements, and uneven lists: `ValueError`. All were `False`.
- `flint(1) in [[1, 2], flint(1)]`: `ValueError`, as agreed. If the flint comes first, it is found, and nothing is raised.

`None`, strings, sets, ranges and dicts are as before.

## Test results

- `cargo test --workspace`: 532 passed, and 8 doc tests. `uv run pytest`: 1487 passed, and the site's test skipped, because it needs the
  docs group. `uv run pytest ci`: 20 passed.
- With the docs group, the site builds without warnings and its tests pass.
- The wheel with three numpy versions: 1468 passed each. The 4 skipped need the repo.
- Clippy: the 6 known warnings. `cargo fmt --check -p jef-flint-py` passes.
- CI runs on the PR. Its result is in the notification.

**Tests that said the opposite:** `test_operators_take_no_lists` and `test_lists_are_not_operands` are gone. In
`test_failed_assignment_changes_nothing`, `test_refused_values_change_nothing`, `test_unsupported_operand_raises_type_error`,
`test_power_errors` and `test_refused_operands`, the list was replaced by something that is still refused. The new tests are in
`tests/test_operand_lists.py`.

## Speed

Best of many runs, `dev` and this branch in turn, in ns:

| | before | after |
|---|---|---|
| `flint + float` | 138 | 142 |
| `flint + int` | 160 | 163 |
| `flint == flint` | 54 | 56 |
| 4 elements + 4 elements | 300 | 301 |
| `a[0] = 1` | 383 | 392 |
| `a == None` | 130 | 143 |

Only the last does more work now, because a list is looked for before giving up. The others differ by no more than noise.

## Next steps

The release, by `notes/releasing.md`. Before that, jef still has to set up GitHub Pages and crates.io.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

Nothing new.
