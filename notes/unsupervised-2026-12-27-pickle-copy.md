# Run summary: pickling and `copy`

**Status:** done. Branch `agent/2026-12-27-pickle-copy`, from `dev`. The goal is in
`notes/goal-2026-12-27-pickle-copy.md`.

## What was done

- **Pickling:** flints and flint arrays can be pickled with every protocol, and every bound comes
  back bit for bit. `multiprocessing` works. With protocol 5 other tools can move the
  bounds out of band.
- **Copying:** `copy.copy` and `copy.deepcopy` for both, and `a.copy()`. A copy of an array shares the
  bounds until one of the two is changed. A copy of a flint is the flint itself.
- **`flint.from_bounds(lb, ub)`** makes a flint with exactly these bounds. For this the core has a new
  `Flint::from_bounds`, with the same check as for arrays. Nothing else changed in the core.
- **The format** is described in `notes/nd-arrays.md`, and decision 23 gives the reasons. Stored pickles
  for protocols 0 to 5 are in `tests/test_pickle.py`.

## Results

For a `(1000, 1000)` array, which has 16 MB of bounds, in ms:

| | `flint_array` | numpy, 16 MB |
|---|---|---|
| `pickle.dumps`, protocol 5 | 11 | 10 |
| `pickle.dumps`, protocol 4 | 14 | 11 |
| `pickle.loads` | 20 | 1.4 |
| `a.copy()` | 0.0001 | 1.3 |

- **Loading is slower than numpy** because it checks every pair of bounds, and copies the data twice.
  One copy could be saved with `unsafe` code. I left it out, because PyO3 marks its safe-looking way
  to do it as unsound.
- **`a.copy()` takes 0.1 µs,** for 10 elements as for a million.
- **What exists is as fast as on `dev`:** `flint(0.1)` 150 and 156 ns, `f + g` 133 and 130 ns. For `a[0] = 1` a
  first measurement gave 7% more. With 16 runs of each the medians are 435 and 430 ns, so that
  was noise.

## Test results

- `cargo test --workspace`: 534 passed (533 before). clippy: the 6 old warnings. Formatting is
  clean for the binding.
- `uv run pytest`: 858 passed (747 before). The wheel passes all 858 with numpy 1.23.2, 2.0.2 and
  2.5.5.
- Pickles with protocols 4 and 5 load in all nine combinations of Python 3.11 with numpy 1.23.2,
  Python 3.12 with numpy 2.0.2, and Python 3.14 with numpy 2.5.5.
- Eleven mistakes put into the code on purpose: the tests caught all of them.

## Worth checking in the review

- **The names `jef_flint._flint_from_pickle` and `jef_flint._array_from_pickle`** are fixed once a
  version is released, because pickles contain them.
- **Not tested:** big-endian machines. The code swaps the bytes there, but there is none here.
- **`flint.from_bounds(True, True)`** works, because Python's bools are integers, as in `flint(True)`. A numpy
  bool is refused.
- **The first write after `a.copy()`** copies all the bounds, so it takes the time that the copy
  seemed to save.

## Next steps

`cumsum`, `std` and `var`, then faster products of large matrices. Both are in `backlog.md`.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

- `jef_flint` flints and flint arrays can be pickled and copied exactly, and sent between processes.
  From the first release on, pickles keep loading in later versions.
