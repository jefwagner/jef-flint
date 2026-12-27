# Goal: pickling and `copy`

**Status:** approved by jef on 2026-12-27.
**Slug:** `pickle-copy`. **Base branch:** `dev`. **Spend cap:** $15.

Read `AGENTS.md` first, then `crates/jef-flint-py/src/scalar.rs`, `array.rs`, `numpy.rs` and
`export.rs`, `notes/nd-arrays.md`, and decision 12 in `notes/decisions.md`.

## What should be true at the end

1. `flint` and `flint_array` can be pickled and loaded with every pickle protocol, so they also
   work with `multiprocessing`. Every bound comes back bit for bit.
2. `copy.copy` and `copy.deepcopy` work for both, and `flint_array` has `a.copy()`.
3. `flint.from_bounds(lb, ub)` makes a flint with exactly these bounds.
4. The format is written down, and stored pickles in the tests show that it still loads.

Today all of this raises `TypeError: cannot pickle 'jef_flint.flint_array' object`, also for a list
or an object that contains one, and `flint.from_bounds` doesn't exist.

## Part 1: `flint.from_bounds(lb, ub)`

- A static method, like `flint_array.from_bounds`. The bounds are not widened.
- **It takes** Python floats, numpy float64 and float32 scalars, and integers that a float holds
  exactly. An integer that isn't exact raises `ValueError`, because rounding it would move the
  bound without saying so. Anything else raises `TypeError`, also a flint.
- **The same rule as for arrays:** each pair needs `lb <= ub`, or NaN in both, and can't be the same
  infinity twice. Otherwise `ValueError`. Share the check and the message with
  `flint_array.from_bounds` if that is simple.
- -0 keeps its sign.

## Part 2: pickling

**A flint** is pickled as its two bounds.

**An array** is pickled as its shape and the raw bytes of its two bounds:

- **Little-endian float64, row-major, always.** A big-endian machine swaps them when it writes and
  when it reads.
- **No numpy objects in the pickle (decided).** numpy 1.23.2 can't load an array that numpy 2 pickled
  with protocol 4. Loading a pickle must not depend on the numpy version.
- **Protocol 5 or later:** wrap the two bounds in `pickle.PickleBuffer`, without copying them first.
  Then other tools can move them out of band, with `buffer_callback`. In band, pickle writes
  them as bytes itself. **Earlier protocols:** `bytes`.
- Both bounds and the shape come from one snapshot of the array, so a write in another thread
  can't fall between them.

**Loading**

- Pickles refer to functions by name, so these names can never change after a release. Use as few as
  possible, and give them a comment that says so. One private function for arrays, such as
  `jef_flint._array_from_pickle`, which is importable but not in `__all__`. It gets a format number
  as its first argument, 1 for now, and raises `ValueError` that names the number for one it doesn't
  know. For flints use a similar function or `flint.from_bounds`, whichever works with
  all protocols without surprises. The name in the pickle must start with `jef_flint.`, not
  `jef_flint._jef_flint.`, so that the compiled module can be renamed.
- It accepts any contiguous buffer for the bounds: `bytes`, `bytearray`, `memoryview`, and what comes
  back out of band. The new array always has its own copy, so a buffer that changes later
  doesn't change it.
- **It checks everything:** the shape is a tuple of integers from 0 up, with at most 8 dimensions,
  both bounds have exactly the bytes that the shape needs, and each pair is an interval. Damaged
  data raises `ValueError` or `TypeError`. It never makes a broken array, panics, or aborts the
  process, also not for a huge shape. `MemoryError` if there isn't enough memory.
- As always with pickle, loading untrusted data can run any code. That is pickle's nature: one
  sentence in the README is enough.

**The promise:** pickles made by a released version load in all later versions. Until the first
release the format may still change. Say so in the README or the notes.

## Part 3: copying

- **A flint** never changes, so `copy.copy(f)` and `copy.deepcopy(f)` give the same object, as for
  floats. It gets no `copy` method, because Python's numbers have none.
- **An array:** `a.copy()`, `copy.copy(a)` and `copy.deepcopy(a)` all give a new array that is
  independent of `a`. The bounds are shared until one of the two is written to, as for `.lb` and
  `.ub`, so copying takes no time that depends on the size.
- `a.copy()` takes no arguments. numpy's `order` has no meaning here, because arrays are always
  row-major.
- `deepcopy` of a container with the same array twice has the same copy twice.
- Say in the docstring that the first write after a copy copies the bounds.

## Constraints

- The core crate changes only if the binding needs something small, such as a shared check of
  bounds. No new dependency, and no numpy C API.
- No existing result or error changes, except that what failed with `cannot pickle` now works.
- Creating and calculating with flints is not slower: `flint(0.1)`, `a + b` for two flints, and `a[0] = 1`
  are at most 5% slower than on `dev`. If noise makes this hard to decide, say so with
  numbers.
- `unsafe` only if there is no other way, with a comment that says why it is safe.
- Don't reformat existing core files in bulk. New code is fmt-clean and clippy-clean.
- **Out of scope:** `np.save` and other file formats, `np.copy(a)`, subclasses, `serde` for the Rust
  types, `__getstate__` or `__setstate__` as public methods, and pickling `_Bounds`. The numpy
  arrays that `.lb` and `.ub` give can already be pickled by numpy, and that must stay so.
- Stop as `blocked` if two rules here contradict each other in a way that matters.

## Definition of done

**Tests**

- [ ] Pickling with every protocol from 0 to the newest: random shapes with 0 to 8 dimensions, also
      with length 0, and flints. Bounds bit for bit, with -0, infinity, the smallest and
      largest floats, and NaN. For protocol 0, which writes floats as text, a flint's NaN needs only
      to stay NaN.
- [ ] Containers: lists, dicts, objects and dataclasses with flints and arrays, and one array
      referred to twice, which stays one array.
- [ ] Protocol 5 with `buffer_callback`: two buffers, nothing large in the pickle itself, and loading
      from read-only and from writable buffers, which are changed afterwards.
- [ ] Another process: `multiprocessing` with the `spawn` method sends arrays and flints there and
      back.
- [ ] Stored pickles of flints and arrays, one for each protocol, written in the test file as bytes. They
      load, and what is loaded has the expected bits. Protocols 2 to 5 at least also contain no
      `numpy` and no `_jef_flint`.
- [ ] Damaged data, each with its kind of error: a wrong format number, shapes with negative,
      huge, non-integer or too many lengths, too few or too many bytes, bounds that are no
      interval, and wrong types. Also random changes to the bytes of a pickle's bounds.
- [ ] Copies: independent in both directions, for every way to write (`a[0] = 1`, masks, integer
      arrays), exported `.lb` keeps its values, `copy(f) is f`, and `deepcopy` with the same array twice.
- [ ] Threads: one writes while others copy and pickle, and every result has bounds that belong
      together.
- [ ] `flint.from_bounds`: every accepted type, every refused value and type, and -0.

**Checks**

- [ ] Pickles made with numpy 2 load with numpy 1.23.2 and the other way round, and between Python
      3.11 and 3.14, for protocols 4 and 5.
- [ ] Break the code on purpose in several places, such as swapped bounds, a missing check of the
      size, or a copy that isn't independent: the tests notice each one, or the summary says why it
      makes no difference.
- [ ] Speed for a `(1000, 1000)` array: pickling, loading, and `a.copy()`, next to the same for a numpy
      array of 16 MB. The trial gave about 10 ms and 20 ms. Also `a.copy()` for 10 elements.
- [ ] Speed of what exists against `dev`, as above.
- [ ] `cargo test --workspace` and `uv run pytest` pass.
- [ ] The built wheel passes the Python tests with numpy 1.23.2, 2.0 and the newest, as
      `AGENTS.md` describes.
- [ ] `cargo clippy --workspace` has at most the 6 baseline warnings, and
      `cargo fmt --check -p jef-flint-py` is clean.

**Documents**

- [ ] `notes/decisions.md`: 23, what a pickle contains, why no numpy objects, and the promise.
- [ ] `notes/nd-arrays.md`: the format in detail, enough to read it without this code, and how copies
      share the bounds.
- [ ] `README.md` (short examples of pickling, copying and `flint.from_bounds`), docstrings,
      `backlog.md`, `changelog.md`, and `AGENTS.md` (status, next step, layout, test counts). In
      `backlog.md` under "Before a release": from then on the pickle format is fixed.

**End of the run**

- [ ] Summary in `notes/unsupervised-<date>-pickle-copy.md` and this goal as
      `notes/goal-<date>-pickle-copy.md`, both committed.
- [ ] Branch pushed, and a PR to `dev` opened but not merged.
- [ ] Exactly one `notify-jef`, with the PR's URL in the subject.
