# Decisions

What jef-flint started from. All were decided by jef on 2026-12-25, in
control's `brief-2026-12-25-new-repo.md`. Don't reopen them without jef.

1. **A new package, not numpy-flint 2.0.** `jef-flint` on PyPI and crates.io,
   imported as `jef_flint`. Its array type is not a drop-in replacement for a
   numpy dtype, and an API change that large justifies a new project.
2. **Its own repo,** `jefwagner/jef-flint`, with flint-simd's history.
3. **A pure-Rust core crate plus a thin maturin binding crate.** The interval
   logic lives in the core; the binding only translates.
4. **Nightly only** until `portable_simd` is stable. No stable fallback.
5. **The first binding stops at the scalar.** It proves the path from Rust to
   Python on the smallest useful type. Arrays and numpy conversion get their
   own design session in control.
6. **flint's `rust/` is deleted afterwards,** in flint, once the first binding
   is done. Until then that copy is frozen: change the crate only here.
7. **A public, MIT-licensed project,** like flint, with `main` for releases
   and `dev` for work arriving by PR, both protected. All three modes of work
   are allowed; the unsupervised base branch is `dev`.
8. **Container:** pi and Claude, with the `rust` and `gh` extras and flint's
   `Dockerfile.local` (the pinned nightly, uv Pythons 3.11–3.14).
9. **Python 3.11 or later,** from one abi3 build (`abi3-py311`).
10. **Layout:** `crates/jef-flint/` (the core), `crates/jef-flint-py/` (the
    binding), `python/jef_flint/` (the Python package).
11. **History:** the repo starts from flint-simd's own commits, hashes
    unchanged, plus one commit holding flint's `rust/` as it was. The few
    commits that touched `rust/` inside flint stay in flint.

Decided by jef later:

12. **Infinity means "too big for a float"** (2026-12-26). A stored infinity
    can't be told apart from an overflow, so `flint(inf)` is `[max, inf]`.
13. **Any divisor containing zero gives `[-inf, inf]`** (2026-12-26), even if
    zero is only one of its bounds. Simple is preferred; the tighter one-sided
    range replaces it only if a benchmark shows it is as fast. **Replaced by
    decision 16.**
14. **`[-inf, inf] * 0` is `[-inf, inf]`** (2026-12-26). In general, a product
    that comes out NaN without a NaN operand gives `[-inf, inf]`. The IEEE
    1788 drafts give `[0, 0]`, but here `[-inf, inf]` can also come from
    `1/0`, where no true answer exists. The wide result contains 0, so it is
    safe in both cases. `flint(inf) * 0` is still ±5e-324.
15. **Powers use every pair that exists** (2026-12-26). Base and exponent are
    cut together to the pairs with a real answer, so `flint(-2) ** 2.0` is 4 and
    `[-1, 4] ** 0.5` is `[0, 2]`. A wide exponent may give a wide answer:
    `flint(-2) ** [2, 3]` is `[-8, 4]`. `flint(0) ** -1` is `[-inf, inf]`, like
    `1/flint(0)`, but `[0, 4] ** -1` stays `[1/4, inf]`, because only 0 itself
    is invalid there. Details: `notes/elementary-functions.md`. Decision 16
    extends this to every negative power of exactly 0.
16. **One rule for division, `log` and powers** (2026-12-26). Cut the inputs to the
    valid pairs, and give the interval around their answers: `1 / [0, 4]` is
    `[1/4, inf]`, `flint(0) / b` is 0 if `b` contains any nonzero value, and
    `log(2, 0.0)` is just below 0. Without a valid pair, an input that reaches the
    edge of the domain gives `[-inf, inf]`, as in `1/0`, `0/0`, `0**-2` and
    `log(2, 0)`; one entirely outside gives NaN. This keeps the laws of arithmetic
    true with `==`. jef accepted that division may be slower for it. Details:
    `notes/arithmetic.md`.
17. **`bool(a)` of a flint is `a != 0`** (2026-12-27), as for ints and floats. So it is
    `False` if the interval contains 0, also for `[-inf, inf]`: `False` says "could be
    0", and "no information" could be. Then `if b: a / b` never divides by something
    that could be 0. Rejected: `True` if any value isn't 0, which misses almost every
    computed 0, and `False` only for narrow intervals, which needs an arbitrary limit.
    A `flint_array` has no truth value, not even with one element.
18. **Arrays broadcast by numpy's rule** (2026-12-27), in operators, comparisons,
    functions of two arguments and assignment. What stays different from numpy: `a += b`
    makes a new array, so `a` gets the bigger shape where numpy raises an error, and
    lists are no operands. `from_bounds` needs equal shapes, because a mismatch there is
    likely a mistake. Details: `notes/nd-arrays.md`.
19. **`sum` tracks its rounding errors** (2026-12-27). It calculates what each addition
    lost, adds that up rounded outward, and rounds the result once. So it contains the
    exact sum and stays a few ULP wide, where a million `+` give a million ULP. Rejected:
    adding in pairs, which is faster but gets wide when the numbers cancel. `f32` is
    added up in `f64`. Why it works, and where it stops: `notes/summation.md`.
20. **The other reductions** (2026-12-27). `mean` is `sum / n`, and `prod` uses the normal
    multiplication. `min` is `[smallest lb, smallest ub]`, the interval of the true
    minimum, which needn't be one of the elements. For no elements `sum` is 0, `prod` 1
    and `mean` `[-inf, inf]`, like 0/0 in decision 16, while `min` and `max` raise.
    Python has them as methods only: `from jef_flint import *` must not replace `sum`,
    `min` and `max`. `np.sum(a)` works, because numpy calls the method.
21. **numpy applies its own indexing rules** (2026-12-27). Masks, integer arrays, lists and
    `None` are handed to numpy, instead of writing its rules a second time. Different from
    numpy: results are always copies, have at most 8 dimensions, and a single bool is
    refused, because with a flint `x`, `a[x > 0]` would add an axis by accident. Rust has
    only `select` along one axis and `select_mask`, and writing to those. The crate `ndarray`
    was considered for it and rejected: it has neither index arrays nor masks, stores one
    block of elements where flints need two, and brings five crates. Converting to and
    from it could still be an optional feature one day. Details: `notes/nd-arrays.md`.
22. **`dot` and `@` track the errors of products too** (2026-12-27), with a fused multiply-add
    (FMA). So a dot product is as narrow as a sum. The code asks the processor for an FMA
    when it runs, and gives the same bits without one, about 6 times as slowly. Rejected:
    Dekker's splitting, which is slower than the processor's FMA and overflows for large
    numbers, and products by midpoint and radius with numpy's fast `@`, which give wider
    intervals. jef accepted that large matrices are far slower than numpy's. `a.dot(b)` is
    `@` for at most two dimensions and refuses more, because numpy's `dot` combines the
    axes of stacks differently. Details: `notes/summation.md`.
23. **A pickle holds the raw bounds, and no numpy objects** (2026-12-27). An array is a format
    number, its shape, and the bytes of both bounds in little-endian order. numpy arrays in the
    pickle would need less code, but numpy 1.23 can't load those that numpy 2 made. Loading
    checks everything, so damaged data never makes a broken array. From the first release on,
    pickles keep loading in all later versions. `flint.from_bounds` is public, and refuses
    an integer that a float can't hold, because rounding would move the bound. Details:
    `notes/nd-arrays.md`.
24. **Both packages are released on the same day** (2026-12-28), the crate on crates.io first and the
    Python package on PyPI right after it. Names there are first come, first served, so this way
    `jef-flint` belongs to the project on both. That the crate needs nightly Rust is said in its README,
    and is no reason to wait. `cumsum`, `std` and `var` come after 0.1.0. The steps are in
    `notes/releasing.md`.
25. **A tag publishes to PyPI, and a run by hand to TestPyPI** (2026-12-28), both only from `main` and without a
    token. jef wanted the workflow to be called `release.yml`, as in the other repos. PyPI waits for jef's
    approval, because the token in the agent container can push tags. Trial versions get a number,
    because a file name can be used only once, also on TestPyPI. The logic is in `ci/` and not in the workflows, because agents
    can't push those. Windows on ARM is left out for now. Details: `notes/ci.md`.
26. **The documentation is a Sphinx site like jef-scad's** (2026-12-28): the furo theme, pages in Markdown, and
    examples that the tests run. It is on GitHub Pages, and published only from `main`, so it always describes
    released code. The reference uses `autodoc`, because the docstrings are in the compiled module. The README is short
    and links to the site, because PyPI keeps it for ever with each version. The Rust docs are on docs.rs.
27. **A list or tuple can be an operand,** on either side of every operator, in an assignment and in `dot` (2026-12-28).
    It is read as by `from_list`, so ints stay exact. Before, `a == [1, 2]` was silently `False`, and `x += a` appended the
    flints to a list `x`. Single flints take lists too, as they take numpy arrays. So `f in x` can raise `ValueError` if it
    meets a list in `x`. A list that can't become an array is an error, also for `==`, as a numpy array of strings is.
    numpy gives `False` for each element there, which would hide mistakes. Other types, such as `None` and strings, are still
    just not equal.
