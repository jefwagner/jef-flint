# jef-flint

jef-flint has numbers that know how far rounding may have moved them. Such a number is a *rounded
floating-point interval*, or **flint**. It holds a lower and an upper bound, and the exact result lies
between them. Two flints are equal if they could be the same number, so comparing works again:

```{example}
:output:
from jef_flint import flint

print(0.2 * 3 == 0.6)
print(flint(0.2) * 3 == flint(0.6))
```

There are single flints and arrays of flints that work with numpy. Both are written in Rust.

**Status:** beta. The interface may still change before version 1.0.

## Install

With Python 3.11 or later, on Linux, macOS or Windows:

```sh
pip install jef-flint
```

This also installs numpy, if you don't have it. Versions from 1.23.2 on work, including numpy 2.

If there is no wheel for your platform, pip builds the package from source. For that you need
[rustup](https://rustup.rs), which then installs the nightly Rust that the package asks for.

## Quickstart

Make an array of flints from a numpy array, and calculate as usual:

```{example}
:output:
import numpy as np

from jef_flint import flint_array

prices = flint_array.from_numpy(np.array([0.1, 0.2, 0.3]))
total = prices.sum()

print(total)
print(total == 0.6)
print(total.lb, total.ub)
```

A flint prints as one short number from its interval. `lb` and `ub` are the bounds.

The functions have the names of Python's `math`, and take flints, numbers, arrays and lists:

```{example}
:output:
import math

import jef_flint

print(math.sin(math.pi) == 0)
print(jef_flint.sin(math.pi) == 0)
```

## Where next

- New here? The [tutorial](tutorial.md) finds points that floats lose between two triangles.
- Looking something up? The [guides](guides/index.md) are short, one for each subject.
- You know numpy, or used numpy-flint? See [Coming from numpy](from-numpy.md) or
  [Coming from numpy-flint](from-numpy-flint.md).
- [Limits](limits.md) says what is guaranteed, how fast it is, and what is missing.
- The [reference](reference/index.md) lists every function.

The intervals are also a Rust crate with the same name. Its documentation is on
[docs.rs](https://docs.rs/jef-flint).

```{toctree}
:hidden:

tutorial
guides/index
from-numpy
from-numpy-flint
limits
reference/index
```
