# Saving and copying

## Pickle

Flints and arrays can be pickled. Every bound comes back exactly:

```{example}
:output:
import pickle

from jef_flint import flint_array

a = flint_array.from_list([0.1, 0.2, 0.3])
b = pickle.loads(pickle.dumps(a))
print((a.lb == b.lb).all(), (a.ub == b.ub).all())
```

Pickles made by any version from 0.1.0 on will load in all later ones. They also work between numpy 1 and 2. As with every
pickle, only load data that you trust.

Because of this, flints can go to other processes with `multiprocessing` and similar tools.

## Files for other programs

Save the bounds as two numpy arrays:

```{example}
:output:
import numpy as np

np.savez("a.npz", lb=a.lb, ub=a.ub)

with np.load("a.npz") as file:
    c = flint_array.from_bounds(file["lb"], file["ub"])
print((c.lb == a.lb).all())
```

`from_bounds` doesn't widen them again.

## Copies

`a.copy()` and the `copy` module give an independent array:

```{example}
:output:
c = a.copy()
c[0] = 5
print(a[0], c[0])
```

A copy takes no time, whatever the size. Both share the bounds until one of them is changed, and that first change
copies them.
