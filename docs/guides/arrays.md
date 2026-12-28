# Arrays

A `flint_array` has any number of axes up to 8. [Making flints](making.md#arrays) says how to get one.

## Arithmetic

`+ - * / **`, the comparisons and `abs` work element by element, with flints, numbers, other flint arrays and numpy
arrays. Different shapes are combined by numpy's rules: here the second array is added to each row.

```{example}
:output:
import numpy as np

from jef_flint import flint, flint_array

a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
print(a + np.array([10, 20, 30]))
print(a / 2 == a * 0.5)
```

A comparison gives a numpy array of bools.

A list has to become an array first, with `flint_array.from_list`. `a + [1, 2, 3]` raises `TypeError`, and
`a == [1, 2, 3]` is just `False`, as Python does for types that don't fit together.

## Bounds as numpy arrays

```{example}
:output:
print(a.lb)
print((a.ub - a.lb).max())
```

`lb` and `ub` don't copy the data. They are read-only, and keep their values if `a` changes later.

## Indexing

Integers, slices, `...`, `None`, integer arrays, lists and masks work as in numpy:

```{example}
:output:
print(a[0, 1])
print(a[:, ::2])
print(a[[1, 0]])
print(a[:, None].shape)
```

Every result is a **copy**, also of a slice. Assign to the array itself to change it:

```{example}
:output:
row = a[0]
row[0] = 100      # changes only row
a[1, :] = 0       # changes a
print(a)
```

If an index has a place twice, as in `a[[0, 0]] += 1`, it changes only once, as in numpy.

## Masks

A mask selects by what is *certain* or *possible*, as [Comparing](comparing.md) explains:

```{example}
:output:
x = flint_array.from_list([0.1, 0.2, 0.3]) * 3 - flint_array.from_list([0.3, 0.7, 0.8])
print(x[x > 0])
print(x[x == 0])
```

`x > 0` takes the elements that are certainly positive. `x == 0` takes those that could be 0. Each element is in exactly one
of `x < 0`, `x == 0` and `x > 0`, except NaN, which is in none. So `x[x <= 0]` has all that `x[x > 0]` leaves out, apart
from NaN.

A single bool is not an index, although numpy accepts it. With a flint `f`, `a[f > 0]` is most likely a mistake:

```{example}
:raises: IndexError
f = flint(1)
a[f > 0]
```

## Shape

```{example}
:output:
b = flint_array.from_list([1, 2, 3, 4, 5, 6]).reshape(2, -1)
print(b)
print(b.T.shape, b.ndim, b.size, len(b))
```

`reshape` and `T` give copies too.

## `a += b` can grow

`a += b` makes a new array and calls it `a`. If `b` has more axes, `a` gets them too, where numpy raises an error:

```{example}
:output:
c = flint_array.from_list([1, 2])
c += np.zeros((3, 2))
print(c.shape)
```
