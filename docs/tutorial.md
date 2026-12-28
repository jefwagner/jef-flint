# Tutorial: points between two triangles

Programs that work with meshes often ask which triangle a point is in. It sounds easy, but for points
on an edge the usual test fails. You will see why, and repair it with flints. You need to know a little
numpy.

## A test that loses points

A point is inside a triangle if it is on the same side of all three edges. `side` is positive to the left
of the line from `a` to `b`, negative to the right, and 0 on the line:

```{example}
import numpy as np

def side(a, b, p):
    return (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])

def inside(triangle, p):
    a, b, c = triangle
    return (side(a, b, p) >= 0) & (side(b, c, p) >= 0) & (side(c, a, p) >= 0)
```

The `>=` counts the edges as inside. Now take two triangles that share the edge from P to Q, and 11
points on that edge:

```{example}
P, Q = np.array([0.1, 0.2]), np.array([1.3, 0.8])
R, S = np.array([0.3, 1.1]), np.array([1.1, 0.1])
upper, lower = (P, Q, R), (Q, P, S)

steps = np.arange(1, 12) / 12
points = P + steps[:, None] * (Q - P)
```

Every one of these points should be in both triangles:

```{example}
:output:
found = inside(upper, points) | inside(lower, points)
print(found)
print("in neither triangle:", (~found).sum())
```

Almost half of them are in neither. A program that looks up a value there finds nothing, or a picture gets a hole.

## What went wrong

On the edge, `side` should be 0:

```{example}
:output:
print(side(P, Q, points)[:4])
```

These numbers are only rounding errors, but the test has to choose a side for each. For the other triangle the
errors come out differently, and so some points are outside of both.

The common repair is a small tolerance, such as `side(...) >= -1e-12`. But which number is right? That depends on the size of the
coordinates and on every step of the calculation.

## The same test with flints

A flint carries its own error bound, so there is nothing to choose. Turn the numbers into flints. The two
functions stay as they are:

```{example}
:output:
from jef_flint import flint_array

def flints(triangle):
    return [flint_array.from_numpy(corner) for corner in triangle]

p = flint_array.from_numpy(points)
print(inside(flints(upper), p))
print(inside(flints(lower), p))
```

All points are in both triangles. The reason is what `>= 0` means for a flint: *greater, or could be equal*.
Look at one value of `side`:

```{example}
:output:
a, b, _ = flints(upper)
s = side(a, b, p)[0]
print(s.lb, s.ub)
print(s == 0)
```

The interval contains 0, so the point could be on the line.

## Certain, or only possible

The opposite question is just as useful: which points are *certainly* inside? For that use `>`:

```{example}
:output:
def certainly_inside(triangle, p):
    a, b, c = triangle
    return (side(a, b, p) > 0) & (side(b, c, p) > 0) & (side(c, a, p) > 0)

middle = flint_array.from_numpy(np.array([[0.5, 0.7]]))
print(certainly_inside(flints(upper), middle))
print(certainly_inside(flints(upper), p).any())
```

The point in the middle certainly is. None of those on the edge are. So every point is in one of three
groups: certainly inside, certainly outside, or too close to tell.

## Far from the origin

Map coordinates are often large. Move everything by 500 km and 4000 km, in meters, and the rounding errors grow. How
many of the 11 points are still found in both triangles?

```{example}
:output:
far = np.array([500_000.0, 4_000_000.0])

def inside_with_tolerance(triangle, p):
    a, b, c = triangle
    return (side(a, b, p) >= -1e-12) & (side(b, c, p) >= -1e-12) & (side(c, a, p) >= -1e-12)

both = inside_with_tolerance(upper, points) & inside_with_tolerance(lower, points)
print("tolerance, near the origin:", both.sum())

upper_far = [corner + far for corner in upper]
lower_far = [corner + far for corner in lower]
points_far = points + far

both = inside_with_tolerance(upper_far, points_far) & inside_with_tolerance(lower_far, points_far)
print("tolerance, far away:", both.sum())

p = flint_array.from_numpy(points_far)
both = inside(flints(upper_far), p) & inside(flints(lower_far), p)
print("flints, far away:", both.sum())
```

The tolerance that worked near the origin is too small here. The flints became wider by themselves, because the
numbers they started from are less accurate.

## What you learned

- Rounding errors are small, but a comparison turns them into a wrong answer.
- `flint_array.from_numpy` is often the only change, and the formulas stay.
- `==`, `>=` and `<=` include "could be equal". `<`, `>` and `!=` are certain.

Next, [Comparing](guides/comparing.md) explains the comparisons, and [Making flints](guides/making.md) says
which numbers are exact.
