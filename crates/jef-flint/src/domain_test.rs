//! Tests of the rule that division, `log` and powers share: the result is the
//! interval around the answers for all valid pairs of numbers. If there are none,
//! but an input reaches the edge of the domain, it is `[-inf, inf]`.
//!
//! `math_survey.rs` tests powers in the same way.

macro_rules! domain_tests {
    ($name:ident, $T:ident, $Wide:ident, $ln:path) => {
        mod $name {
            use crate::{Flint, FlintArray, FlintVec, FlintView};

            const INF: $T = $T::INFINITY;
            const MAX: $T = $T::MAX;
            /// How far a bound of a `log` can be from an exact 0. The logs of 1 and
            /// of the base are rounded before the division, and the second can be as
            /// small as epsilon.
            const LOG_OF_ONE: $T = 4.0 * $T::MIN_POSITIVE;
            const EVERYTHING: Range = (-INF, INF);

            type Range = ($T, $T);

            /// xorshift64, so that every run uses the same numbers.
            struct Rng(u64);

            impl Rng {
                fn bits(&mut self) -> u64 {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 7;
                    self.0 ^= self.0 << 17;
                    self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
                }

                fn unit(&mut self) -> $T {
                    (self.bits() >> 11) as $T / (1u64 << 53) as $T
                }

                fn bound(&mut self) -> $T {
                    const SPECIAL: [$T; 16] = [
                        0.0,
                        0.0,
                        -0.0,
                        1.0,
                        1.0,
                        -1.0,
                        0.5,
                        2.0,
                        1.0 + $T::EPSILON,
                        1.0 - $T::EPSILON,
                        MAX,
                        INF,
                        -INF,
                        $T::MIN_POSITIVE,
                        $T::from_bits(1),
                        -$T::from_bits(1),
                    ];
                    match self.bits() % 4 {
                        0 | 1 => SPECIAL[(self.bits() % 16) as usize],
                        2 => (self.unit() - 0.5) * 8.0,
                        _ => (self.unit() * 60.0 - 30.0).exp2(),
                    }
                }

                /// An interval that could be a flint.
                fn interval(&mut self) -> Flint<$T> {
                    let a = self.bound();
                    let b = if self.bits() % 4 == 0 {
                        a
                    } else {
                        self.bound()
                    };
                    flint((a.min(b).min(MAX), a.max(b).max(-MAX)))
                }

                /// A part of `x`.
                fn part(&mut self, x: Flint<$T>) -> Flint<$T> {
                    let mut end = |end: $T| match self.bits() % 4 {
                        0 => end,
                        1 if x.lb <= 0.0 && x.ub >= 0.0 => 0.0,
                        2 if x.lb <= 1.0 && x.ub >= 1.0 => 1.0,
                        _ if x.lb.is_infinite() || x.ub.is_infinite() => end,
                        _ => {
                            (x.lb + (x.ub / 2.0 - x.lb / 2.0) * self.unit() * 2.0).clamp(x.lb, x.ub)
                        }
                    };
                    let (a, b) = (end(x.lb), end(x.ub));
                    flint((a.min(b).min(MAX), a.max(b).max(-MAX)))
                }
            }

            fn flint((lb, ub): Range) -> Flint<$T> {
                Flint { lb, ub }
            }

            /// What `flint()` makes of a float in Python.
            fn float(x: $T) -> Range {
                (x.next_down(), x.next_up())
            }

            fn int(x: $T) -> Range {
                (x, x)
            }

            /// How many floats `f` reaches beyond `[lo, hi]`, at the worst end.
            /// Negative if it misses a part.
            fn excess(f: Flint<$T>, (lo, hi): Range) -> i64 {
                let position = |x: $T| {
                    let bits = (x.abs() + 0.0).to_bits() as i64;
                    if x < 0.0 { -bits } else { bits }
                };
                let (below, above) = (position(lo) - position(f.lb), position(f.ub) - position(hi));
                if below.min(above) < 0 {
                    -1
                } else {
                    below.max(above)
                }
            }

            fn hull(values: &[$T]) -> Option<Range> {
                let mut values = values.iter().copied().filter(|v| !v.is_nan());
                let first = values.next()?;
                Some(values.fold((first, first), |(lo, hi), v| (lo.min(v), hi.max(v))))
            }

            // ---- The definitions ----

            /// The range of `a / b`: over the negative and the positive part of `b`.
            fn quotients(a: Flint<$T>, b: Flint<$T>) -> Range {
                let mut values = Vec::new();
                for (sign, near, far) in [(1.0, b.lb, b.ub), (-1.0, -b.ub, -b.lb)] {
                    if far <= 0.0 {
                        continue;
                    }
                    for x in [a.lb, a.ub] {
                        // at the end near 0, a limit, except for x = 0
                        values.push(match near > 0.0 {
                            true => sign * (x / near),
                            false if x == 0.0 => 0.0,
                            false => sign * x.signum() * INF,
                        });
                        values.push(sign * (x / far));
                    }
                }
                hull(&values).unwrap_or((-INF, INF))
            }

            /// The range of `log(x, base)`: over the bases below and above 1. `None`
            /// if an input is outside the domain.
            fn logs(x: Flint<$T>, base: Flint<$T>) -> Option<Range> {
                if x.ub < 0.0 || base.ub < 0.0 {
                    return None;
                }
                let ln = |x: $T| $ln(x.max(0.0) as $Wide);
                let mut values = Vec::new();
                let below = (base.lb.max(0.0), base.ub.min(1.0));
                let above = (base.lb.max(1.0), base.ub);
                for (sign, (first, last)) in [(-1.0, below), (1.0, above)] {
                    let has_valid = first < last || (first == last && first != 0.0 && first != 1.0);
                    if !has_valid {
                        continue;
                    }
                    for p in [x.lb.max(0.0), x.ub] {
                        for q in [first, last] {
                            let is_limit = q == 0.0 || q == INF;
                            let is_large = p == 0.0 || p == INF;
                            if p == 1.0 {
                                values.push(0.0);
                            } else if q == 1.0 || (is_limit && is_large) {
                                values.push(sign * ln(p).signum() as $T * INF);
                                // numbers near p, if there are any, with a base
                                // that is much nearer to its limit
                                if is_limit && x.lb.max(0.0) < x.ub {
                                    values.push(0.0);
                                }
                            } else {
                                values.push((ln(p) / ln(q)) as $T);
                            }
                        }
                    }
                }
                Some(hull(&values).unwrap_or((-INF, INF)))
            }

            /// `z`, with a bound close to an exact 0 moved there.
            fn snap(z: Flint<$T>, (lo, hi): Range) -> Flint<$T> {
                let near = |bound: $T, exact: $T| {
                    if exact == 0.0 && bound.abs() <= LOG_OF_ONE {
                        0.0
                    } else {
                        bound
                    }
                };
                flint((near(z.lb, lo), near(z.ub, hi)))
            }

            #[test]
            fn test_division_follows_its_definition() {
                let mut rng = Rng(21);
                for _ in 0..200_000 {
                    let (a, b) = (rng.interval(), rng.interval());
                    let (z, e) = (a / b, quotients(a, b));
                    assert!(
                        (0..=2).contains(&excess(z, e)),
                        "{a:?} / {b:?} = {z:?}, about {e:?}"
                    );
                }
            }

            #[test]
            fn test_log_follows_its_definition() {
                let (mut rng, mut nans) = (Rng(22), 0);
                for _ in 0..200_000 {
                    let (x, b) = (rng.interval(), rng.interval());
                    let z = x.log(b);
                    let Some(e) = logs(x, b) else {
                        assert!(z.is_nan(), "log({x:?}, {b:?}) = {z:?}, should be NaN");
                        nans += 1;
                        continue;
                    };
                    let steps = excess(z, e);
                    // the log of exactly 0 is only bounded by the largest float
                    let is_loose = x.ub == 0.0 && steps > 0;
                    let is_right = (0..=8).contains(&excess(snap(z, e), e)) || is_loose;
                    let is_right = is_right && steps >= 0;
                    assert!(is_right, "log({x:?}, {b:?}) = {z:?}, about {e:?}");
                }
                assert!(nans > 10_000);
            }

            #[test]
            fn test_narrower_inputs_give_narrower_results() {
                let mut rng = Rng(23);
                for _ in 0..200_000 {
                    let (a, b) = (rng.interval(), rng.interval());
                    let (p, q) = (rng.part(a), rng.part(b));
                    let is_inside = |z: Flint<$T>, all: Flint<$T>| all.lb <= z.lb && z.ub <= all.ub;
                    let is_exactly = |x: $T| q.lb == x && q.ub == x;
                    if !is_exactly(0.0) {
                        let (z, all) = (p / q, a / b);
                        assert!(
                            is_inside(z, all),
                            "{a:?} / {b:?} = {all:?}, {p:?} / {q:?} = {z:?}"
                        );
                    }
                    let (z, all) = (p.log(q), a.log(b));
                    let has_no_base = q.ub <= 0.0 || is_exactly(1.0);
                    // see `test_log_follows_its_definition`
                    let is_zero = p.ub == 0.0;
                    if !z.is_nan() && !has_no_base && !is_zero {
                        let slack = |bound: $T| {
                            if bound.abs() <= LOG_OF_ONE {
                                LOG_OF_ONE
                            } else {
                                0.0
                            }
                        };
                        let all = flint((all.lb - slack(all.lb), all.ub + slack(all.ub)));
                        assert!(
                            is_inside(z, all),
                            "log({a:?}, {b:?}) = {all:?}, log({p:?}, {q:?}) = {z:?}"
                        );
                    }
                }
            }

            #[test]
            fn test_arrays_divide_like_scalars() {
                let mut rng = Rng(24);
                let same = |x: $T, y: $T| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
                let nan = flint(($T::NAN, $T::NAN));
                for round in 0..3_000 {
                    // 8 elements go through SIMD, and 5 don't
                    let mut a: [Flint<$T>; 13] = std::array::from_fn(|_| rng.interval());
                    let mut b: [Flint<$T>; 13] = std::array::from_fn(|_| rng.interval());
                    (a[round % 13], b[round * 5 % 13]) = (nan, nan);
                    let lb = |x: [Flint<$T>; 13]| x.map(|x| x.lb);
                    let ub = |x: [Flint<$T>; 13]| x.map(|x| x.ub);
                    let (fa, fb) = (
                        FlintArray {
                            lb: lb(a),
                            ub: ub(a),
                        },
                        FlintArray {
                            lb: lb(b),
                            ub: ub(b),
                        },
                    );
                    let (la, ua, bl, bu) = (lb(a), ub(a), lb(b), ub(b));
                    let view = FlintView { lb: &la, ub: &ua } / FlintView { lb: &bl, ub: &bu };
                    let vec = |lb: [$T; 13], ub: [$T; 13]| FlintVec {
                        lb: lb.to_vec(),
                        ub: ub.to_vec(),
                    };
                    let (fixed, heap) = (fa / fb, vec(la, ua) / vec(bl, bu));
                    let (by_scalar, of_scalar) = (vec(la, ua) / b[0], a[1] / vec(bl, bu));
                    for i in 0..13 {
                        let check = |z: Flint<$T>, lb: $T, ub: $T| {
                            assert!(
                                same(z.lb, lb) && same(z.ub, ub),
                                "{z:?}, array [{lb:e}, {ub:e}]"
                            );
                        };
                        let z = a[i] / b[i];
                        check(z, fixed.lb[i], fixed.ub[i]);
                        check(z, heap.lb[i], heap.ub[i]);
                        check(z, view.lb[i], view.ub[i]);
                        check(a[i] / b[0], by_scalar.lb[i], by_scalar.ub[i]);
                        check(a[1] / b[i], of_scalar.lb[i], of_scalar.ub[i]);
                    }
                }
            }

            // ---- The table of the goal ----

            fn check(text: &str, z: Flint<$T>, range: Range, limit: i64) {
                assert!(
                    (0..=limit).contains(&excess(z, range)),
                    "{text} = {z:?}, about {range:?}"
                );
            }

            #[test]
            fn test_division_at_zero() {
                let cases = [
                    (int(1.0), (0.0, 4.0), (0.25, INF)),
                    (int(1.0), (-2.0, 0.0), (-INF, -0.5)),
                    (int(1.0), (-2.0, -0.0), (-INF, -0.5)),
                    (int(1.0), (-0.0, 4.0), (0.25, INF)),
                    ((-3.0, -2.0), (0.0, 4.0), (-INF, -0.5)),
                    ((0.0, 2.0), (0.0, 4.0), (0.0, INF)),
                    ((-1.0, 2.0), (0.0, 4.0), EVERYTHING),
                    (int(1.0), (-1.0, 4.0), EVERYTHING),
                    (int(1.0), int(0.0), EVERYTHING),
                    (int(1.0), float(0.0), EVERYTHING),
                    (int(0.0), int(0.0), EVERYTHING),
                    (int(0.0), int(-0.0), EVERYTHING),
                    (int(0.0), (0.0, 4.0), (0.0, 0.0)),
                    (int(0.0), (-1.0, 4.0), (0.0, 0.0)),
                    (int(0.0), float(0.0), (0.0, 0.0)),
                    (float(0.0), int(0.0), EVERYTHING),
                ];
                for (a, b, expected) in cases {
                    check(&format!("{a:?} / {b:?}"), flint(a) / flint(b), expected, 2);
                }
            }

            #[test]
            fn test_log_with_a_base_at_zero_or_one() {
                let two = int(2.0);
                let tiny = ($ln(2.0) / $ln($T::from_bits(1) as $Wide)) as $T;
                let cases = [
                    (two, float(0.0), (tiny, 0.0)),
                    (two, (0.0, 0.5), (-1.0, 0.0)),
                    (two, (-1.0, 0.5), (-1.0, 0.0)),
                    (two, (0.0, 1.0), (-INF, 0.0)),
                    (two, (0.0, 4.0), EVERYTHING),
                    (two, int(0.0), EVERYTHING),
                    (two, (-2.0, 0.0), EVERYTHING),
                    (two, (1.0, 4.0), (0.5, INF)),
                    (two, (0.5, 1.0), (-INF, -1.0)),
                    (two, int(1.0), EVERYTHING),
                    (two, float(1.0), EVERYTHING),
                    (int(1.0), int(1.0), EVERYTHING),
                    (int(1.0), (0.5, 4.0), (0.0, 0.0)),
                    (int(1.0), float(1.0), (0.0, 0.0)),
                    ((1.0, 2.0), (1.0, 4.0), (0.0, INF)),
                    (int(0.0), (0.0, 0.5), (MAX, INF)),
                    ((0.0, 0.25), (0.0, 0.5), (0.0, INF)),
                ];
                for (x, b, expected) in cases {
                    check(
                        &format!("log({x:?}, {b:?})"),
                        flint(x).log(flint(b)),
                        expected,
                        8,
                    );
                }
                assert!(flint(two).log(flint((-2.0, -1.0))).is_nan());
                assert!(flint((-2.0, -1.0)).log(flint((0.0, 0.5))).is_nan());
            }

            // ---- The laws of arithmetic ----

            /// Exact and float zero, intervals that touch or cross 0 and 1, and
            /// numbers that are too large for a float.
            fn numbers() -> Vec<Flint<$T>> {
                let all = [
                    int(0.0),
                    float(0.0),
                    int(1.0),
                    float(1.0),
                    int(-2.0),
                    (0.0, 4.0),
                    (-2.0, 0.0),
                    (-1.0, 1.0),
                    (-1.0, 4.0),
                    (0.0, 1.0),
                    (1.0, 3.0),
                    (2.0, 3.0),
                    (MAX, INF),
                    (-INF, INF),
                ];
                all.into_iter().map(flint).collect()
            }

            /// Check that both sides could be equal.
            fn holds(law: &str, a: Flint<$T>, b: Flint<$T>, inputs: &[Flint<$T>]) {
                assert!(a == b, "{law}: {a:?} and {b:?} for {inputs:?}");
            }

            #[test]
            fn test_laws_of_one_number() {
                let one = Flint::<$T>::from(1);
                let zero = Flint::<$T>::from(0);
                for a in numbers() {
                    holds("a - a", a - a, zero, &[a]);
                    holds("a / a", a / a, one, &[a]);
                    holds("a * (1/a)", a * (one / a), one, &[a]);
                    holds("a^-1", a.powf(-1), one / a, &[a]);
                    holds("a^-2", a.powf(-2), one / a.powf(2), &[a]);
                    holds("a^-2 * a^2", a.powf(-2) * a.powf(2), one, &[a]);
                    holds("sqrt(a^2)", a.powf(2).sqrt(), a.abs(), &[a]);
                    if a.ub < 0.0 {
                        // there is no real answer
                        assert!(a.sqrt().is_nan() && a.ln().is_nan());
                    } else {
                        holds("sqrt(a)^2", a.sqrt().powf(2), a, &[a]);
                        holds("exp(log a)", a.ln().exp(), a, &[a]);
                    }
                }
            }

            #[test]
            fn test_laws_of_two_numbers() {
                let one = Flint::<$T>::from(1);
                for a in numbers() {
                    for b in numbers() {
                        holds("(a / b) * b", (a / b) * b, a, &[a, b]);
                        holds("(a * b) / b", (a * b) / b, a, &[a, b]);
                        holds("a / b", a / b, a * (one / b), &[a, b]);
                        holds("(a + b) - b", (a + b) - b, a, &[a, b]);
                        if a.ub >= 0.0 && b.ub >= 0.0 {
                            holds("log(a, b) * log(b)", a.log(b) * b.ln(), a.ln(), &[a, b]);
                        } else {
                            assert!(a.log(b).is_nan());
                        }
                    }
                }
            }

            #[test]
            fn test_laws_of_three_numbers() {
                for a in numbers() {
                    for b in numbers() {
                        for c in numbers() {
                            let all = [a, b, c];
                            holds("(a + b) + c", (a + b) + c, a + (b + c), &all);
                            holds("(a * b) * c", (a * b) * c, a * (b * c), &all);
                            holds("a * (b + c)", a * (b + c), a * b + a * c, &all);
                            holds("(a + b) / c", (a + b) / c, a / c + b / c, &all);
                            holds("(a * c) / (b * c)", (a * c) / (b * c), a / b, &all);
                        }
                    }
                }
            }
        }
    };
}

domain_tests!(double, f64, f64, core_math::log);
domain_tests!(single, f32, f64, core_math::log);
