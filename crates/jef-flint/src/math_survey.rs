//! Survey of the elementary functions: does the result contain the exact
//! answer, and is it no wider than it has to be?
//!
//! The reference is CORE-MATH, whose results are correctly rounded. The normal
//! tests run a small, seeded part. The full survey is in the ignored tests;
//! `notes/elementary-functions.md` says how to run it.

/// xorshift64, so that every run uses the same numbers.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [-size, size).
    fn within(&mut self, size: f64) -> f64 {
        (2.0 * self.unit() - 1.0) * size
    }

    fn below(&mut self, n: usize) -> usize {
        (self.bits() % n as u64) as usize
    }
}

/// How one result compares with the reference.
#[derive(Default, Clone, Debug)]
struct Tally {
    checked: u64,
    /// Results that do not contain the exact answer.
    misses: u64,
    /// Results with a bound equal to the reference. The exact answer is within
    /// half a ULP of the reference, on either side, so it may be left out.
    unsure: u64,
    /// The first of those, as lines for `survey/check.py`, which decides.
    undecided: Vec<String>,
    /// Results more than 2 ULP wider than needed, on either side.
    wide: u64,
    /// The first few of both, as text.
    examples: Vec<String>,
}

impl Tally {
    fn add(&mut self, missed: bool, wide: bool, example: impl Fn() -> String) {
        self.checked += 1;
        self.misses += missed as u64;
        self.wide += wide as u64;
        if (missed || wide) && self.examples.len() < 3 {
            let kind = if missed { "MISS" } else { "WIDE" };
            self.examples.push(format!("{kind} {}", example()));
        }
    }

    fn add_unsure(&mut self, line: impl Fn() -> String) {
        self.unsure += 1;
        if self.undecided.len() < 20_000 {
            self.undecided.push(line());
        }
    }

    fn join(&mut self, other: Tally) {
        self.checked += other.checked;
        self.misses += other.misses;
        self.wide += other.wide;
        self.unsure += other.unsure;
        self.undecided.extend(other.undecided);
        self.examples.extend(other.examples);
        self.examples.truncate(3);
    }
}

/// Prints all tallies, and fails if any has a miss or a wide result.
///
/// Unsure results fail too, unless `DUMP` names a directory. Then they are
/// written to a file there, whose name ends in the float type, for `check.py`.
fn report(name: &str, float: &str, tallies: Vec<(String, Tally)>) {
    let mut failed = Vec::new();
    let directory = std::env::var("DUMP").ok();
    let mut undecided = String::new();
    for (function, t) in &tallies {
        println!(
            "{function:12} checked {:>11}  misses {:>9}  wide {:>9}  unsure {:>9}",
            t.checked, t.misses, t.wide, t.unsure
        );
        for example in &t.examples {
            println!("             {example}");
        }
        assert!(t.checked > 0, "nothing was checked for {function}");
        let is_written = directory.is_some() && t.unsure == t.undecided.len() as u64;
        if t.misses + t.wide > 0 || (t.unsure > 0 && !is_written) {
            failed.push(function.clone());
        }
        undecided.extend(t.undecided.iter().map(|line| format!("{line}\n")));
    }
    if let Some(directory) = directory {
        std::fs::write(format!("{directory}/unsure-{name}-{float}.txt"), undecided)
            .expect("can't write the unsure results");
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

/// Runs `check` on every processor, each with its own part, and joins the
/// results.
fn in_parallel(check: impl Fn(u64, u64) -> Tally + Sync) -> Tally {
    let parts = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    let mut all = Tally::default();
    std::thread::scope(|scope| {
        let check = &check;
        let threads: Vec<_> = (0..parts)
            .map(|part| scope.spawn(move || check(part, parts)))
            .collect();
        for thread in threads {
            all.join(thread.join().expect("a survey thread panicked"));
        }
    });
    all
}

macro_rules! survey {
    (
        $module:ident, $T:ident, $I:ident,
        // the largest argument for which `near(k * π/2)` is close enough to an
        // extremum to have the value ±1
        $trig_limit:expr,
        unary { $($name:ident = $reference:path;)* }
        binary { $($name2:ident = $reference2:path;)* }
    ) => {
        mod $module {
            use super::*;
            use crate::{Flint, FlintArray, FlintVec, FlintView};
            use std::f64::consts::{FRAC_PI_2, PI, TAU};

            pub type Unary = (&'static str, fn(Flint<$T>) -> Flint<$T>, fn($T) -> $T);
            type Binary = (
                &'static str,
                fn(Flint<$T>, Flint<$T>) -> Flint<$T>,
                fn($T, $T) -> $T,
            );

            pub const UNARY: &[Unary] = &[$((stringify!($name), |x| x.$name(), |x| $reference(x)),)*];
            const BINARY: &[Binary] =
                &[$((stringify!($name2), |x, y| x.$name2(y), |x, y| $reference2(x, y)),)*];

            /// Position of `x` in the ordered list of all floats.
            fn position(x: $T) -> i64 {
                let bits = x.to_bits() as $I as i64;
                if bits < 0 { ($I::MIN as i64).wrapping_sub(bits) } else { bits }
            }

            /// Whether `f` certainly misses a number that rounds to `lo` or `hi`.
            fn missed(f: Flint<$T>, lo: $T, hi: $T) -> bool {
                !(f.lb <= lo && hi <= f.ub)
            }

            /// Whether `f` ends right at a number that `lo` or `hi` is rounded
            /// from. These are fine: 0 and ±1, where the bound is exact.
            fn is_unsure(f: Flint<$T>, lo: $T, hi: $T) -> bool {
                let at = |bound: $T, r: $T, end: $T| {
                    bound == r && !(r == 0.0 || r.abs() == 1.0 || r == end)
                };
                at(f.lb, lo, $T::NEG_INFINITY) || at(f.ub, hi, $T::INFINITY)
            }

            /// A line for `check.py`: the arguments and the result.
            fn line(name: &str, kind: &str, flints: &[Flint<$T>]) -> String {
                let mut line = format!("{name} {kind}");
                for f in flints {
                    let bits = [f.lb, f.ub].map(|x| (x as f64).to_bits());
                    line += &format!(" {:x} {:x}", bits[0], bits[1]);
                }
                line
            }

            fn wide(f: Flint<$T>, lo: $T, hi: $T) -> bool {
                position(lo).saturating_sub(position(f.lb)) > 2
                    || position(f.ub).saturating_sub(position(hi)) > 2
            }

            fn any_bits(rng: &mut Rng) -> $T {
                loop {
                    let x = $T::from_bits(rng.bits() as _);
                    if x.is_finite() {
                        return x;
                    }
                }
            }

            /// A finite number, from ranges where the functions do something.
            fn number(rng: &mut Rng) -> $T {
                match rng.below(7) {
                    0 => rng.within(10.0) as $T,
                    1 => rng.within(1.0) as $T,
                    2 => rng.within(1100.0) as $T,
                    3 => any_bits(rng),
                    4 => (rng.within(20.0).exp2() * rng.within(1.0).signum()) as $T,
                    5 => (1.0 + rng.within(1.0) * (-30.0 * rng.unit()).exp2()) as $T
                        * rng.within(1.0).signum() as $T,
                    _ => (rng.unit() * 100.0) as $T,
                }
            }

            const SPECIAL: [$T; 14] = [
                0.0,
                -0.0,
                1.0,
                -1.0,
                2.0,
                -2.0,
                0.5,
                $T::MAX,
                $T::MIN,
                $T::MIN_POSITIVE,
                -$T::MIN_POSITIVE,
                $T::from_bits(1),
                $T::INFINITY,
                $T::NEG_INFINITY,
            ];

            fn bound(rng: &mut Rng) -> $T {
                if rng.below(5) == 0 { SPECIAL[rng.below(SPECIAL.len())] } else { number(rng) }
            }

            fn interval(rng: &mut Rng) -> Flint<$T> {
                let a = bound(rng);
                let b = match rng.below(8) {
                    0 => a,
                    1 => $T::from_bits(a.to_bits().wrapping_add(rng.below(4) as _)),
                    2 => (a as f64 + PI + rng.within(1e-3)) as $T,
                    3 => (a as f64 + TAU + rng.within(1e-3)) as $T,
                    4 => (a as f64 + rng.unit() * 8.0) as $T,
                    5 => bound(rng),
                    6 => (a as f64 * (1.0 + rng.within(1e-3))) as $T,
                    _ => number(rng),
                };
                let b = if b.is_nan() { a } else { b };
                if a <= b { Flint { lb: a, ub: b } } else { Flint { lb: b, ub: a } }
            }

            /// Finite numbers inside `x`, with its ends and the places where a
            /// function can turn or stop.
            fn inside(x: Flint<$T>, rng: &mut Rng) -> Vec<$T> {
                let (a, b) = (x.lb.clamp($T::MIN, $T::MAX), x.ub.clamp($T::MIN, $T::MAX));
                // -0 counts as 0
                let (a, b) = (a + 0.0, b + 0.0);
                let mut points = vec![a, b];
                for _ in 0..4 {
                    points.push((a as f64 + (b as f64 - a as f64) * rng.unit()) as $T);
                }
                points.extend([0.0, 1.0, -1.0]);
                let k = (a as f64 / FRAC_PI_2).floor();
                if k.abs() < 1e9 {
                    points.extend((0..6).map(|i| ((k + i as f64) * FRAC_PI_2) as $T));
                }
                points.retain(|p| a <= *p && *p <= b);
                points
            }

            fn hull(values: impl Iterator<Item = $T>) -> Option<($T, $T)> {
                values.filter(|v| !v.is_nan()).fold(None, |hull, v| match hull {
                    None => Some((v, v)),
                    Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
                })
            }

            fn is_everything(f: Flint<$T>) -> bool {
                f.lb == $T::NEG_INFINITY && f.ub == $T::INFINITY
            }

            // ---- The checks ----

            pub fn check_point(f: &Unary, x: $T, tally: &mut Tally) {
                let (r, y) = (f.2(x), f.1(Flint { lb: x, ub: x }));
                if r.is_nan() {
                    tally.add(!y.is_nan(), false, || format!("{x:e} is outside, gave {y:?}"));
                } else {
                    let missed = missed(y, r, r);
                    if !missed && f.0 != "abs" && is_unsure(y, r, r) {
                        tally.add_unsure(|| line(f.0, "point", &[Flint { lb: x, ub: x }, y]));
                    }
                    tally.add(missed, wide(y, r, r), || {
                        format!("{x:e} is about {r:e}, gave [{:e}, {:e}]", y.lb, y.ub)
                    });
                }
            }

            fn check_interval(f: &Unary, x: Flint<$T>, rng: &mut Rng, tally: &mut Tally) {
                let y = f.1(x);
                let points = inside(x, rng);
                let is_trig = ["sin", "cos", "tan"].contains(&f.0);
                let is_large = x.lb.abs().max(x.ub.abs()) as f64 > $trig_limit;
                // the ends at infinity count, where the function has a limit
                let ends = [x.lb, x.ub].into_iter().filter(|_| !is_trig);
                let values = points.iter().copied().chain(ends).map(f.2);
                let Some((lo, hi)) = hull(values) else {
                    return tally.add(!y.is_nan(), false, || format!("{x:?} is outside, gave {y:?}"));
                };
                let has_pole = f.0 == "tan" && !is_large && {
                    let half_turns = |x: $T| (x as f64 / PI - 0.5).floor();
                    half_turns(x.lb) != half_turns(x.ub)
                };
                let missed = missed(y, lo, hi) || (has_pole && !is_everything(y));
                let is_exempt = has_pole
                    || (is_trig && is_large)
                    // the answer is allowed to be wider close to a width of π
                    || (f.0 == "tan" && (x.ub as f64 - x.lb as f64 - PI).abs() < 1e-5);
                // `abs` is exact, and keeps an infinite bound as it is
                let is_abs = f.0 == "abs";
                let missed = missed && !(is_abs && y.lb.is_infinite());
                if !missed && !is_abs && !is_everything(y) && is_unsure(y, lo, hi) {
                    tally.add_unsure(|| line(f.0, "range", &[x, y]));
                }
                tally.add(missed, !is_exempt && wide(y, lo, hi), || {
                    format!("{x:?} is about [{lo:e}, {hi:e}], gave [{:e}, {:e}]", y.lb, y.ub)
                });
            }

            fn check_points2(f: &Binary, x: $T, y: $T, tally: &mut Tally) {
                // -0 counts as 0, and the origin has no angle
                let (x, y) = (x + 0.0, y + 0.0);
                if f.0 == "atan2" && x == 0.0 && y == 0.0 {
                    return;
                }
                let flints = (Flint { lb: x, ub: x }, Flint { lb: y, ub: y });
                let (r, z) = (f.2(x, y), f.1(flints.0, flints.1));
                if f.0 == "powf" && x == 0.0 && y < 0.0 && y % 2.0 == -1.0 {
                    // like 1/0; the reference takes 0 as coming from above
                    return tally.add(!is_everything(z), false, || format!("0, {y:e}: gave {z:?}"));
                }
                // the reference for `log` is itself rounded more than once
                if r.is_nan() || f.0 == "log" {
                    let missed = if r.is_nan() { !z.is_nan() } else { !(z.lb <= r && r <= z.ub) };
                    let missed = missed && !is_everything(z);
                    return tally.add(missed, false, || format!("{x:e}, {y:e}: {r:e}, gave {z:?}"));
                }
                let missed = missed(z, r, r);
                if !missed && is_unsure(z, r, r) {
                    tally.add_unsure(|| line(f.0, "point", &[flints.0, flints.1, z]));
                }
                tally.add(missed, wide(z, r, r), || {
                    format!("{x:e}, {y:e} is about {r:e}, gave [{:e}, {:e}]", z.lb, z.ub)
                });
            }

            /// Only containment: how tight a box is, `check.py` checks.
            fn check_box(f: &Binary, x: Flint<$T>, y: Flint<$T>, rng: &mut Rng, tally: &mut Tally) {
                let z = f.1(x, y);
                let (xs, mut ys) = (inside(x, rng), inside(y, rng));
                if f.0 == "powf" {
                    // the only exponents that negative numbers have
                    let integers = ys.iter().flat_map(|q| [q.floor(), q.floor() + 1.0]);
                    let integers: Vec<_> = integers.filter(|&n| y.lb <= n && n <= y.ub).collect();
                    ys.extend(integers);
                }
                if z.is_nan() && f.0 == "log" && y.lb <= 0.0 {
                    return tally.add(false, false, String::new);
                }
                for &p in &xs {
                    for &q in &ys {
                        let r = f.2(p, q);
                        let is_origin = f.0 == "atan2" && p == 0.0 && q == 0.0;
                        // 0 has no negative powers, only limits, and from below
                        // those are of the negative numbers next to it
                        let is_pole = f.0 == "powf" && p == 0.0 && q < 0.0 && x.lb < 0.0 && x.ub == 0.0;
                        if r.is_nan() || is_origin || is_pole {
                            continue;
                        }
                        // angles are right modulo 2π, which is rounded here
                        let turned = r as f64 + TAU;
                        let turned = z.lb.next_down() as f64 <= turned
                            && turned <= z.ub.next_up() as f64;
                        let missed = missed(z, r, r) && !(f.0 == "atan2" && turned);
                        if !missed && f.0 != "log" && !is_everything(z) && is_unsure(z, r, r) {
                            tally.add_unsure(|| line(f.0, "range", &[x, y, z]));
                        }
                        tally.add(missed, false, || {
                            format!("{x:?}, {y:?}: {r:e} at {p:e}, {q:e}, gave {z:?}")
                        });
                    }
                }
            }

            fn pair(f: &Binary, rng: &mut Rng) -> ($T, $T) {
                match (f.0, rng.below(3)) {
                    ("powf", 0) => (number(rng), rng.within(20.0).round() as $T),
                    ("powf", 1) => (number(rng).abs(), rng.within(20.0) as $T),
                    ("log", 0 | 1) => (number(rng).abs(), number(rng).abs()),
                    _ => (number(rng), number(rng)),
                }
            }

            fn points(f: &Unary, seed: u64, count: u64) -> Tally {
                let (mut rng, mut tally) = (Rng::new(seed), Tally::default());
                for _ in 0..count {
                    check_point(f, number(&mut rng), &mut tally);
                }
                tally
            }

            fn intervals(f: &Unary, seed: u64, count: u64) -> Tally {
                let (mut rng, mut tally) = (Rng::new(seed), Tally::default());
                for _ in 0..count {
                    let x = interval(&mut rng);
                    check_interval(f, x, &mut rng, &mut tally);
                }
                tally
            }

            fn points2(f: &Binary, seed: u64, count: u64) -> Tally {
                let (mut rng, mut tally) = (Rng::new(seed), Tally::default());
                for _ in 0..count {
                    let (x, y) = pair(f, &mut rng);
                    check_points2(f, x, y, &mut tally);
                }
                tally
            }

            fn boxes(f: &Binary, seed: u64, count: u64) -> Tally {
                let (mut rng, mut tally) = (Rng::new(seed), Tally::default());
                for _ in 0..count {
                    let (x, y) = random_box(f, &mut rng);
                    check_box(f, x, y, &mut rng, &mut tally);
                }
                tally
            }

            fn random_box(f: &Binary, rng: &mut Rng) -> (Flint<$T>, Flint<$T>) {
                let (x, y) = (interval(rng), interval(rng));
                if f.0 != "powf" {
                    return (x, y);
                }
                let n = rng.within(6.0).round() as $T;
                match rng.below(6) {
                    0 | 1 => (x, Flint { lb: n, ub: n }),
                    // what an integer becomes as a float
                    2 => (x, Flint { lb: n.next_down(), ub: n.next_up() }),
                    3 => {
                        let widths = (rng.unit() * 3.0, rng.unit() * 3.0);
                        (x, Flint { lb: n - widths.0 as $T, ub: n + widths.1 as $T })
                    }
                    _ => (x, y),
                }
            }

            /// Every function, `scale` times the size of the normal tests.
            fn all(name: &str, scale: u64, run: impl Fn(&(dyn Fn(u64, u64) -> Tally + Sync), u64) -> Tally) {
                let mut tallies = Vec::new();
                for f in UNARY {
                    let t = run(&|seed, n| points(f, seed, n), 20_000 * scale);
                    tallies.push((format!("{} points", f.0), t));
                    let t = run(&|seed, n| intervals(f, seed, n), 5_000 * scale);
                    tallies.push((format!("{} ranges", f.0), t));
                }
                for f in BINARY {
                    let t = run(&|seed, n| points2(f, seed, n), 20_000 * scale);
                    tallies.push((format!("{} points", f.0), t));
                    let t = run(&|seed, n| boxes(f, seed, n), 1_000 * scale);
                    tallies.push((format!("{} ranges", f.0), t));
                }
                report(name, stringify!($T), tallies);
            }

            #[test]
            fn test_sample() {
                all("sample", 1, |check, count| check(1, count));
            }

            // ---- Powers ----

            /// The range of `x ^ y` by its definition: all pairs that exist, one
            /// integer after the other. `None` if there are none.
            ///
            /// Each argument is monotonic between 0, 1 and the ends of the
            /// intervals, so those are enough.
            fn power_range(x: Flint<$T>, y: Flint<$T>) -> Option<($T, $T)> {
                // -0 counts as 0
                let x = Flint { lb: x.lb + 0.0, ub: x.ub + 0.0 };
                // a result too small for a float isn't 0, and keeps its sign
                let pow = |p: $T, q: $T| match BINARY[0].2(p, q) {
                    r if r == 0.0 && p != 0.0 => $T::from_bits(1).copysign(r),
                    r => r,
                };
                let ends = |x: Flint<$T>| [x.lb, x.ub, 0.0, 1.0].into_iter().filter(move |&p| x.lb <= p && p <= x.ub);
                let integers = || {
                    let first = y.lb.ceil() as i64;
                    (first..=y.ub.floor() as i64).map(|n| n as $T)
                };
                let mut values = Vec::new();
                for p in ends(x).filter(|&p| p >= 0.0) {
                    // 0 to a negative power is a limit, if there are numbers above 0
                    let exists = |q: &$T| p > 0.0 || *q >= 0.0 || x.ub > 0.0;
                    values.extend(ends(y).filter(exists).map(|q| pow(p, q)));
                }
                for n in integers().filter(|_| x.lb < 0.0) {
                    values.push(pow(x.lb, n));
                    // the numbers just below 0, which gives a limit too
                    let sign = if n % 2.0 == 0.0 { 1.0 } else { -1.0 };
                    values.push(if x.ub < 0.0 { pow(x.ub, n) } else { sign * pow(0.0, n) });
                }
                let is_zero = x.lb == 0.0 && x.ub == 0.0;
                if is_zero && y.lb < 0.0 {
                    let has_odd = integers().any(|n| n < 0.0 && n % 2.0 != 0.0);
                    values.push(if has_odd { $T::NEG_INFINITY } else { $T::INFINITY });
                    values.push($T::INFINITY);
                } else if values.is_empty() && x.ub == 0.0 {
                    values.push($T::INFINITY);
                }
                hull(values.into_iter())
            }

            /// Whether no bound was rounded across 0.
            fn keeps_sign(z: Flint<$T>, lo: $T, hi: $T) -> bool {
                (lo < 0.0 || z.lb >= 0.0) && (hi > 0.0 || z.ub <= 0.0)
            }

            /// A base and an exponent of every kind, not too large to go through
            /// all the integers.
            fn power_arguments(rng: &mut Rng) -> (Flint<$T>, Flint<$T>) {
                let sorted = |a: $T, b: $T| Flint { lb: a.min(b), ub: a.max(b) };
                let end = |rng: &mut Rng| match rng.below(5) {
                    0 => 0.0,
                    1 => rng.within(5.0).round() as $T,
                    2 => rng.within(1.5) as $T,
                    3 => (rng.within(30.0).exp2() * rng.within(1.0).signum()) as $T,
                    _ => rng.within(5.0) as $T,
                };
                let x = match (end(rng), rng.below(4)) {
                    (a, 0) => sorted(a, a),
                    (a, _) => sorted(a, end(rng)),
                };
                let y = match rng.below(5) {
                    0 => random_box(&BINARY[0], rng).1,
                    1 => sorted(0.0, rng.within(4.0) as $T),
                    2 => {
                        let n = rng.within(9.0).round() as $T;
                        sorted(n, n + rng.below(4) as $T)
                    }
                    3 => {
                        let q = rng.within(9.0) as $T;
                        sorted(q.next_down(), q.next_up())
                    }
                    _ => sorted(rng.within(9.0) as $T, rng.within(9.0) as $T),
                };
                if y.lb.abs().max(y.ub.abs()) > 40.0 { (x, sorted(-1.0, 0.5)) } else { (x, y) }
            }

            #[test]
            fn test_powers_follow_their_definition() {
                assert_eq!(BINARY[0].0, "powf");
                let (mut rng, mut kinds) = (Rng::new(11), [0; 3]);
                for _ in 0..100_000 {
                    let (x, y) = power_arguments(&mut rng);
                    let z = x.powf(y);
                    let Some((lo, hi)) = power_range(x, y) else {
                        assert!(z.is_nan(), "{x:?} ^ {y:?} gave {z:?}, should be NaN");
                        kinds[0] += 1;
                        continue;
                    };
                    kinds[1 + (x.lb >= 0.0) as usize] += 1;
                    let text = || format!("{x:?} ^ {y:?} gave {z:?}, about [{lo:e}, {hi:e}]");
                    assert!(!missed(z, lo, hi) && !wide(z, lo, hi), "{}", text());
                    assert!(keeps_sign(z, lo, hi), "{}", text());
                }
                assert!(kinds.iter().all(|&n| n > 4_000), "{kinds:?}");
            }

            #[test]
            fn test_powers_of_narrower_intervals_are_narrower() {
                let mut rng = Rng::new(12);
                let part = |x: Flint<$T>, rng: &mut Rng| {
                    let mut end = |end: $T| match rng.below(3) {
                        0 => end,
                        1 if x.lb <= 0.0 && x.ub >= 0.0 => 0.0,
                        _ => (x.lb + (x.ub - x.lb) * rng.unit() as $T).clamp(x.lb, x.ub),
                    };
                    let (a, b) = (end(x.lb), end(x.ub));
                    Flint { lb: a.min(b), ub: a.max(b) }
                };
                let mut checked = 0;
                for _ in 0..100_000 {
                    let (x, y) = power_arguments(&mut rng);
                    let (p, q) = (part(x, &mut rng), part(y, &mut rng));
                    let (all, some) = (x.powf(y), p.powf(q));
                    // bases that are taken as exactly 0 get a wider answer
                    let has_integer = q.lb.ceil() <= q.ub;
                    let is_zero = p.ub == 0.0 && q.lb < 0.0 && (p.lb == 0.0 || (q.ub < 0.0 && !has_integer));
                    if some.is_nan() || is_zero {
                        continue;
                    }
                    checked += 1;
                    let is_inside = all.lb <= some.lb && some.ub <= all.ub;
                    assert!(is_inside, "{x:?} ^ {y:?} = {all:?}, but {p:?} ^ {q:?} = {some:?}");
                }
                assert!(checked > 50_000);
            }

            #[test]
            fn test_powers_agree_with_other_operations() {
                let mut rng = Rng::new(13);
                for i in 0..20_000 {
                    let x = if i % 2 == 0 { interval(&mut rng) } else { power_arguments(&mut rng).0 };
                    let one = Flint::<$T>::from(1);
                    let float = |e: $T| Flint::<$T>::from(e);
                    let pairs = [
                        (x.powf(float(0.5)), x.sqrt()),
                        (x.powf(float(1.0)), x),
                        (x.powf(float(2.0)), x * x),
                        (x.powf(float(-1.0)), one / x),
                        (x.powf(-1), one / x),
                    ];
                    for (a, b) in pairs {
                        assert!(a == b || (a.is_nan() && b.is_nan()), "{x:?}: {a:?}, {b:?}");
                    }
                }
            }

            /// From 2/epsilon on, a float can't be odd, but an interval between two
            /// of them holds odd numbers.
            #[test]
            fn test_powers_with_large_exponents() {
                let limit = 2.0 / $T::EPSILON;
                let bounds = |x: $T, lb: $T, ub: $T| {
                    let y = Flint { lb: x, ub: x }.powf(Flint { lb, ub });
                    (y.lb, y.ub)
                };
                let is_near = |a: $T, b: $T| (a - b).abs() <= 4.0 * $T::EPSILON * b.abs();
                let x = -1.0 - $T::EPSILON;
                // x^limit is e^2
                let e2 = (std::f64::consts::E * std::f64::consts::E) as $T;
                for n in [limit, limit + 2.0] {
                    let (lb, ub) = bounds(x, n, n);
                    assert!(is_near(lb, e2) && is_near(ub, e2), "an even exponent");
                }
                let (lb, ub) = bounds(x, limit - 1.0, limit - 1.0);
                assert!(is_near(lb, -e2) && is_near(ub, -e2), "an odd exponent");
                for (first, last) in [(limit, limit + 2.0), (limit - 1.0, limit), (limit - 2.0, limit - 1.0)] {
                    let (lb, ub) = bounds(x, first, last);
                    assert!(is_near(lb, -e2) && is_near(ub, e2), "both kinds");
                    let (lb, ub) = bounds(x, -last, -first);
                    assert!(is_near(lb, -1.0 / e2) && is_near(ub, 1.0 / e2), "both kinds, negative");
                }
                // infinity stands for any large number, even or odd
                let (max, inf) = ($T::MAX, $T::INFINITY);
                assert_eq!(bounds(-2.0, max, inf), (-inf, inf));
                assert_eq!(bounds(-2.0, inf, inf), (-inf, inf));
                assert_eq!(bounds(-2.0, max, max), (max, inf));
                let (lb, ub) = bounds(-0.5, max, inf);
                assert!(lb < 0.0 && ub > 0.0 && is_near(1.0 + ub, 1.0) && is_near(1.0 - lb, 1.0));
                assert_eq!(bounds(-2.0, -inf, inf), (-inf, inf));
                assert_eq!(bounds(0.0, -inf, -max), (-inf, inf));
            }

            /// The table in `notes/goal-2026-12-26-power-domain.md`.
            #[test]
            fn test_powers_at_the_edge_of_the_domain() {
                let inf = $T::INFINITY;
                let max = $T::MAX;
                let flint = |(lb, ub): ($T, $T)| Flint { lb, ub };
                // a float as an exponent is an interval, an int is exact
                let float = |e: $T| (e.next_down(), e.next_up());
                let int = |e: $T| (e, e);
                let third = float(1.0 / 3.0);
                let cases = [
                    ((-3.0, -2.0), float(2.0), Some((4.0, 9.0))),
                    ((-3.0, -2.0), float(3.0), Some((-27.0, -8.0))),
                    ((-2.0, -2.0), (2.0, 3.0), Some((-8.0, 4.0))),
                    ((-2.0, -1.0), (1.0, 3.0), Some((-8.0, 4.0))),
                    ((-3.0, -2.0), (0.0, 1.0), Some((-3.0, 1.0))),
                    ((-3.0, -2.0), float(0.5), None),
                    ((-3.0, -2.0), third, None),
                    ((-1.0, 4.0), float(0.5), Some((0.0, 2.0))),
                    ((-1.0, 4.0), float(1.0), Some((-1.0, 4.0))),
                    ((-1.0, 4.0), float(2.0), Some((0.0, 16.0))),
                    ((-1.0, 4.0), int(-1.0), Some((-inf, inf))),
                    ((-1.0, 4.0), float(-1.0), Some((-inf, inf))),
                    ((0.0, 4.0), int(-1.0), Some((0.25, inf))),
                    ((0.0, 4.0), float(-1.0), Some((0.25, inf))),
                    ((-2.0, 0.0), int(-1.0), Some((-inf, -0.5))),
                    ((-2.0, 0.0), float(-1.0), Some((-inf, -0.5))),
                    ((-2.0, 0.0), float(0.5), Some((0.0, 0.0))),
                    ((-2.0, 0.0), float(-0.5), Some((max, inf))),
                    ((0.0, 0.0), int(-1.0), Some((-inf, inf))),
                    ((0.0, 0.0), float(-1.0), Some((-inf, inf))),
                    ((0.0, 0.0), int(-3.0), Some((-inf, inf))),
                    ((0.0, 0.0), (-1.0, 1.0), Some((-inf, inf))),
                    ((0.0, 0.0), int(-2.0), Some((max, inf))),
                    ((0.0, 0.0), float(-0.5), Some((max, inf))),
                    ((0.0, 0.0), int(0.0), Some((1.0, 1.0))),
                    ((0.0, 0.0), float(0.5), Some((0.0, 0.0))),
                ];
                for (x, e, expected) in cases {
                    let z = flint(x).powf(flint(e));
                    let Some((lo, hi)) = expected else {
                        assert!(z.is_nan(), "{x:?} ^ {e:?} gave {z:?}");
                        continue;
                    };
                    // the range is a little wider if the exponent is
                    let steps = (position(lo) - position(z.lb), position(z.ub) - position(hi));
                    let is_right = (0..=10).contains(&steps.0) && (0..=10).contains(&steps.1);
                    assert!(is_right && keeps_sign(z, lo, hi), "{x:?} ^ {e:?} gave {z:?}");
                }
            }

            #[test]
            fn test_arrays_give_the_scalar_results() {
                let mut rng = Rng::new(7);
                let xs: [Flint<$T>; 64] = std::array::from_fn(|_| interval(&mut rng));
                let a = FlintArray { lb: xs.map(|x| x.lb), ub: xs.map(|x| x.ub) };
                let v = FlintVec { lb: a.lb.to_vec(), ub: a.ub.to_vec() };
                let bits = |lb: $T, ub: $T| (lb.to_bits(), ub.to_bits());
                let same = |name: &str, r: &dyn Fn(usize) -> Flint<$T>, lb: &[$T], ub: &[$T]| {
                    assert_eq!(lb.len(), 64);
                    for i in 0..64 {
                        let r = r(i);
                        assert_eq!(bits(lb[i], ub[i]), bits(r.lb, r.ub), "{name} of {:?}", xs[i]);
                    }
                };
                $(
                    let (name, r) = (stringify!($name), |i: usize| xs[i].$name());
                    let (y, z, w) = (a.$name(), v.$name(), FlintView { lb: &v.lb, ub: &v.ub }.$name());
                    same(name, &r, &y.lb, &y.ub);
                    same(name, &r, &z.lb, &z.ub);
                    same(name, &r, &w.lb, &w.ub);
                )*
                for other in [2.0, -3.0, 0.5] {
                    let other = Flint { lb: other, ub: other };
                    $(
                        let (name, r) = (stringify!($name2), |i: usize| xs[i].$name2(other));
                        let (y, z) = (a.$name2(other), v.$name2(other));
                        same(name, &r, &y.lb, &y.ub);
                        same(name, &r, &z.lb, &z.ub);
                    )*
                }
            }

            // ---- The full survey ----

            #[test]
            #[ignore = "full survey, about a minute in a release build"]
            fn full_random() {
                all("random", 500, |check, count| {
                    in_parallel(|part, parts| check(100 + part, count / parts))
                });
            }

            /// CORE-MATH's lists of the arguments that are hardest to round,
            /// from the directory in `WORST_CASES`.
            #[test]
            #[ignore = "needs CORE-MATH's .wc files"]
            fn full_worst_cases() {
                let directory = std::env::var("WORST_CASES").expect("WORST_CASES is not set");
                let arguments = |name: &str| -> Vec<Vec<$T>> {
                    let suffix = if size_of::<$T>() == 4 { "f" } else { "" };
                    let name = match name {
                        "ln" => "log",
                        "exp_m1" => "expm1",
                        "ln_1p" => "log1p",
                        "powf" => "pow",
                        name => name,
                    };
                    let text = std::fs::read_to_string(format!("{directory}/{name}{suffix}.wc"));
                    text.unwrap_or_default()
                        .lines()
                        .filter_map(|line| {
                            let line = line.split('#').next().unwrap_or("").trim();
                            line.split(',').map(|x| parse_hex(x).map(|x| x as $T)).collect()
                        })
                        .collect()
                };
                let mut tallies = Vec::new();
                for f in UNARY {
                    let mut tally = Tally::default();
                    for x in arguments(f.0).iter().filter(|x| x.len() == 1 && x.iter().all(|x| x.is_finite())) {
                        check_point(f, x[0], &mut tally);
                        check_point(f, -x[0], &mut tally);
                    }
                    tallies.push((f.0.to_string(), tally));
                }
                for f in BINARY {
                    let mut tally = Tally::default();
                    for x in arguments(f.0).iter().filter(|x| x.len() == 2 && x.iter().all(|x| x.is_finite())) {
                        check_points2(f, x[0], x[1], &mut tally);
                    }
                    tallies.push((f.0.to_string(), tally));
                }
                // there are no lists for some functions
                tallies.retain(|(_, tally)| tally.checked > 0);
                assert!(!tallies.is_empty(), "no worst cases in {directory}");
                report("worst", stringify!($T), tallies);
            }

            /// Writes points, intervals and results for `survey/check.py`.
            #[test]
            #[ignore = "writes the file for survey/check.py"]
            fn full_dump() {
                use std::io::Write;
                let path = std::env::var("DUMP").expect("DUMP is not set");
                let path = format!("{path}/{}.txt", stringify!($T));
                let mut out = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
                let mut write = |name: &str, kind: &str, flints: &[Flint<$T>]| {
                    writeln!(out, "{}", line(name, kind, flints)).unwrap();
                };
                let point = |x: $T| Flint { lb: x, ub: x };
                let mut rng = Rng::new(3);
                for f in UNARY {
                    for _ in 0..10_000 {
                        let x = point(number(&mut rng));
                        write(f.0, "point", &[x, f.1(x)]);
                    }
                    for i in 0..4_000 {
                        let x = if i % 4 == 0 { half_turn(&mut rng) } else { interval(&mut rng) };
                        write(f.0, "range", &[x, f.1(x)]);
                    }
                }
                for f in BINARY {
                    for _ in 0..10_000 {
                        let (x, y) = pair(f, &mut rng);
                        let (x, y) = (point(x), point(y));
                        write(f.0, "point", &[x, y, f.1(x, y)]);
                    }
                    for _ in 0..4_000 {
                        let (x, y) = random_box(f, &mut rng);
                        write(f.0, "range", &[x, y, f.1(x, y)]);
                    }
                }
            }

            /// An interval, at any size of argument, whose ends are close to a
            /// multiple of π/2 or whose width is close to a multiple of π.
            fn half_turn(rng: &mut Rng) -> Flint<$T> {
                let step = |x: $T, rng: &mut Rng| {
                    $T::from_bits(x.to_bits().wrapping_add(rng.below(7) as _).wrapping_sub(3))
                };
                let size = (rng.unit() * 40.0).exp2();
                let a = match rng.below(2) {
                    0 => ((rng.within(size) / FRAC_PI_2).round() * FRAC_PI_2) as $T,
                    _ => rng.within(size) as $T,
                };
                let a = step(a, rng);
                let b = step((a as f64 + rng.below(6) as f64 * FRAC_PI_2) as $T, rng);
                if a <= b { Flint { lb: a, ub: b } } else { Flint { lb: b, ub: a } }
            }
        }
    };
}

/// Reads a C hexadecimal float, such as `-0x1.8p+3`.
fn parse_hex(text: &str) -> Option<f64> {
    let text = text.trim();
    let (sign, text) = match text.strip_prefix('-') {
        Some(rest) => (-1.0, rest),
        None => (1.0, text.strip_prefix('+').unwrap_or(text)),
    };
    let Some(text) = text.strip_prefix("0x").or(text.strip_prefix("0X")) else {
        return text.parse::<f64>().ok().map(|x| sign * x);
    };
    let (digits, exponent) = text.split_once(['p', 'P']).unwrap_or((text, "0"));
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    let mantissa = u64::from_str_radix(&format!("{whole}{fraction}"), 16).ok()?;
    let exponent = exponent.parse::<i32>().ok()? - 4 * fraction.len() as i32;
    // in two steps, because 2^exponent alone can be too small for a float
    let half = exponent / 2;
    Some(sign * mantissa as f64 * 2f64.powi(half) * 2f64.powi(exponent - half))
}

fn log_f64(x: f64, base: f64) -> f64 {
    core_math::log(x) / core_math::log(base)
}

fn log_f32(x: f32, base: f32) -> f32 {
    log_f64(x as f64, base as f64) as f32
}

survey! {
    double, f64, i64, 1e6,
    unary {
        abs = f64::abs;
        sqrt = f64::sqrt;
        cbrt = core_math::cbrt;
        exp = core_math::exp;
        exp2 = core_math::exp2;
        exp_m1 = core_math::expm1;
        ln = core_math::log;
        log2 = core_math::log2;
        log10 = core_math::log10;
        ln_1p = core_math::log1p;
        sinh = core_math::sinh;
        cosh = core_math::cosh;
        tanh = core_math::tanh;
        asinh = core_math::asinh;
        acosh = core_math::acosh;
        atanh = core_math::atanh;
        sin = core_math::sin;
        cos = core_math::cos;
        tan = core_math::tan;
        asin = core_math::asin;
        acos = core_math::acos;
        atan = core_math::atan;
    }
    binary {
        powf = core_math::pow;
        hypot = core_math::hypot;
        atan2 = core_math::atan2;
        log = super::log_f64;
    }
}

survey! {
    single, f32, i32, 1e3,
    unary {
        abs = f32::abs;
        sqrt = f32::sqrt;
        cbrt = core_math::cbrtf;
        exp = core_math::expf;
        exp2 = core_math::exp2f;
        exp_m1 = core_math::expm1f;
        ln = core_math::logf;
        log2 = core_math::log2f;
        log10 = core_math::log10f;
        ln_1p = core_math::log1pf;
        sinh = core_math::sinhf;
        cosh = core_math::coshf;
        tanh = core_math::tanhf;
        asinh = core_math::asinhf;
        acosh = core_math::acoshf;
        atanh = core_math::atanhf;
        sin = core_math::sinf;
        cos = core_math::cosf;
        tan = core_math::tanf;
        asin = core_math::asinf;
        acos = core_math::acosf;
        atan = core_math::atanf;
    }
    binary {
        powf = core_math::powf;
        hypot = core_math::hypotf;
        atan2 = core_math::atan2f;
        log = super::log_f32;
    }
}

/// Every f32, for every function of one argument.
#[test]
#[ignore = "full survey, a few minutes in a release build"]
fn full_every_f32() {
    let mut tallies = Vec::new();
    for f in single::UNARY {
        let tally = in_parallel(|part, parts| {
            let mut tally = Tally::default();
            for bits in (part..1 << 32).step_by(parts as usize) {
                let x = f32::from_bits(bits as u32);
                if x.is_finite() {
                    single::check_point(f, x, &mut tally);
                }
            }
            tally
        });
        tallies.push((f.0.to_string(), tally));
    }
    report("every", "f32", tallies);
}

#[test]
fn test_parse_hex() {
    assert_eq!(parse_hex("0x1.8p+1"), Some(3.0));
    assert_eq!(parse_hex("-0x1p-1074"), Some(-f64::from_bits(1)));
    assert_eq!(parse_hex("0x1.fffffffffffffp+1023"), Some(f64::MAX));
}
