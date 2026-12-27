//! Help for tests: exact arithmetic with f64, and random numbers.

/// An exact sum of f64 and of products of two f64, as a binary number with 32 bits per
/// limb, the first worth 2^-2148.
#[derive(Clone)]
pub(super) struct Exact([i64; LIMBS]);

const LIMBS: usize = 138;

/// `|x|` as an integer, and the power of 2 to multiply it with, plus 1074.
fn parts(x: f64) -> (u64, usize) {
    assert!(x.is_finite());
    let bits = x.to_bits();
    let fraction = bits & ((1 << 52) - 1);
    match (bits >> 52) & 0x7ff {
        0 => (fraction, 0),
        exponent => (fraction | (1 << 52), exponent as usize - 1),
    }
}

impl Exact {
    pub(super) fn new() -> Self {
        Exact([0; LIMBS])
    }

    /// Add `x * y`. At most 2^30 times.
    pub(super) fn add_product(&mut self, x: f64, y: f64) {
        let ((a, shift_a), (b, shift_b)) = (parts(x), parts(y));
        let sign = if (x < 0.0) == (y < 0.0) { 1 } else { -1 };
        let (product, shift) = (u128::from(a) * u128::from(b), shift_a + shift_b);
        // 106 bits and up to 31 more don't fit into 128
        for (part, shift) in [
            (product as u64, shift),
            ((product >> 64) as u64, shift + 64),
        ] {
            let shifted = u128::from(part) << (shift % 32);
            for k in 0..3 {
                let limb = (shifted >> (32 * k)) as u32;
                if limb != 0 {
                    self.0[shift / 32 + k] += sign * i64::from(limb);
                }
            }
        }
    }

    pub(super) fn of(x: impl IntoIterator<Item = f64>) -> Self {
        Self::of_products(x.into_iter().map(|x| (x, 1.0)))
    }

    pub(super) fn of_products(pairs: impl IntoIterator<Item = (f64, f64)>) -> Self {
        let mut sum = Self::new();
        pairs.into_iter().for_each(|(x, y)| sum.add_product(x, y));
        sum
    }

    /// Carry, so that all limbs but the last are from 0 to 2^32 - 1.
    fn carried(&self) -> [i64; LIMBS] {
        let mut limbs = self.0;
        for k in 0..LIMBS - 1 {
            limbs[k + 1] += limbs[k] >> 32;
            limbs[k] &= 0xffff_ffff;
        }
        limbs
    }

    /// -1, 0 or 1.
    pub(super) fn sign(&self) -> i64 {
        let limbs = self.carried();
        match limbs[LIMBS - 1] {
            0 => i64::from(limbs.iter().any(|&limb| limb != 0)),
            last => last.signum(),
        }
    }

    pub(super) fn minus(&self, x: f64) -> Self {
        let mut result = self.clone();
        result.add_product(x, -1.0);
        result
    }

    /// The size of the sum, to a relative accuracy of about 1e-9 or better.
    pub(super) fn size(&self) -> f64 {
        let mut positive = self.clone();
        if self.sign() < 0 {
            positive.0.iter_mut().for_each(|limb| *limb = -*limb);
        }
        let limbs = positive.carried();
        let Some(top) = limbs.iter().rposition(|&limb| limb != 0) else {
            return 0.0;
        };
        (top.saturating_sub(2)..=top)
            .map(|k| {
                let quarter = 2f64.powi(8 * k as i32 - 537);
                limbs[k] as f64 * quarter * quarter * quarter * quarter
            })
            .sum()
    }
}

/// xorshift64
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// From 0 to 1.
    pub(super) fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 * 2f64.powi(-53)
    }

    /// From 0 to `end - 1`.
    pub(super) fn below(&mut self, end: usize) -> usize {
        (self.bits() >> 32) as usize % end
    }
}

#[test]
fn test_exact_sums_are_exact() {
    let sum = Exact::of([1e300, 1.0, -1e300, 5e-324]);
    assert_eq!(1, sum.minus(1.0).sign());
    assert_eq!(0, sum.minus(1.0).minus(5e-324).sign());
    assert_eq!(-1, sum.minus(1.0 + f64::EPSILON).sign());
    for x in [5e-324, 1e-310, 0.1, 3.0, f64::MAX] {
        assert!((Exact::of([-x]).size() / x - 1.0).abs() < 1e-8, "{x}");
    }
}

#[test]
fn test_exact_products_are_exact() {
    // (1 + e)^2 = 1 + 2e + e^2
    let e = f64::EPSILON;
    let mut square = Exact::of_products([(1.0 + e, 1.0 + e)])
        .minus(1.0)
        .minus(2.0 * e);
    assert_eq!(1, square.sign());
    square.add_product(-e, e);
    assert_eq!(0, square.sign());
    let mut tiny = Exact::of_products([(5e-324, -5e-324)]);
    assert_eq!(-1, tiny.sign());
    tiny.add_product(5e-324, 5e-324);
    assert_eq!(0, tiny.sign());
    let mut huge = Exact::of_products([(f64::MAX, f64::MAX), (-1.0, 5e-324)]);
    huge.add_product(f64::MAX, -f64::MAX);
    assert_eq!((-1, 5e-324), (huge.sign(), huge.size()));
}
