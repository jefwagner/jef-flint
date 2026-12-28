use num_traits::{Float, FloatConst};

use crate::next_up_down::NextUpDown;

/// The floating point math library that the elementary functions stand on.
///
/// The functions come from `pxfm`, because no platform promises how accurate its
/// own are. The intervals are rounded outward by 1 ULP, so no function here may be
/// further off than that. `notes/elementary-functions.md` has the survey that
/// checks it. Repeat that survey before changing the version of `pxfm`.
///
/// The names end in `_near` to keep them apart from the methods of `Float`,
/// which call the platform's library.
pub trait MathLib: Float + FloatConst + NextUpDown {
    /// What has to be added to `PI()` to get π.
    const PI_REST: Self;

    fn cbrt_near(self) -> Self;
    fn exp_near(self) -> Self;
    fn exp2_near(self) -> Self;
    fn exp_m1_near(self) -> Self;
    fn ln_near(self) -> Self;
    fn log2_near(self) -> Self;
    fn log10_near(self) -> Self;
    fn ln_1p_near(self) -> Self;
    fn sinh_near(self) -> Self;
    fn cosh_near(self) -> Self;
    fn tanh_near(self) -> Self;
    fn asinh_near(self) -> Self;
    fn acosh_near(self) -> Self;
    fn atanh_near(self) -> Self;
    /// The sine and the cosine.
    fn sin_cos_near(self) -> (Self, Self);
    fn tan_near(self) -> Self;
    fn asin_near(self) -> Self;
    fn acos_near(self) -> Self;
    fn atan_near(self) -> Self;
    fn powf_near(self, exp: Self) -> Self;
    fn hypot_near(self, other: Self) -> Self;
    /// The angle of the point `(x, self)`.
    fn atan2_near(self, x: Self) -> Self;
}

macro_rules! impl_math_lib {
    ($T:ident, $pi_rest:expr, $sin_cos:ident, { $($name:ident($($arg:ident),*) = $function:ident;)* }) => {
        impl MathLib for $T {
            const PI_REST: $T = $pi_rest;

            #[inline]
            fn sin_cos_near(self) -> ($T, $T) {
                pxfm::$sin_cos(self)
            }

            $(
                #[inline]
                fn $name(self $(, $arg: $T)*) -> $T {
                    pxfm::$function(self $(, $arg)*)
                }
            )*
        }
    };
}

impl_math_lib!(f64, 1.2246467991473532e-16, f_sincos, {
    cbrt_near() = f_cbrt;
    exp_near() = f_exp;
    exp2_near() = f_exp2;
    exp_m1_near() = f_expm1;
    ln_near() = f_log;
    log2_near() = f_log2;
    log10_near() = f_log10;
    ln_1p_near() = f_log1p;
    sinh_near() = f_sinh;
    cosh_near() = f_cosh;
    tanh_near() = f_tanh;
    asinh_near() = f_asinh;
    acosh_near() = f_acosh;
    atanh_near() = f_atanh;
    tan_near() = f_tan;
    asin_near() = f_asin;
    acos_near() = f_acos;
    atan_near() = f_atan;
    powf_near(exp) = f_pow;
    hypot_near(other) = f_hypot;
    atan2_near(x) = f_atan2;
});

impl_math_lib!(f32, -8.742278e-8, f_sincosf, {
    cbrt_near() = f_cbrtf;
    exp_near() = f_expf;
    exp2_near() = f_exp2f;
    exp_m1_near() = f_expm1f;
    ln_near() = f_logf;
    log2_near() = f_log2f;
    log10_near() = f_log10f;
    ln_1p_near() = f_log1pf;
    sinh_near() = f_sinhf;
    cosh_near() = f_coshf;
    tanh_near() = f_tanhf;
    asinh_near() = f_asinhf;
    acosh_near() = f_acoshf;
    atanh_near() = f_atanhf;
    tan_near() = f_tanf;
    asin_near() = f_asinf;
    acos_near() = f_acosf;
    atan_near() = f_atanf;
    powf_near(exp) = f_powf;
    hypot_near(other) = f_hypotf;
    atan2_near(x) = f_atan2f;
});
