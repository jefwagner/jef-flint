//! Display for n-dimensional arrays: one line, with a pair of brackets for each
//! axis, for example `[[1.0, 2.5], [3.0, 4.0]]`.

use std::fmt;

use super::{AxisIndex, FlintND, FlintNDArray, FlintNDVec, FlintNDView, FlintNDViewMut};
use crate::Flint;

impl<T: Copy> fmt::Display for FlintNDView<'_, T>
where
    Flint<T>: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(&len) = self.shape().dims().first() else {
            let element = self.element(&[]).expect("a view without axes is empty");
            return element.fmt(f);
        };
        write!(f, "[")?;
        for i in 0..len {
            if i > 0 {
                write!(f, ", ")?;
            }
            let part = self.slice(&[AxisIndex::At(i)]);
            part.expect("index outside the axis").fmt(f)?;
        }
        write!(f, "]")
    }
}

impl<T: Copy> fmt::Display for FlintNDViewMut<'_, T>
where
    Flint<T>: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

impl<T: Copy> fmt::Display for FlintNDVec<T>
where
    Flint<T>: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

impl<T: Copy, const N: usize> fmt::Display for FlintNDArray<T, N>
where
    Flint<T>: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

#[cfg(test)]
mod test {
    use super::*;

    macro_rules! fmt_tests {
        ($name:ident, $T:ident) => {
            #[test]
            fn $name() {
                let x: [$T; 4] = [1.0, 2.5, -3.0, 0.1];
                let mut a = FlintNDArray::<$T, 4>::from_values(x, &[2, 2]).unwrap();
                assert_eq!("[[1.0, 2.5], [-3.0, 0.1]]", a.to_string());
                assert_eq!("[[1.0, 2.5], [-3.0, 0.1]]", a.view_mut().to_string());
                assert_eq!(
                    "[[1.0, -3.0], [2.5, 0.1]]",
                    a.view().transpose().to_string()
                );
                let v = |shape: &[usize]| FlintNDVec::<$T>::full(2.into(), shape).unwrap();
                assert_eq!("2.0", v(&[]).to_string());
                assert_eq!("[2.0, 2.0]", v(&[2]).to_string());
                assert_eq!("[[[2.0], [2.0]]]", v(&[1, 2, 1]).to_string());
                assert_eq!("[]", v(&[0, 3]).to_string());
                assert_eq!("[[], []]", v(&[2, 0]).to_string());
            }
        };
    }

    fmt_tests!(test_display_f32, f32);
    fmt_tests!(test_display_f64, f64);
}
