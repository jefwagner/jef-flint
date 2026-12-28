//! `jef_flint.flint_array`, the core's `FlintNDVec<f64>` as a Python type.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use jef_flint::{AxisIndex, FlintND, FlintNDVec};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PySlice, PyTuple};

use crate::functions::{docstring, logarithm, with_argument};
use crate::list::array_from_list;
use crate::operand::{self, Arithmetic, Binary, Operand, binary, compare, power};
use crate::reduce::{Options, Reduction, reduce};
use crate::select::{ArrayKey, Selection, does_not_fit, wrong_index};
use crate::{export, numpy, pickle};

/// Arrays with more elements than this print only their shape.
const MAX_PRINTED: usize = 100;

/// An n-dimensional array of rounded floating-point intervals.
///
/// Make one with `flint_array.from_numpy(x)`, which puts an interval around
/// each number, with `flint_array.from_list([1, 0.5])`, or with
/// `flint_array.from_bounds(lb, ub)`.
///
/// Arithmetic and comparison are elementwise, with numpy's broadcasting. The other
/// operand can be a flint, a number, a numpy array or a list.
///
/// Slices are copies: assigning to one does not change the array it came from. `a += b`
/// makes a new array too, which is bigger if `b` is. `a.copy()` gives an independent
/// copy, and arrays can be pickled.
///
/// Masks, integer arrays, lists and None work as an index, as in numpy:
/// `a[a > 0]` has the elements that are certainly above 0. If an index has a place
/// twice, as in `a[[0, 0]] += 1`, it changes only once.
#[pyclass(name = "flint_array", module = "jef_flint", frozen)]
// Every write goes through `Arc::make_mut`, so whoever else holds the `Arc`,
// such as an exported numpy array, never sees a change. The lock is never held
// while Python code can run, so it can't block another thread for long.
pub struct PyFlintArray(Mutex<Arc<FlintNDVec<f64>>>);

impl PyFlintArray {
    pub fn new(data: Arc<FlintNDVec<f64>>) -> Self {
        PyFlintArray(Mutex::new(data))
    }

    pub fn from_core(array: FlintNDVec<f64>) -> Self {
        Self::new(Arc::new(array))
    }

    fn lock(&self) -> MutexGuard<'_, Arc<FlintNDVec<f64>>> {
        // a panic can't leave the data half written in a way that matters
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The data as it is now. Later writes don't change it.
    pub fn data(&self) -> Arc<FlintNDVec<f64>> {
        self.lock().clone()
    }

    /// Write to selected elements. Changes nothing if it fails.
    fn write(&self, to: &Selection, value: &Operand) -> PyResult<()> {
        let values = match value {
            Operand::Scalar(_) => None,
            Operand::Array(value) => {
                let shape = value.shape();
                // one element takes no array with axes, not even of length 1
                if !shape.can_be_assigned_to(to.shape) || (to.is_element && shape.ndim() > 0) {
                    return Err(does_not_fit(shape, to.shape));
                }
                if to.axis.is_some() || shape == to.shape {
                    None
                } else {
                    // Repeat the values, because a flat array can't tell how. As in numpy,
                    // leading axes of length 1 that are too many are dropped.
                    numpy::check_memory::<[f64; 2]>(to.shape)?;
                    let extra = shape.ndim().saturating_sub(to.shape.ndim());
                    let value = value.view().slice(&vec![AxisIndex::At(0); extra]);
                    let value = value.and_then(|value| value.broadcast_to(to.shape.dims()));
                    Some(value.expect("the shape was checked").to_nd_vec())
                }
            }
        };
        let mut data = self.lock();
        // copies the data if an export, or `value`, shares it
        let data = Arc::make_mut(&mut data);
        let places = &to.places;
        let (mut target, axis) = match to.axis {
            Some(axis) => (data.view_mut(), axis),
            None => (data.flat_view_mut(), 0),
        };
        let written = match (value, &values) {
            (Operand::Scalar(value), _) => target.fill_select(axis, places, *value),
            (Operand::Array(_), Some(values)) => {
                target.assign_select(axis, places, values.flat_view())
            }
            (Operand::Array(value), None) if to.axis.is_some() => {
                target.assign_select(axis, places, value.view())
            }
            (Operand::Array(value), None) => target.assign_select(axis, places, value.flat_view()),
        };
        written.ok_or_else(|| PyIndexError::new_err("the index is outside the array"))
    }

    fn operand(&self) -> Operand {
        Operand::Array(self.data())
    }
}

/// A Python index.
enum Key<'py> {
    /// Only integers, slices and `...`.
    Plain(Index),
    /// With arrays, lists or `None`.
    Array(ArrayKey<'py>),
}

/// What a plain index selects.
struct Index {
    axes: Vec<AxisIndex>,
    /// Whether it is one integer for each axis, and so selects a flint.
    is_element: bool,
}

impl<'py> Key<'py> {
    fn new(key: &Bound<'py, PyAny>, shape: &[usize]) -> PyResult<Self> {
        let items: Vec<Bound<'py, PyAny>> = match key.cast::<PyTuple>() {
            Ok(items) => items.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        if let Some(key) = ArrayKey::new(key, &items)? {
            return Ok(Key::Array(key));
        }
        let ellipses = items.iter().filter(|i| i.is_instance_of::<PyEllipsis>());
        let ellipses = ellipses.count();
        if ellipses > 1 {
            return Err(PyIndexError::new_err("an index can have only one '...'"));
        }
        let indexed = items.len() - ellipses;
        if indexed > shape.len() {
            return Err(PyIndexError::new_err(format!(
                "too many indices: the array has {} dimensions, but {indexed} were indexed",
                shape.len()
            )));
        }

        let mut axes = Vec::with_capacity(shape.len());
        for item in &items {
            if item.is_instance_of::<PyEllipsis>() {
                axes.resize(axes.len() + shape.len() - indexed, AxisIndex::All);
            } else {
                let axis = axes.len();
                axes.push(axis_index(item, axis, shape[axis])?);
            }
        }
        let is_element = ellipses == 0
            && axes.len() == shape.len()
            && axes.iter().all(|a| matches!(a, AxisIndex::At(_)));
        Ok(Key::Plain(Index { axes, is_element }))
    }
}

/// What an integer or slice takes from one axis, of length `dim`.
fn axis_index(item: &Bound<'_, PyAny>, axis: usize, dim: usize) -> PyResult<AxisIndex> {
    if let Ok(slice) = item.cast::<PySlice>() {
        let indices = slice.indices(dim as isize)?;
        let len = indices.slicelength;
        return Ok(AxisIndex::Slice {
            // Python can put the start of an empty slice outside the axis
            start: if len == 0 { 0 } else { indices.start as usize },
            step: indices.step,
            len,
        });
    }
    // bools and arrays of one integer would otherwise pass for integers
    let is_integer = !item.is_instance_of::<PyBool>()
        && !numpy::is_numpy_bool(item)?
        && !numpy::is_ndarray(item)?
        && item.hasattr("__index__")?;
    if !is_integer {
        return Err(wrong_index(item)?);
    }
    let outside = || {
        PyIndexError::new_err(format!(
            "index {item} is outside axis {axis}, which has length {dim}"
        ))
    };
    let index: isize = item.extract().map_err(|error: PyErr| {
        if error.is_instance_of::<PyOverflowError>(item.py()) {
            outside()
        } else {
            error
        }
    })?;
    let index = if index < 0 {
        index.checked_add_unsigned(dim).ok_or_else(outside)?
    } else {
        index
    };
    match usize::try_from(index) {
        Ok(index) if index < dim => Ok(AxisIndex::At(index)),
        _ => Err(outside()),
    }
}

/// What `index` selects from an array: a flint, or a new array.
fn select(array: &FlintNDVec<f64>, index: &Index) -> PyResult<Operand> {
    let view = array.view().slice(&index.axes);
    let view = view.ok_or_else(|| PyIndexError::new_err("the index is outside the array"))?;
    Ok(match view.get(&[]) {
        Some(element) if index.is_element => Operand::Scalar(element),
        _ => Operand::Array(Arc::new(view.to_nd_vec())),
    })
}

/// The shape that the arguments of `reshape` ask for.
fn new_shape(args: &Bound<'_, PyTuple>, size: usize) -> PyResult<Vec<usize>> {
    let dims: Vec<isize> = match args.len() {
        1 if !args.get_item(0)?.hasattr("__index__")? => args.get_item(0)?.extract()?,
        _ => args.extract()?,
    };
    let wrong = || {
        PyValueError::new_err(format!(
            "can't reshape an array of size {size} into the shape {args}"
        ))
    };
    let known = dims.iter().filter(|&&n| n != -1);
    let known = known.map(|&n| usize::try_from(n));
    let known: Vec<usize> = known.collect::<Result<_, _>>().map_err(|_| wrong())?;
    let missing = match dims.len() - known.len() {
        0 => 0, // not used
        1 => {
            let product = known.iter().try_fold(1_usize, |a, &b| a.checked_mul(b));
            match product {
                Some(product) if product > 0 && size.is_multiple_of(product) => size / product,
                _ => return Err(wrong()),
            }
        }
        _ => return Err(PyValueError::new_err("only one dimension can be -1")),
    };
    Ok(dims
        .iter()
        .map(|&n| usize::try_from(n).unwrap_or(missing))
        .collect())
}

#[pymethods]
impl PyFlintArray {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn py_new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Err(PyTypeError::new_err(
            "make a flint_array with flint_array.from_numpy(x), \
             flint_array.from_list(x) or flint_array.from_bounds(lb, ub)",
        ))
    }

    /// An array of intervals around the numbers in a numpy array.
    ///
    /// Floats are widened by one ULP of their own type on each side, because
    /// they may already have been rounded. Integers are exact up to 2**53.
    /// Takes float32, float64 and integer dtypes.
    #[staticmethod]
    #[pyo3(signature = (x, /))]
    fn from_numpy(x: &Bound<'_, PyAny>) -> PyResult<Self> {
        numpy::array_from_numbers(x).map(Self::from_core)
    }

    /// An array of the numbers in a list, where nested lists give more
    /// dimensions. Tuples count as lists.
    ///
    /// Each element is converted as `flint` does it, so in `[1, 0.1]` the 1 is
    /// exact and the 0.1 is widened.
    #[staticmethod]
    #[pyo3(signature = (x, /))]
    fn from_list(x: &Bound<'_, PyAny>) -> PyResult<Self> {
        match array_from_list(x)? {
            Some(array) => Ok(Self::from_core(array)),
            None => Err(PyTypeError::new_err(format!(
                "from_list() needs a list or tuple, not '{}'",
                x.get_type().name()?
            ))),
        }
    }

    /// An array with exactly these lower and upper bounds, from two float
    /// numpy arrays of the same shape.
    #[staticmethod]
    fn from_bounds(lb: &Bound<'_, PyAny>, ub: &Bound<'_, PyAny>) -> PyResult<Self> {
        numpy::array_from_bounds(lb, ub).map(Self::from_core)
    }

    // ---- Copying and pickling ----

    /// An independent copy: writing to one array doesn't change the other.
    ///
    /// This takes no time, whatever the size, because the two share their bounds at
    /// first. The first write to either then copies all the bounds.
    fn copy(&self) -> Self {
        Self::new(self.data())
    }

    fn __copy__(&self) -> Self {
        self.copy()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.copy()
    }

    fn __reduce_ex__<'py>(&self, py: Python<'py>, protocol: i64) -> PyResult<Bound<'py, PyTuple>> {
        pickle::reduce_array(py, self, protocol)
    }

    // ---- Export ----

    /// The lower bounds, as a read-only numpy array that is not a copy.
    ///
    /// It is a snapshot: assigning to the flint_array later doesn't change it.
    #[getter]
    fn lb<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        export::bounds_array(py, self.data(), false)
    }

    /// The upper bounds, as a read-only numpy array that is not a copy.
    ///
    /// It is a snapshot: assigning to the flint_array later doesn't change it.
    #[getter]
    fn ub<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        export::bounds_array(py, self.data(), true)
    }

    // Without this, numpy would take the array for a sequence of objects.
    #[pyo3(signature = (*_args, **_kwargs))]
    fn __array__(
        &self,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        Err(PyTypeError::new_err(
            "a flint_array can't be converted to one numpy array: use its bounds, .lb and .ub",
        ))
    }

    // numpy then leaves operators with its arrays and scalars to this class.
    #[classattr]
    fn __array_ufunc__() -> Option<Py<PyAny>> {
        None
    }

    // ---- Shape ----

    /// The length of each axis.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.data().shape().dims())
    }

    /// The number of axes.
    #[getter]
    fn ndim(&self) -> usize {
        self.data().ndim()
    }

    /// The number of elements.
    #[getter]
    fn size(&self) -> usize {
        self.data().size()
    }

    fn __len__(&self) -> PyResult<usize> {
        let shape = self.data().shape();
        let first = shape.dims().first().copied();
        first.ok_or_else(|| PyTypeError::new_err("a 0-dimensional flint_array has no len()"))
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyValueError::new_err(
            "the truth value of a flint_array is ambiguous: compare it, and use .all() or \
             .any() on the result",
        ))
    }

    /// A copy with another shape, given as ints or as one tuple. One of them
    /// can be -1, and is then worked out from the size.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let data = self.data();
        let size = data.size();
        let dims = new_shape(shape, size)?;
        if dims.len() > jef_flint::MAX_DIMS {
            return Err(PyValueError::new_err(format!(
                "arrays have at most {} dimensions, not {}",
                jef_flint::MAX_DIMS,
                dims.len()
            )));
        }
        let array = FlintNDVec::clone(&data).reshape(&dims);
        array.map(Self::from_core).ok_or_else(|| {
            PyValueError::new_err(format!(
                "can't reshape an array of size {size} into the shape {}",
                numpy::shape_text(&dims)
            ))
        })
    }

    /// A copy with the axes in reverse order.
    #[getter(T)]
    fn transposed(&self) -> Self {
        Self::from_core(self.data().view().transpose().to_nd_vec())
    }

    fn __repr__(&self) -> String {
        let data = self.data();
        if data.size() > MAX_PRINTED {
            let shape = data.shape();
            format!("<flint_array of shape {}>", numpy::shape_text(shape.dims()))
        } else {
            data.to_string()
        }
    }

    // ---- Indexing ----

    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let data = self.data();
        let selected = match Key::new(key, data.shape().dims())? {
            Key::Plain(index) => select(&data, &index)?,
            Key::Array(key) => key.read(data)?,
        };
        selected.into_python(key.py())
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // Everything that can fail or call Python comes before the write.
        let shape = self.data().shape();
        let key = Key::new(key, shape.dims())?;
        let Some(value) = Operand::new(value)? else {
            return Err(PyTypeError::new_err(format!(
                "can't assign '{}' to a flint_array",
                value.get_type().name()?
            )));
        };
        let index = match key {
            Key::Plain(index) => index,
            Key::Array(key) => return self.write(&key.selection(shape)?, &value),
        };
        let outside = || PyIndexError::new_err("the index is outside the array");
        let mut data = self.lock();
        if let Operand::Array(value) = &value {
            let target = data.view().slice(&index.axes).ok_or_else(outside)?;
            let (from, to) = (value.shape(), target.shape());
            // one element takes no array with axes, not even of length 1
            if !from.can_be_assigned_to(to) || (index.is_element && from.ndim() > 0) {
                return Err(does_not_fit(from, to));
            }
        }
        // copies the data if an export, or `value`, shares it
        let mut target = Arc::make_mut(&mut data).view_mut();
        let mut target = target.slice_mut(&index.axes).ok_or_else(outside)?;
        match value {
            Operand::Scalar(value) => target.fill(value),
            Operand::Array(value) => target.assign(value.view()),
        }
        Ok(())
    }

    fn __iter__(&self) -> PyResult<PyFlintArrayIterator> {
        if self.data().ndim() == 0 {
            return Err(PyTypeError::new_err(
                "can't iterate over a 0-dimensional flint_array",
            ));
        }
        Ok(PyFlintArrayIterator {
            array: self.data(),
            next: 0,
        })
    }

    // Equality means overlap, which isn't transitive, so no useful hash can
    // agree with it.
    #[classattr]
    const __hash__: Option<Py<PyAny>> = None;

    // ---- Arithmetic ----

    // Shares the data until one of the two is written to.
    fn __pos__(&self) -> Self {
        Self::new(self.data())
    }

    fn __neg__(&self) -> Self {
        Self::from_core(-self.data().view())
    }

    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Add, self.operand(), other, false)
    }

    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Add, self.operand(), other, true)
    }

    fn __sub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Sub, self.operand(), other, false)
    }

    fn __rsub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Sub, self.operand(), other, true)
    }

    fn __mul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Mul, self.operand(), other, false)
    }

    fn __rmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Mul, self.operand(), other, true)
    }

    fn __truediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Div, self.operand(), other, false)
    }

    fn __rtruediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Div, self.operand(), other, true)
    }

    fn __matmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        operand::matmul(self.operand(), other, false)
    }

    fn __rmatmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        operand::matmul(self.operand(), other, true)
    }

    fn __pow__<'py>(
        &self,
        exponent: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        power(self.operand(), exponent, modulo, false)
    }

    fn __rpow__<'py>(
        &self,
        base: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        power(self.operand(), base, modulo, true)
    }

    fn __abs__(&self) -> Self {
        Self::from_core(self.data().abs())
    }

    // ---- Elementary functions ----
    //
    // PyO3 takes the methods of a class from one block and doesn't expand macros
    // in it, so they are written out.

    #[doc = docstring!(sqrt)]
    fn sqrt(&self) -> Self {
        Self::from_core(self.data().sqrt())
    }

    #[doc = docstring!(cbrt)]
    fn cbrt(&self) -> Self {
        Self::from_core(self.data().cbrt())
    }

    #[doc = docstring!(exp)]
    fn exp(&self) -> Self {
        Self::from_core(self.data().exp())
    }

    #[doc = docstring!(exp2)]
    fn exp2(&self) -> Self {
        Self::from_core(self.data().exp2())
    }

    #[doc = docstring!(expm1)]
    fn expm1(&self) -> Self {
        Self::from_core(self.data().exp_m1())
    }

    #[doc = docstring!(log2)]
    fn log2(&self) -> Self {
        Self::from_core(self.data().log2())
    }

    #[doc = docstring!(log10)]
    fn log10(&self) -> Self {
        Self::from_core(self.data().log10())
    }

    #[doc = docstring!(log1p)]
    fn log1p(&self) -> Self {
        Self::from_core(self.data().ln_1p())
    }

    #[doc = docstring!(sin)]
    fn sin(&self) -> Self {
        Self::from_core(self.data().sin())
    }

    #[doc = docstring!(cos)]
    fn cos(&self) -> Self {
        Self::from_core(self.data().cos())
    }

    #[doc = docstring!(tan)]
    fn tan(&self) -> Self {
        Self::from_core(self.data().tan())
    }

    #[doc = docstring!(asin)]
    fn asin(&self) -> Self {
        Self::from_core(self.data().asin())
    }

    #[doc = docstring!(acos)]
    fn acos(&self) -> Self {
        Self::from_core(self.data().acos())
    }

    #[doc = docstring!(atan)]
    fn atan(&self) -> Self {
        Self::from_core(self.data().atan())
    }

    #[doc = docstring!(sinh)]
    fn sinh(&self) -> Self {
        Self::from_core(self.data().sinh())
    }

    #[doc = docstring!(cosh)]
    fn cosh(&self) -> Self {
        Self::from_core(self.data().cosh())
    }

    #[doc = docstring!(tanh)]
    fn tanh(&self) -> Self {
        Self::from_core(self.data().tanh())
    }

    #[doc = docstring!(asinh)]
    fn asinh(&self) -> Self {
        Self::from_core(self.data().asinh())
    }

    #[doc = docstring!(acosh)]
    fn acosh(&self) -> Self {
        Self::from_core(self.data().acosh())
    }

    #[doc = docstring!(atanh)]
    fn atanh(&self) -> Self {
        Self::from_core(self.data().atanh())
    }

    #[doc = docstring!(log)]
    #[pyo3(signature = (base=None))]
    fn log<'py>(
        &self,
        py: Python<'py>,
        base: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        logarithm(self.operand(), base, py)
    }

    #[doc = docstring!(atan2)]
    #[pyo3(signature = (x, /))]
    fn atan2<'py>(&self, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        with_argument(Binary::Atan2, self.operand(), x)
    }

    #[doc = docstring!(hypot)]
    #[pyo3(signature = (y, /))]
    fn hypot<'py>(&self, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        with_argument(Binary::Hypot, self.operand(), y)
    }

    // ---- Reductions ----

    /// The sum of all elements, or the sums along an axis or a tuple of axes.
    ///
    /// The interval contains the exact sum, and stays narrow however many elements
    /// there are: adding them with + would widen it at every step. The sum of no
    /// elements is exactly 0.
    ///
    /// keepdims keeps the axes that were summed, with length 1. dtype and out are
    /// only there for np.sum, and must be None.
    #[pyo3(signature = (axis=None, *, keepdims=false, dtype=None, out=None))]
    fn sum<'py>(
        &self,
        py: Python<'py>,
        axis: Option<&Bound<'py, PyAny>>,
        keepdims: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = Options {
            axis,
            keepdims,
            dtype,
            out,
        };
        reduce(Reduction::Sum, &self.data(), options)?.into_python(py)
    }

    /// The product of all elements, or the products along an axis or a tuple of axes.
    ///
    /// Every multiplication widens the interval a little. The product of no
    /// elements is exactly 1. The arguments are those of sum.
    #[pyo3(signature = (axis=None, *, keepdims=false, dtype=None, out=None))]
    fn prod<'py>(
        &self,
        py: Python<'py>,
        axis: Option<&Bound<'py, PyAny>>,
        keepdims: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = Options {
            axis,
            keepdims,
            dtype,
            out,
        };
        reduce(Reduction::Prod, &self.data(), options)?.into_python(py)
    }

    /// The dot product with another array or a list, or the matrix product: the same as
    /// a @ b, for at most two dimensions.
    ///
    /// Two arrays with one axis give a flint. The interval contains the exact result, and
    /// stays narrow however many products are added up. For stacks of matrices use @,
    /// because numpy's dot combines their axes in another way.
    #[pyo3(signature = (other, /))]
    fn dot<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        operand::dot(self.operand(), other)
    }

    /// The mean of all elements, or the means along an axis or a tuple of axes.
    ///
    /// This is the sum, divided by the number of elements. The mean of no elements
    /// is [-inf, inf], like flint(0) / 0. The arguments are those of sum.
    #[pyo3(signature = (axis=None, *, keepdims=false, dtype=None, out=None))]
    fn mean<'py>(
        &self,
        py: Python<'py>,
        axis: Option<&Bound<'py, PyAny>>,
        keepdims: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = Options {
            axis,
            keepdims,
            dtype,
            out,
        };
        reduce(Reduction::Mean, &self.data(), options)?.into_python(py)
    }

    /// The minimum of all elements, or the minima along an axis or a tuple of axes.
    ///
    /// The interval has the smallest lower bound and the smallest upper bound, so it
    /// contains the true minimum. It needn't be one of the elements: the minimum of
    /// [0, 4] and [1, 2] is [0, 2]. Python's own min(a) does pick an element, which
    /// may not contain the true minimum. NaN if any element is. The arguments are
    /// those of sum.
    #[pyo3(signature = (axis=None, *, keepdims=false, dtype=None, out=None))]
    fn min<'py>(
        &self,
        py: Python<'py>,
        axis: Option<&Bound<'py, PyAny>>,
        keepdims: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = Options {
            axis,
            keepdims,
            dtype,
            out,
        };
        reduce(Reduction::Min, &self.data(), options)?.into_python(py)
    }

    /// The maximum of all elements, or the maxima along an axis or a tuple of axes.
    ///
    /// The interval has the largest lower bound and the largest upper bound, so it
    /// contains the true maximum. It needn't be one of the elements: the maximum of
    /// [0, 4] and [1, 2] is [1, 4]. Python's own max(a) does pick an element, which
    /// may not contain the true maximum. NaN if any element is. The arguments are
    /// those of sum.
    #[pyo3(signature = (axis=None, *, keepdims=false, dtype=None, out=None))]
    fn max<'py>(
        &self,
        py: Python<'py>,
        axis: Option<&Bound<'py, PyAny>>,
        keepdims: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = Options {
            axis,
            keepdims,
            dtype,
            out,
        };
        reduce(Reduction::Max, &self.data(), options)?.into_python(py)
    }

    // ---- Comparison ----

    fn __richcmp__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        compare(op, self.operand(), other)
    }
}

/// Iterates over the first axis of an array, as it was when iteration began.
#[pyclass(name = "_flint_array_iterator", module = "jef_flint")]
pub struct PyFlintArrayIterator {
    array: Arc<FlintNDVec<f64>>,
    next: usize,
}

#[pymethods]
impl PyFlintArrayIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if self.next >= self.array.shape().dims()[0] {
            return Ok(None);
        }
        let index = Index {
            axes: vec![AxisIndex::At(self.next)],
            is_element: self.array.ndim() == 1,
        };
        self.next += 1;
        select(&self.array, &index)?.into_python(py).map(Some)
    }
}
