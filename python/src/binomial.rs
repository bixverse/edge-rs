//! edgeR 5.0's binomial quasi-likelihood chain: `binQLFit` and `binQLFTest`.
//!
//! The fit object keeps both count matrices and the design, because the F-test
//! refits the null model and needs them again.

use edge_rs::binomial::{
    BinInput, BinQlFit, BinQlParams, bin_ql_fit as ql_fit, bin_ql_ftest as ql_ftest,
};
use edge_rs::glm::test::Tested;
use edge_rs::glm::threshold::FTestThreshold;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::core::rows;
use crate::{EdgeErr, mat};

//////////////
// BinQLFit //
//////////////

/// A fitted quasi-likelihood binomial GLM, edgeR's `DGEBIN`.
#[pyclass(frozen, name = "BinQLFit", module = "edge_rs._edge_rs")]
pub struct BinQlFitPy {
    /// The fit.
    fit: BinQlFit,
    /// Successes the fit ran on, row-major `n_genes * n_samples`.
    successes: Vec<f64>,
    /// Failures, same shape.
    failures: Vec<f64>,
    /// Number of features.
    n_genes: usize,
    /// Number of samples.
    n_samples: usize,
    /// Design, row-major `n_samples * n_coef`.
    design: Vec<f64>,
    /// Number of design columns.
    n_coef: usize,
    /// Design column names, empty when the design had none.
    coef_names: Vec<String>,
}

impl BinQlFitPy {
    /// The counts and design the fit was made from.
    ///
    /// ### Returns
    ///
    /// A borrowed input.
    fn input(&self) -> BinInput<'_, f64> {
        BinInput {
            successes: &self.successes,
            failures: &self.failures,
            n_genes: self.n_genes,
            n_samples: self.n_samples,
            design: &self.design,
            n_coef: self.n_coef,
        }
    }
}

#[pymethods]
impl BinQlFitPy {
    /// Number of features.
    #[getter]
    fn n_genes(&self) -> usize {
        self.n_genes
    }

    /// Number of samples.
    #[getter]
    fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Number of design columns.
    #[getter]
    fn n_coef(&self) -> usize {
        self.n_coef
    }

    /// Design column names, empty when the design had none.
    #[getter]
    fn coef_names(&self) -> Vec<String> {
        self.coef_names.clone()
    }

    /// `(n_genes, n_coef)` coefficients on the natural log-odds scale, shrunk
    /// by the prior count.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat(
            py,
            self.fit.fit.coefficients.clone(),
            self.n_genes,
            self.n_coef,
        )
    }

    /// `(n_genes, n_samples)` fitted proportions.
    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat(
            py,
            self.fit.fit.fitted.clone(),
            self.n_genes,
            self.n_samples,
        )
    }

    /// Residual deviance per feature.
    #[getter]
    fn deviance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fit.fit.deviance.clone().into_pyarray(py)
    }

    /// Adjusted residual degrees of freedom per feature.
    #[getter]
    fn df_residual_adj<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fit.df_residual_adj.clone().into_pyarray(py)
    }

    /// Posterior quasi-likelihood dispersion per feature.
    #[getter]
    fn s2_post<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fit.s2_post.clone().into_pyarray(py)
    }

    /// Prior quasi-likelihood dispersion, length one or one per feature.
    #[getter]
    fn s2_prior<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fit.s2_prior.clone().into_pyarray(py)
    }

    /// Prior degrees of freedom, length one or one per feature.
    #[getter]
    fn df_prior<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fit.df_prior.clone().into_pyarray(py)
    }

    /// Average log2-CPM of the coverage per feature.
    #[getter]
    fn ave_log_cpm<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fit.ave_log_cpm.clone().into_pyarray(py)
    }

    /// Median prior quasi-dispersion.
    #[getter]
    fn average_ql_dispersion(&self) -> f64 {
        self.fit.average_ql_dispersion
    }

    /// Short summary.
    fn __repr__(&self) -> String {
        format!(
            "BinQLFit(n_genes={}, n_samples={}, n_coef={})",
            self.n_genes, self.n_samples, self.n_coef
        )
    }
}

///////////////
// Functions //
///////////////

/// edgeR's `binQLFit`.
///
/// ### Params
///
/// * `successes` - `(n_genes, n_samples)` first counts of each pair
/// * `failures` - Second counts, same shape
/// * `design` - `(n_samples, n_coef)` design
/// * `abundance_trend` - Trend the prior on the average log-CPM
/// * `robust` - Robust empirical Bayes squeezing
/// * `prior_count` - Prior count for the reported coefficients
/// * `coef_names` - Design column names, possibly empty
///
/// ### Returns
///
/// The [`BinQlFitPy`].
#[pyfunction]
#[pyo3(signature = (successes, failures, design, abundance_trend, robust, prior_count, coef_names))]
#[allow(clippy::too_many_arguments)]
pub fn bin_ql_fit<'py>(
    py: Python<'py>,
    successes: PyReadonlyArray2<'py, f64>,
    failures: PyReadonlyArray2<'py, f64>,
    design: PyReadonlyArray2<'py, f64>,
    abundance_trend: bool,
    robust: bool,
    prior_count: f64,
    coef_names: Vec<String>,
) -> PyResult<BinQlFitPy> {
    let (y, n_genes, n_samples) = rows(&successes)?;
    let (z, _, _) = rows(&failures)?;
    let (design, _, n_coef) = rows(&design)?;
    let input = BinInput {
        successes: y,
        failures: z,
        n_genes,
        n_samples,
        design,
        n_coef,
    };
    let params = BinQlParams::new(abundance_trend, robust, prior_count);
    let fit = py
        .detach(|| ql_fit(&input, Some(params)))
        .map_err(EdgeErr::from)?;
    Ok(BinQlFitPy {
        fit,
        successes: y.to_vec(),
        failures: z.to_vec(),
        n_genes,
        n_samples,
        design: design.to_vec(),
        n_coef,
        coef_names,
    })
}

/// edgeR's `binQLFTest`.
///
/// ### Params
///
/// * `fit` - The [`BinQlFitPy`]
/// * `coef` - 0-based design columns to drop from the null
/// * `contrast` - Column-major `n_coef * n_contrasts` weights; wins over `coef`
/// * `n_contrasts` - Contrast columns
/// * `lor` - Log2 odds-ratio threshold, one value or one per tested
///   coefficient. All zero is the point null.
/// * `upshot` - UPSHOT rather than TREAT under a threshold
///
/// ### Returns
///
/// Dict of `log_or` (`(n_genes, df_test)`), `log_cpm`, `f_stat`, `p_value`
/// and `df_total` per feature, and the scalar `df_test`.
#[pyfunction]
#[pyo3(signature = (fit, coef, contrast, n_contrasts, lor, upshot))]
pub fn bin_ql_ftest<'py>(
    py: Python<'py>,
    fit: &BinQlFitPy,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    n_contrasts: usize,
    lor: Vec<f64>,
    upshot: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let tested = match (contrast, coef) {
        (Some(values), _) => Tested::Contrast {
            values,
            n_contrasts,
        },
        (None, Some(coef)) => Tested::Coef(coef),
        (None, None) => {
            return Err(PyValueError::new_err(
                "the binomial QL F-test needs either `coef` or `contrast`",
            ));
        }
    };
    let threshold = lor
        .iter()
        .any(|v| *v != 0.0)
        .then(|| FTestThreshold::new(lor, upshot));
    let test = py
        .detach(|| ql_ftest(&fit.input(), &fit.fit, &tested, threshold.as_ref()))
        .map_err(EdgeErr::from)?;

    let out = PyDict::new(py);
    out.set_item("log_or", mat(py, test.log_or, fit.n_genes, test.df_test)?)?;
    out.set_item("log_cpm", fit.fit.ave_log_cpm.clone().into_pyarray(py))?;
    out.set_item("f_stat", test.f_stat.into_pyarray(py))?;
    out.set_item("p_value", test.p_value.into_pyarray(py))?;
    out.set_item("df_total", test.df_total.into_pyarray(py))?;
    out.set_item("df_test", test.df_test)?;
    Ok(out)
}
