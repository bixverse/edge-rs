//! Quasi-likelihood binomial fits and F tests: edgeR's `binQLFit` and
//! `binQLFTest`.
//!
//! The genewise deviance is adjusted for leverage and for the small-count bias
//! of the binomial deviance (exact moments below 20 trials, the Poisson
//! Chebyshev fits above), then squeezed by limma's `squeezeVar` against the
//! average log-CPM of the coverage. The F test shares its TREAT and UPSHOT
//! machinery with the negative binomial `glm_ql_ftest`.
//!
//! ### References
//!
//! Lund, Nettleton, McCarthy and Smyth, SAGMB 11(5), 2012 (QL F test).
//! Chen, Lun and Smyth, F1000Research 5:1438, 2016 (adjusted deviance).

use rayon::prelude::*;

use crate::binomial::fit::{
    BinFit, BinInput, check_prior_count, fit_prepared, prepare, shrink, unit_deviance, validate,
};
use crate::core::expression::ave_log_cpm;
use crate::glm::test::Tested;
use crate::glm::threshold::{FTestThreshold, ThresholdProblem, threshold_ftest};
use crate::limma::lm_fit::rank_revealing_qr;
use crate::limma::squeeze_var::{SqueezeVarParams, squeeze_var};
use crate::numeric::gamma::ln_gamma;
use crate::numeric::stats::median;
use crate::prelude::*;
use crate::ql::chebyshev::{pois_alpha, pois_kappa};
use crate::utils::design::{contrast_as_coef, drop_columns, gather_rows};

////////////
// Consts //
////////////

/// Expected count below which a binomial observation carries no deviance or
/// degrees of freedom. edgeR's `low_bound_bin`.
const MIN_BIN_MEAN: f64 = 1e-10;

/// Trials below which the deviance moments are summed exactly.
const EXACT_MAX_TRIALS: i64 = 20;

/// Expected count below which the deviance moments are summed exactly.
const EXACT_MAX_MEAN: f64 = 3.0;

/// Residual leverage below which an observation is treated as fitted exactly
/// and dropped from the adjusted deviance and degrees of freedom. edgeR's
/// `thresholdzero`.
const MIN_RESIDUAL_LEVERAGE: f64 = 1e-4;

/// Prior count for the average log-CPM covariate, as `aveLogCPM.PCList`.
const AVE_LOG_CPM_PRIOR: f64 = 2.0;

///////////
// Types //
///////////

/// Settings for [`bin_ql_fit`].
#[derive(Clone, Copy, Debug)]
pub struct BinQlParams {
    /// Trend the prior quasi-dispersion on the average log-CPM of the coverage.
    pub abundance_trend: bool,
    /// Robust empirical Bayes, so outlier genes get their own prior df.
    pub robust: bool,
    /// Prior count for the reported coefficients; see [`bin_fit`].
    ///
    /// [`bin_fit`]: crate::binomial::fit::bin_fit
    pub prior_count: f64,
}

impl BinQlParams {
    /// Builds the settings.
    ///
    /// ### Params
    ///
    /// * `abundance_trend` - Trend the prior on abundance
    /// * `robust` - Robust empirical Bayes
    /// * `prior_count` - Prior count for the reported coefficients
    ///
    /// ### Returns
    ///
    /// The settings.
    pub fn new(abundance_trend: bool, robust: bool, prior_count: f64) -> Self {
        Self {
            abundance_trend,
            robust,
            prior_count,
        }
    }
}

impl Default for BinQlParams {
    /// edgeR's defaults: trended, robust, prior count 1.
    fn default() -> Self {
        Self::new(true, true, 1.0)
    }
}

/// A quasi-likelihood binomial fit.
#[derive(Clone, Debug)]
pub struct BinQlFit {
    /// The underlying GLM fit.
    pub fit: BinFit,
    /// Average log2-CPM of the coverage per gene.
    pub ave_log_cpm: Vec<f64>,
    /// Leverage- and bias-adjusted residual degrees of freedom per gene.
    pub df_residual_adj: Vec<f64>,
    /// Adjusted deviance per gene.
    pub deviance_adj: Vec<f64>,
    /// Prior degrees of freedom: one value, or one per gene when robust.
    pub df_prior: Vec<f64>,
    /// Prior quasi-dispersion: one value, or one per gene when trended.
    pub s2_prior: Vec<f64>,
    /// Posterior quasi-dispersion per gene.
    pub s2_post: Vec<f64>,
    /// Median prior quasi-dispersion.
    pub average_ql_dispersion: f64,
}

/// A quasi-likelihood binomial F test.
#[derive(Clone, Debug)]
pub struct BinQlTest {
    /// Log2 odds ratio per gene and tested coefficient, row-major
    /// `n_genes * df_test`, from the shrunk coefficients.
    pub log_or: Vec<f64>,
    /// F statistic per gene. Under a threshold, the upper F quantile of the
    /// threshold p-value.
    pub f_stat: Vec<f64>,
    /// P-value per gene.
    pub p_value: Vec<f64>,
    /// Numerator degrees of freedom: the number of tested coefficients.
    pub df_test: usize,
    /// Denominator degrees of freedom per gene.
    pub df_total: Vec<f64>,
}

/////////////
// Weights //
/////////////

/// Binomial probability mass.
///
/// ### Params
///
/// * `k` - Successes
/// * `n` - Trials
/// * `p` - Success probability, strictly inside `(0, 1)`
///
/// ### Returns
///
/// `P(X = k)` for `X ~ Binomial(n, p)`.
fn binom_pmf(k: f64, n: f64, p: f64) -> f64 {
    (ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0)
        + k * p.ln()
        + (n - k) * (-p).ln_1p())
    .exp()
}

/// Bias weights for one binomial observation, edgeR's
/// `compute_weight_binomial`.
///
/// ### Params
///
/// * `mu` - Fitted proportion
/// * `trials` - Number of trials, truncated to an integer as edgeR does
///
/// ### Returns
///
/// `(alpha, kappa)`: the deviance scale and the degrees-of-freedom weight. Both
/// zero for fewer than two trials or a vanishing expected count.
pub(crate) fn binomial_weight(mu: f64, trials: f64) -> (f64, f64) {
    let m = trials as i64;
    let pp = mu.min(1.0 - mu);
    let mean = pp * m as f64;
    if mean < MIN_BIN_MEAN || m < 2 {
        return (0.0, 0.0);
    }
    if m >= EXACT_MAX_TRIALS || mean >= EXACT_MAX_MEAN {
        return (pois_alpha(mean), pois_kappa(mean));
    }

    let mf = m as f64;
    let dev_at = |k: i64| -> f64 {
        let kf = k as f64;
        match k {
            0 => 2.0 * mf * (1.0 / (1.0 - pp)).ln(),
            k if k == m => 2.0 * mf * (1.0 / pp).ln(),
            _ => 2.0 * (kf * (kf / mean).ln() + (mf - kf) * ((mf - kf) / (mf - mean)).ln()),
        }
    };
    let terms: Vec<(f64, f64)> = (0..=m)
        .map(|k| (binom_pmf(k as f64, mf, pp), dev_at(k)))
        .collect();
    // edgeR adds the two end points first; keep the order so the sums round alike.
    let order = std::iter::once(0)
        .chain(std::iter::once(m as usize))
        .chain(1..m as usize);
    let mean_dev: f64 = order.clone().map(|k| terms[k].0 * terms[k].1).sum();
    let var_dev: f64 = order
        .map(|k| terms[k].0 * (terms[k].1 - mean_dev) * (terms[k].1 - mean_dev))
        .sum();
    (
        2.0 * mean_dev / var_dev,
        2.0 * mean_dev * mean_dev / var_dev,
    )
}

/// Leverages of `sqrt(w) X` by the rank-revealing QR `qr_hat` uses.
///
/// ### Params
///
/// * `design` - Row-major `n_samples * n_coef`
/// * `sw` - Square-root working weights
/// * `n_coef` - Number of coefficients
/// * `a` - Scratch, `n_samples * n_coef`
/// * `hh` - Scratch, `n_samples * n_coef`
/// * `out` - Destination for the leverages
fn leverages(
    design: &[f64],
    sw: &[f64],
    n_coef: usize,
    a: &mut [f64],
    hh: &mut [f64],
    out: &mut [f64],
) {
    let n = sw.len();
    let mut col_norm = vec![0.0; n_coef];
    for (j, norm) in col_norm.iter_mut().enumerate() {
        let mut sq = 0.0;
        for i in 0..n {
            let v = design[i * n_coef + j] * sw[i];
            a[j * n + i] = v;
            sq += v * v;
        }
        *norm = sq.sqrt();
    }
    let mut tau = vec![0.0; n_coef];
    let mut r = vec![0.0; n_coef * n_coef];
    let mut est = Vec::with_capacity(n_coef);
    let rank = rank_revealing_qr(
        a, None, hh, &mut tau, &col_norm, &mut r, &mut est, n, n, n_coef, true,
    );

    // h_i = sum_k Q[i, k]^2 over the first `rank` columns of Q = H_0 ... H_{r-1}.
    out.iter_mut().for_each(|h| *h = 0.0);
    let mut q = vec![0.0; n];
    for k in 0..rank {
        q.iter_mut().for_each(|v| *v = 0.0);
        q[k] = 1.0;
        for j in (0..rank).rev() {
            let base = j * n;
            let dot: f64 = (j..n).map(|i| hh[base + i] * q[i]).sum();
            let factor = dot * tau[j];
            for i in j..n {
                q[i] -= factor * hh[base + i];
            }
        }
        for (h, v) in out.iter_mut().zip(&q) {
            *h += v * v;
        }
    }
}

/// Adjusted deviance and degrees of freedom for one gene.
///
/// ### Params
///
/// * `prop` - Proportions
/// * `mu` - Fitted proportions
/// * `coverage` - Coverage, which is also the binomial weight
/// * `design` - Row-major design
/// * `n_coef` - Number of coefficients
///
/// ### Returns
///
/// `(deviance_adj, df_adj)`.
fn adjust_one_gene(
    prop: &[f64],
    mu: &[f64],
    coverage: &[f64],
    design: &[f64],
    n_coef: usize,
) -> (f64, f64) {
    let n = prop.len();
    let sw: Vec<f64> = mu
        .iter()
        .zip(coverage)
        .map(|(m, c)| (c * m * (1.0 - m)).sqrt())
        .collect();
    let mut a = vec![0.0; n * n_coef];
    let mut hh = vec![0.0; n * n_coef];
    let mut h = vec![0.0; n];
    leverages(design, &sw, n_coef, &mut a, &mut hh, &mut h);

    let mut dev = 0.0;
    let mut df = 0.0;
    for i in 0..n {
        let (alpha, kappa) = binomial_weight(mu[i], coverage[i]);
        let mut unit = unit_deviance(prop[i], mu[i]);
        let mut resid = 1.0 - h[i];
        if resid < MIN_RESIDUAL_LEVERAGE {
            unit = 0.0;
            resid = 0.0;
        }
        dev += unit * alpha * coverage[i];
        if coverage[i] > 0.5 {
            df += resid * kappa;
        }
    }
    (dev.max(0.0), df)
}

/////////
// Fit //
/////////

/// Quasi-likelihood binomial fit per gene, edgeR's `binQLFit`.
///
/// ### Params
///
/// * `input` - Paired counts and design
/// * `params` - Settings, or `None` for edgeR's defaults
///
/// ### Returns
///
/// The fit, or [`EdgeErrors`] for bad shapes, negative counts, a rank
/// deficient design or a failed empirical Bayes step.
///
/// ### References
///
/// Chen and Smyth, edgeR 5.0 (`binQLFit`)
pub fn bin_ql_fit<T: EdgeFloat>(
    input: &BinInput<'_, T>,
    params: Option<BinQlParams>,
) -> Result<BinQlFit, EdgeErrors> {
    let params = params.unwrap_or_default();
    validate(input)?;
    check_prior_count(params.prior_count)?;
    let BinInput {
        n_genes,
        n_samples,
        design,
        n_coef,
        ..
    } = *input;

    let zero = Recycled::scalar(0.0);
    let p = prepare(input.successes, input.failures, n_samples, 0.0);
    let mut fit = fit_prepared(&p.prop, &p.coverage, &zero, input)?;

    let (deviance_adj, df_residual_adj): (Vec<f64>, Vec<f64>) = (0..n_genes)
        .into_par_iter()
        .map(|gene| {
            let row = gene * n_samples..(gene + 1) * n_samples;
            adjust_one_gene(
                &p.prop[row.clone()],
                &fit.fitted[row.clone()],
                &p.coverage[row],
                design,
                n_coef,
            )
        })
        .unzip();
    let s2: Vec<f64> = deviance_adj
        .iter()
        .zip(&df_residual_adj)
        .map(|(d, f)| {
            if *f < MIN_RESIDUAL_LEVERAGE {
                0.0
            } else {
                d / f
            }
        })
        .collect();

    let mut lib_size = vec![0.0; n_samples];
    for row in p.coverage.chunks_exact(n_samples) {
        for (l, c) in lib_size.iter_mut().zip(row) {
            *l += c;
        }
    }
    let ave = ave_log_cpm(
        &p.coverage,
        n_genes,
        n_samples,
        Some(&lib_size),
        None,
        AVE_LOG_CPM_PRIOR,
        Some(&Recycled::scalar(0.0)),
    )?;

    let squeezed = squeeze_var(
        &s2,
        &df_residual_adj,
        params.abundance_trend.then_some(ave.as_slice()),
        Some(SqueezeVarParams {
            robust: params.robust,
            legacy: Some(false),
            ..Default::default()
        }),
    )?;

    shrink(&mut fit, input, &zero, params.prior_count)?;
    Ok(BinQlFit {
        fit,
        ave_log_cpm: ave,
        df_residual_adj,
        deviance_adj,
        df_prior: squeezed.df_prior,
        average_ql_dispersion: median(&squeezed.var_prior),
        s2_prior: squeezed.var_prior,
        s2_post: squeezed.var_post,
    })
}

//////////
// Test //
//////////

/// Quasi-likelihood binomial F test, edgeR's `binQLFTest`.
///
/// ### Params
///
/// * `input` - The counts and design the fit was made from
/// * `fit` - The fit from [`bin_ql_fit`]
/// * `tested` - Coefficients or contrast under test
/// * `threshold` - Log2 odds-ratio threshold (edgeR's `lor`), or `None` for
///   the point null
///
/// ### Returns
///
/// The test, or [`EdgeErrors`] for a one-column design, a bad coefficient or
/// contrast, or a failed refit.
///
/// ### References
///
/// McCarthy and Smyth, Bioinformatics 25(6), 2009 (TREAT)
pub fn bin_ql_ftest<T: EdgeFloat>(
    input: &BinInput<'_, T>,
    fit: &BinQlFit,
    tested: &Tested,
    threshold: Option<&FTestThreshold>,
) -> Result<BinQlTest, EdgeErrors> {
    validate(input)?;
    let BinInput {
        n_genes,
        n_samples,
        n_coef,
        ..
    } = *input;
    if n_coef < 2 {
        return Err(EdgeErrors::InvalidArgument(
            "binQLFTest needs a design with at least two columns".to_string(),
        ));
    }
    if fit.s2_post.len() != n_genes || fit.fit.deviance.len() != n_genes {
        return Err(EdgeErrors::LengthMismatch {
            name: "fit",
            expected: n_genes,
            got: fit.s2_post.len(),
        });
    }

    let ln2 = std::f64::consts::LN_2;
    let project = |beta: &[f64], weights: &[Vec<f64>]| -> Vec<f64> {
        (0..n_genes)
            .flat_map(|gene| {
                let row = &beta[gene * n_coef..(gene + 1) * n_coef];
                weights
                    .iter()
                    .map(move |w| row.iter().zip(w).map(|(b, c)| b * c).sum::<f64>() / ln2)
            })
            .collect()
    };

    // Tested columns in edgeR's order, the design they index and the contrast
    // weights that give each one's log odds ratio.
    let (design, columns, weights): (Vec<f64>, Vec<usize>, Vec<Vec<f64>>) = match tested {
        Tested::Coef(requested) => {
            let mut columns: Vec<usize> = Vec::new();
            for &c in requested {
                if c >= n_coef {
                    return Err(EdgeErrors::InvalidArgument(format!(
                        "coefficient {c} is out of range for {n_coef} columns"
                    )));
                }
                if !columns.contains(&c) {
                    columns.push(c);
                }
            }
            if columns.is_empty() {
                return Err(EdgeErrors::InvalidArgument(
                    "no coefficient to test".to_string(),
                ));
            }
            let weights = columns
                .iter()
                .map(|&c| (0..n_coef).map(|k| f64::from(u8::from(k == c))).collect())
                .collect();
            (input.design.to_vec(), columns, weights)
        }
        Tested::Contrast {
            values,
            n_contrasts,
        } => {
            let reform =
                contrast_as_coef(input.design, n_samples, n_coef, values, *n_contrasts, true)?;
            let weights = values.chunks_exact(n_coef).map(<[f64]>::to_vec).collect();
            (reform.design, reform.coef, weights)
        }
    };
    let n_tested = columns.len();
    let log_or = project(&fit.fit.coefficients, &weights);
    let log_or_test = match &fit.fit.unshrunk_coefficients {
        Some(u) => project(u, &weights),
        None => log_or.clone(),
    };
    let lfc = match threshold {
        Some(t) => t.resolve(n_tested)?,
        None => vec![0.0; n_tested],
    };

    let df_pool = (n_genes * fit.fit.df_residual) as f64;
    let df_total: Vec<f64> = (0..n_genes)
        .map(|g| {
            let prior = fit.df_prior[if fit.df_prior.len() == 1 { 0 } else { g }];
            (prior + fit.df_residual_adj[g]).min(df_pool)
        })
        .collect();

    let mut sorted = columns.clone();
    sorted.sort_unstable();
    let design_null = drop_columns(&design, n_samples, n_coef, &sorted);
    let design_tested: Vec<f64> = (0..n_samples)
        .flat_map(|s| columns.iter().map(move |&c| (s, c)))
        .map(|(s, c)| design[s * n_coef + c])
        .collect();
    let null_shape = BinInput {
        successes: &[] as &[f64],
        failures: &[],
        n_genes,
        n_samples,
        design: &design_null,
        n_coef: n_coef - n_tested,
    };

    // The null always refits at zero offset, as edgeR does.
    let p = prepare(input.successes, input.failures, n_samples, 0.0);
    let null_dev =
        fit_prepared(&p.prop, &p.coverage, &Recycled::scalar(0.0), &null_shape)?.deviance;
    let lr: Vec<f64> = null_dev
        .iter()
        .zip(&fit.fit.deviance)
        .map(|(d0, d)| (d0 - d).max(0.0))
        .collect();

    let problem = ThresholdProblem {
        n_genes,
        n_samples,
        n_tested,
        lr: &lr,
        deviance: &fit.fit.deviance,
        s2_post: &fit.s2_post,
        df_total: &df_total,
        lfc: &lfc,
        log_fc: &log_or_test,
        design_tested: &design_tested,
        offset: None,
        upshot: threshold.is_some_and(|t| t.upshot),
    };
    let (f_stat, p_value) = threshold_ftest(&problem, |genes, offsets| {
        let prop = gather_rows(&p.prop, n_samples, genes);
        let coverage = gather_rows(&p.coverage, n_samples, genes);
        let offset = Recycled::full(offsets.to_vec(), genes.len(), n_samples)?;
        let shape = BinInput {
            n_genes: genes.len(),
            ..null_shape
        };
        Ok(fit_prepared(&prop, &coverage, &offset, &shape)?.deviance)
    })?;

    Ok(BinQlTest {
        log_or,
        f_stat,
        p_value,
        df_test: n_tested,
        df_total,
    })
}
