//! `diffSplice` on a quasi-likelihood fit: differential exon usage by a joint
//! null model per gene.
//!
//! Port of edgeR's `diffSplice.DGEGLM` with the edgeR 5.0 C solver. Under the
//! null every exon of a gene shares the tested coefficient (`betabar`) while
//! keeping its own nuisance coefficients. The gene's null deviance against the
//! summed exon deviances gives the gene test; refitting with one exon left out
//! gives that exon's test. Genes with more than `nexons_approx` exons skip the
//! leave-one-out refits and read each exon's deviance off the joint fit.
//!
//! The null design is bordered block-diagonal, so `X' W X` is an arrowhead: a
//! scalar border for `betabar` and one `q x q` block per exon. A Schur
//! complement on the border solves it in `O(n q^3)` rather than the
//! `O((n q)^3)` of a dense Cholesky, and the `n * n_samples` by `1 + n q`
//! design is never formed. Rayon over genes.
//!
//! Unlike `diffSpliceDGE` ([`crate::splicing`]), the gene's fold change is
//! estimated jointly with the nuisance terms, not from summed counts.
//!
//! ### References
//!
//! Lizhong Chen, Yunshun Chen and Gordon Smyth, edgeR 4.x (`diffSplice.DGEGLM`)

use rayon::prelude::*;

use crate::glm::deviance::unit_nb_deviance;
use crate::glm::fit::{DEFAULT_PRIOR_COUNT, glm_fit};
use crate::glm::ql_fit::QlFit;
use crate::glm::test::{GlmTestInput, Tested};
use crate::limma::squeeze_var::{SqueezeVarParams, squeeze_var};
use crate::numeric::dist::f_sf;
use crate::prelude::*;
use crate::splicing::{group_by_gene, simes};
use crate::utils::design::contrast_as_coef;

////////////
// Consts //
////////////

/// Exon count above which the leave-one-out refits are replaced by the joint
/// fit's per-exon deviance. edgeR's default `nexons.approx`.
const DEFAULT_NEXONS_APPROX: usize = 10;

/// Iteration cap for the null-model Levenberg fit. edgeR's.
const MAXIT: usize = 250;

/// Convergence tolerance on the Newton decrement `dl' db`. edgeR's.
const TOL: f64 = 1e-6;

/// A gene whose largest count is below this has nothing to fit.
const LOW_VALUE: f64 = 1e-10;

/// Starting damping as a fraction of the largest information diagonal.
const LAMBDA_START: f64 = 1e-6;

/// Floor on the damping, and the relative deviance below which a fit counts
/// as exact. edgeR's `supremely_low_value`.
const SUPREMELY_LOW: f64 = 1e-13;

/// Damping substituted if it ever underflows to zero.
const RIDICULOUSLY_LOW: f64 = 1e-100;

///////////
// Types //
///////////

/// Settings for [`diff_splice_ql`].
#[derive(Clone, Copy, Debug)]
pub struct DiffSpliceQlParams {
    /// Robust empirical Bayes at the gene level. `None` follows the fit:
    /// robust when it produced a per-exon `df_prior`.
    pub robust: Option<bool>,
    /// Genes with more exons than this read exon tests off the joint fit
    /// instead of refitting with each exon left out.
    pub nexons_approx: usize,
}

impl DiffSpliceQlParams {
    /// Builds the settings.
    ///
    /// ### Params
    ///
    /// * `robust` - Robust empirical Bayes, or `None` to follow the fit
    /// * `nexons_approx` - Exon count above which to approximate
    ///
    /// ### Returns
    ///
    /// The settings.
    pub fn new(robust: Option<bool>, nexons_approx: usize) -> Self {
        Self {
            robust,
            nexons_approx,
        }
    }
}

impl Default for DiffSpliceQlParams {
    /// edgeR's defaults.
    fn default() -> Self {
        Self::new(None, DEFAULT_NEXONS_APPROX)
    }
}

/// Result of [`diff_splice_ql`].
///
/// Single-exon genes are dropped. Genes come in first-appearance order and
/// each gene's exons in input order, so the exon vectors are grouped by gene.
#[derive(Clone, Debug)]
pub struct DiffSpliceQlResult {
    /// Gene label per tested gene.
    pub genes: Vec<usize>,
    /// Number of exons per tested gene.
    pub gene_n_exons: Vec<usize>,
    /// Input row of each tested exon.
    pub exons: Vec<usize>,
    /// The exon's coefficient minus the rest of its gene's, natural log scale.
    pub exon_log_fc: Vec<f64>,
    /// Signed square root of the exon F statistic.
    pub exon_t: Vec<f64>,
    /// Exon-level p-value.
    pub exon_p_value: Vec<f64>,
    /// Prior degrees of freedom of the gene-level squeeze: one value or one per
    /// gene.
    pub gene_df_prior: Vec<f64>,
    /// Gene residual degrees of freedom, summed over its exons.
    pub gene_df_residual: Vec<f64>,
    /// Gene denominator degrees of freedom.
    pub gene_df_total: Vec<f64>,
    /// Gene quasi-dispersion before squeezing.
    pub gene_s2: Vec<f64>,
    /// Prior quasi-dispersion: one value or one per gene.
    pub gene_s2_prior: Vec<f64>,
    /// Posterior quasi-dispersion per gene.
    pub gene_s2_post: Vec<f64>,
    /// Gene F statistic on `n_exons - 1` degrees of freedom.
    pub gene_f: Vec<f64>,
    /// Gene F-test p-value.
    pub gene_p_value: Vec<f64>,
    /// Simes combination of the gene's exon p-values.
    pub gene_simes_p_value: Vec<f64>,
    /// The smallest exon p-value times `n_exons - 1`, capped at one, as edgeR
    /// computes it.
    pub gene_bonferroni_p_value: Vec<f64>,
}

/// One gene's slice of the data, exon blocks of `n_samples`.
struct GeneData<'a> {
    /// Counts, `n * n_samples`.
    y: &'a [f64],
    /// Offsets.
    offset: &'a [f64],
    /// Dispersions.
    disp: &'a [f64],
    /// Observation weights.
    weights: &'a [f64],
}

/// The shared pieces of the null design.
struct NullDesign<'a> {
    /// Number of samples.
    n_samples: usize,
    /// Nuisance columns per exon, `n_coef - 1`.
    q: usize,
    /// Tested column, one value per sample.
    x_coef: &'a [f64],
    /// Nuisance columns, column-major `q * n_samples`.
    d_cols: &'a [f64],
}

//////////////
// Arrowhead //
//////////////

/// Fitted means of the null model, `exp(betabar x + D beta_e + offset)`.
///
/// ### Params
///
/// * `nd` - The null design
/// * `n` - Number of exons
/// * `beta` - Coefficients, `1 + n q`, `betabar` first
/// * `offset` - Offsets, `n * n_samples`
/// * `mu` - Destination
fn fitted_means(nd: &NullDesign<'_>, n: usize, beta: &[f64], offset: &[f64], mu: &mut [f64]) {
    let (ns, q) = (nd.n_samples, nd.q);
    for e in 0..n {
        let be = &beta[1 + e * q..1 + (e + 1) * q];
        for s in 0..ns {
            let mut eta = offset[e * ns + s] + beta[0] * nd.x_coef[s];
            for (j, b) in be.iter().enumerate() {
                eta += b * nd.d_cols[j * ns + s];
            }
            mu[e * ns + s] = eta.exp();
        }
    }
}

/// Weighted NB deviance summed over a gene.
///
/// ### Params
///
/// * `g` - The gene's data
/// * `mu` - Fitted means
///
/// ### Returns
///
/// The deviance.
fn deviance_sum(g: &GeneData<'_>, mu: &[f64]) -> f64 {
    (0..mu.len())
        .map(|i| g.weights[i] * unit_nb_deviance(g.y[i], mu[i], g.disp[i]))
        .sum()
}

/// In-place Cholesky of a small SPD matrix, row-major, lower factor.
///
/// ### Params
///
/// * `m` - `q * q`, overwritten by the factor
/// * `q` - Order
///
/// ### Returns
///
/// `false` if the matrix is not positive definite.
fn cholesky(m: &mut [f64], q: usize) -> bool {
    for j in 0..q {
        let mut d = m[j * q + j];
        for k in 0..j {
            d -= m[j * q + k] * m[j * q + k];
        }
        if d <= 0.0 {
            return false;
        }
        let d = d.sqrt();
        m[j * q + j] = d;
        for i in (j + 1)..q {
            let mut v = m[i * q + j];
            for k in 0..j {
                v -= m[i * q + k] * m[j * q + k];
            }
            m[i * q + j] = v / d;
        }
    }
    true
}

/// Solves `L L' x = b` in place from a [`cholesky`] factor.
///
/// ### Params
///
/// * `l` - The factor
/// * `q` - Order
/// * `x` - Right-hand side, overwritten by the solution
fn cholesky_solve(l: &[f64], q: usize, x: &mut [f64]) {
    for i in 0..q {
        let mut v = x[i];
        for k in 0..i {
            v -= l[i * q + k] * x[k];
        }
        x[i] = v / l[i * q + i];
    }
    for i in (0..q).rev() {
        let mut v = x[i];
        for k in (i + 1)..q {
            v -= l[k * q + i] * x[k];
        }
        x[i] = v / l[i * q + i];
    }
}

/// Per-thread scratch for the arrowhead fit, sized for the largest gene.
struct Scratch {
    /// Working weights.
    zw: Vec<f64>,
    /// Working residuals.
    dr: Vec<f64>,
    /// Trial means.
    nmu: Vec<f64>,
    /// Gradient.
    dl: Vec<f64>,
    /// Step.
    db: Vec<f64>,
    /// Trial coefficients.
    nbt: Vec<f64>,
    /// Border blocks `b_e`.
    b: Vec<f64>,
    /// Diagonal blocks `A_e`.
    a: Vec<f64>,
    /// Damped factors.
    ad: Vec<f64>,
    /// `A_e^-1 b_e`.
    u: Vec<f64>,
    /// `A_e^-1 g_e`.
    v: Vec<f64>,
}

impl Scratch {
    /// Allocates scratch.
    ///
    /// ### Params
    ///
    /// * `n_max` - Largest exon count
    /// * `n_samples` - Number of samples
    /// * `q` - Nuisance columns
    ///
    /// ### Returns
    ///
    /// Zeroed buffers.
    fn new(n_max: usize, n_samples: usize, q: usize) -> Self {
        let (nn, p) = (n_max * n_samples, 1 + n_max * q);
        Self {
            zw: vec![0.0; nn],
            dr: vec![0.0; nn],
            nmu: vec![0.0; nn],
            dl: vec![0.0; p],
            db: vec![0.0; p],
            nbt: vec![0.0; p],
            b: vec![0.0; n_max * q],
            a: vec![0.0; n_max * q * q],
            ad: vec![0.0; n_max * q * q],
            u: vec![0.0; n_max * q],
            v: vec![0.0; n_max * q],
        }
    }
}

/// Solves `(X' W X + lambda I) db = dl` through the arrowhead structure.
///
/// ### Params
///
/// * `s` - Scratch holding the assembled blocks and gradient
/// * `n` - Number of exons
/// * `q` - Nuisance columns
/// * `border` - The scalar `a` of the border
/// * `lambda` - Damping
///
/// ### Returns
///
/// `false` if the damped system is not positive definite, so the caller
/// damps harder; otherwise the step is in `s.db`.
fn arrowhead_solve(s: &mut Scratch, n: usize, q: usize, border: f64, lambda: f64) -> bool {
    let mut schur = border + lambda;
    let mut rhs0 = s.dl[0];
    for e in 0..n {
        let ad = &mut s.ad[e * q * q..(e + 1) * q * q];
        ad.copy_from_slice(&s.a[e * q * q..(e + 1) * q * q]);
        for j in 0..q {
            ad[j * q + j] += lambda;
        }
        if !cholesky(ad, q) {
            return false;
        }
        let ue = &mut s.u[e * q..(e + 1) * q];
        ue.copy_from_slice(&s.b[e * q..(e + 1) * q]);
        cholesky_solve(ad, q, ue);
        let ve = &mut s.v[e * q..(e + 1) * q];
        ve.copy_from_slice(&s.dl[1 + e * q..1 + (e + 1) * q]);
        cholesky_solve(ad, q, ve);
        let be = &s.b[e * q..(e + 1) * q];
        let (ue, ve) = (&s.u[e * q..(e + 1) * q], &s.v[e * q..(e + 1) * q]);
        for ((b, u), v) in be.iter().zip(ue).zip(ve) {
            schur -= b * u;
            rhs0 -= b * v;
        }
    }
    if schur <= 0.0 {
        return false;
    }
    let d0 = rhs0 / schur;
    s.db[0] = d0;
    for i in 0..n * q {
        s.db[1 + i] = s.v[i] - d0 * s.u[i];
    }
    true
}

/// Levenberg-damped IRLS for one gene's null model, edgeR's
/// `fit_splice_leven_vec`.
///
/// Non-convergence is not reported, as in edgeR: the best fit so far is
/// returned.
///
/// ### Params
///
/// * `s` - Scratch
/// * `nd` - The null design
/// * `n` - Number of exons
/// * `g` - The gene's data
/// * `beta` - Starting coefficients, `1 + n q`, overwritten by the fit
/// * `mu` - Destination for the fitted means
///
/// ### Returns
///
/// The null deviance.
fn fit_null(
    s: &mut Scratch,
    nd: &NullDesign<'_>,
    n: usize,
    g: &GeneData<'_>,
    beta: &mut [f64],
    mu: &mut [f64],
) -> f64 {
    let (ns, q) = (nd.n_samples, nd.q);
    let (nn, p) = (n * ns, 1 + n * q);
    let ymax = g.y.iter().fold(0.0_f64, |m, v| m.max(*v));
    if ymax < LOW_VALUE {
        beta.iter_mut().for_each(|b| *b = f64::NAN);
        mu.iter_mut().for_each(|m| *m = 0.0);
        return 0.0;
    }
    fitted_means(nd, n, beta, g.offset, mu);
    let mut dev = deviance_sum(g, mu);
    let mut max_info = -1.0_f64;
    let mut lambda = 0.0;

    for iter in 1..=MAXIT {
        for (i, &m) in mu.iter().enumerate().take(nn) {
            let denom = 1.0 + m * g.disp[i];
            s.zw[i] = m / denom * g.weights[i];
            s.dr[i] = (g.y[i] - m) / denom * g.weights[i];
        }
        let mut border = 0.0;
        s.dl[..p].iter_mut().for_each(|v| *v = 0.0);
        s.b[..n * q].iter_mut().for_each(|v| *v = 0.0);
        s.a[..n * q * q].iter_mut().for_each(|v| *v = 0.0);
        for e in 0..n {
            for smp in 0..ns {
                let (zw, dr, xc) = (s.zw[e * ns + smp], s.dr[e * ns + smp], nd.x_coef[smp]);
                border += zw * xc * xc;
                s.dl[0] += dr * xc;
                for j in 0..q {
                    let dj = nd.d_cols[j * ns + smp];
                    s.b[e * q + j] += zw * xc * dj;
                    s.dl[1 + e * q + j] += dr * dj;
                    for k in 0..q {
                        s.a[e * q * q + j * q + k] += zw * dj * nd.d_cols[k * ns + smp];
                    }
                }
            }
        }
        max_info = max_info.max(border);
        for e in 0..n {
            for j in 0..q {
                max_info = max_info.max(s.a[e * q * q + j * q + j]);
            }
        }
        if iter == 1 {
            lambda = (max_info * LAMBDA_START).max(SUPREMELY_LOW);
        }

        let mut lev = 0;
        let mut low_dev = false;
        let mut failed = false;
        loop {
            lev += 1;
            while !arrowhead_solve(s, n, q, border, lambda) {
                lambda *= 10.0;
                if lambda <= 0.0 {
                    lambda = RIDICULOUSLY_LOW;
                }
            }
            for ((t, b), d) in s.nbt.iter_mut().zip(beta.iter()).zip(&s.db) {
                *t = b + d;
            }
            fitted_means(nd, n, &s.nbt[..p], g.offset, &mut s.nmu[..nn]);
            let ndev = deviance_sum(g, &s.nmu[..nn]);
            if ndev / ymax < SUPREMELY_LOW {
                low_dev = true;
            }
            if ndev <= dev || low_dev {
                beta.copy_from_slice(&s.nbt[..p]);
                mu.copy_from_slice(&s.nmu[..nn]);
                dev = ndev;
                break;
            }
            lambda *= 2.0;
            if lambda <= 0.0 {
                lambda = RIDICULOUSLY_LOW;
            }
            if lambda / max_info > 1.0 / SUPREMELY_LOW {
                failed = true;
                break;
            }
        }
        let decrement: f64 = (0..p).map(|c| s.dl[c] * s.db[c]).sum();
        if failed || low_dev || decrement < TOL {
            break;
        }
        if lev == 1 {
            lambda /= 10.0;
        }
    }
    dev
}

/////////////
// Driver  //
/////////////

/// Likelihood ratios and exon coefficients for one gene.
///
/// ### Params
///
/// * `s` - Scratch
/// * `nd` - The null design
/// * `g` - The gene's data
/// * `start` - Per exon, the fit's coefficients reordered as `(coef,
///   nuisance...)`, row-major `n * (1 + q)`
/// * `exon_dev` - Per exon, the residual deviance of the full fit
/// * `nexons_approx` - Exon count above which to approximate
///
/// ### Returns
///
/// `(gene_lr, exon_lr, exon_coef)`.
fn test_gene(
    s: &mut Scratch,
    nd: &NullDesign<'_>,
    g: &GeneData<'_>,
    start: &[f64],
    exon_dev: &[f64],
    nexons_approx: usize,
) -> (f64, Vec<f64>, Vec<f64>) {
    let (ns, q) = (nd.n_samples, nd.q);
    let n = exon_dev.len();
    let stride = 1 + q;
    let coef_of = |e: usize| start[e * stride];

    // Joint start: the mean tested coefficient, each exon's own nuisance terms.
    let starting = |exons: &[usize]| -> Vec<f64> {
        let mut beta = Vec::with_capacity(1 + exons.len() * q);
        beta.push(exons.iter().map(|&e| coef_of(e)).sum::<f64>() / exons.len() as f64);
        for &e in exons {
            beta.extend_from_slice(&start[e * stride + 1..(e + 1) * stride]);
        }
        beta
    };

    let all: Vec<usize> = (0..n).collect();
    let mut beta = starting(&all);
    let mut mu = vec![0.0; n * ns];
    let null_dev = fit_null(s, nd, n, g, &mut beta, &mut mu);
    let gene_lr = null_dev - exon_dev.iter().sum::<f64>();
    let betabar = beta[0];

    let mut exon_lr = vec![0.0; n];
    let mut exon_coef = vec![0.0; n];
    if n > nexons_approx {
        for e in 0..n {
            let mut d = 0.0;
            for smp in 0..ns {
                let i = e * ns + smp;
                d += g.weights[i] * unit_nb_deviance(g.y[i], mu[i], g.disp[i]);
            }
            exon_lr[e] = d - exon_dev[e];
            exon_coef[e] = coef_of(e) - betabar;
        }
    } else if n > 2 {
        let nr = n - 1;
        let mut y = vec![0.0; nr * ns];
        let mut off = vec![0.0; nr * ns];
        let mut disp = vec![0.0; nr * ns];
        let mut w = vec![0.0; nr * ns];
        let mut mu_red = vec![0.0; nr * ns];
        for k in 0..n {
            let rest: Vec<usize> = (0..n).filter(|&e| e != k).collect();
            for (pos, &e) in rest.iter().enumerate() {
                let (src, dst) = (e * ns..(e + 1) * ns, pos * ns..(pos + 1) * ns);
                y[dst.clone()].copy_from_slice(&g.y[src.clone()]);
                off[dst.clone()].copy_from_slice(&g.offset[src.clone()]);
                disp[dst.clone()].copy_from_slice(&g.disp[src.clone()]);
                w[dst].copy_from_slice(&g.weights[src]);
            }
            let reduced = GeneData {
                y: &y,
                offset: &off,
                disp: &disp,
                weights: &w,
            };
            let mut beta_red = starting(&rest);
            let dev_red = fit_null(s, nd, nr, &reduced, &mut beta_red, &mut mu_red);
            exon_lr[k] = null_dev - (exon_dev[k] + dev_red);
            exon_coef[k] = coef_of(k) - beta_red[0];
        }
    } else {
        exon_lr = vec![gene_lr; 2];
        exon_coef = vec![coef_of(0) - coef_of(1), coef_of(1) - coef_of(0)];
    }
    (gene_lr, exon_lr, exon_coef)
}

/// Tests for differential exon usage on a quasi-likelihood fit, edgeR's
/// `diffSplice` for a `DGEGLM`.
///
/// ### Params
///
/// * `input` - Counts, design, offsets and weights behind the fit, with exons
///   as rows. `dispersion` must be the fit's (undivided) dispersion and
///   `log_cpm` its average log-CPM per exon.
/// * `fit` - The exon-level quasi-likelihood fit
/// * `gene_id` - Gene label per exon
/// * `tested` - One coefficient or one contrast. Extra coefficients or contrast
///   columns are ignored, as edgeR does after a warning.
/// * `params` - Settings, or `None` for edgeR's defaults
///
/// ### Returns
///
/// Exon and gene level tests, or [`EdgeErrors`] for bad shapes, a one-column
/// design, an empty `tested`, or no gene with more than one exon.
///
/// ### References
///
/// Chen, Lun and Smyth, F1000Research 5:1438, 2016
pub fn diff_splice_ql<T: EdgeFloat>(
    input: &GlmTestInput<'_, T>,
    fit: &QlFit,
    gene_id: &[usize],
    tested: &Tested,
    params: Option<DiffSpliceQlParams>,
) -> Result<DiffSpliceQlResult, EdgeErrors> {
    let params = params.unwrap_or_default();
    let (n_exons, n_samples, n_coef) = (input.n_genes, input.n_samples, input.n_coef);
    if n_coef < 2 {
        return Err(EdgeErrors::InvalidArgument(format!(
            "diff_splice_ql needs a design with at least two columns, got {n_coef}"
        )));
    }
    for (name, len) in [
        ("counts", input.counts.len() / n_samples.max(1)),
        ("gene_id", gene_id.len()),
        ("fit.deviance", fit.deviance.len()),
        ("fit.coefficients", fit.coefficients.len() / n_coef),
    ] {
        if len != n_exons {
            return Err(EdgeErrors::LengthMismatch {
                name,
                expected: n_exons,
                got: len,
            });
        }
    }
    let ave_log_cpm = input
        .log_cpm
        .ok_or_else(|| EdgeErrors::InvalidArgument("diff_splice_ql needs log_cpm".to_string()))?;

    // The tested column and the coefficients the null fits start from: the
    // shrunk ones, as edgeR uses.
    let (design, coef, beta) = match tested {
        Tested::Coef(c) => {
            let &coef = c
                .first()
                .ok_or_else(|| EdgeErrors::InvalidArgument("no coefficient to test".to_string()))?;
            if coef >= n_coef {
                return Err(EdgeErrors::InvalidArgument(format!(
                    "coefficient {coef} is out of range for {n_coef} columns"
                )));
            }
            (input.design.to_vec(), coef, fit.coefficients.clone())
        }
        Tested::Contrast { values, .. } => {
            if values.len() < n_coef {
                return Err(EdgeErrors::LengthMismatch {
                    name: "contrast",
                    expected: n_coef,
                    got: values.len(),
                });
            }
            let reform =
                contrast_as_coef(input.design, n_samples, n_coef, &values[..n_coef], 1, true)?;
            let refit = glm_fit(
                input.counts,
                n_exons,
                n_samples,
                &reform.design,
                n_coef,
                input.dispersion,
                input.offset,
                input.weights,
                DEFAULT_PRIOR_COUNT,
            )?;
            (reform.design, 0, refit.coefficients)
        }
    };

    let groups = group_by_gene(gene_id);
    let kept: Vec<usize> = (0..groups.ids.len())
        .filter(|&g| groups.members[g].len() > 1)
        .collect();
    if kept.is_empty() {
        return Err(EdgeErrors::InvalidArgument(
            "no gene has more than one exon".to_string(),
        ));
    }

    let q = n_coef - 1;
    let col_map: Vec<usize> = (0..q).map(|j| if j < coef { j } else { j + 1 }).collect();
    let x_coef: Vec<f64> = (0..n_samples).map(|s| design[s * n_coef + coef]).collect();
    let d_cols: Vec<f64> = col_map
        .iter()
        .flat_map(|&c| (0..n_samples).map(move |s| (s, c)))
        .map(|(s, c)| design[s * n_coef + c])
        .collect();
    let nd = NullDesign {
        n_samples,
        q,
        x_coef: &x_coef,
        d_cols: &d_cols,
    };
    let scale = fit.average_ql_dispersion.unwrap_or(1.0);
    let n_max = kept
        .iter()
        .map(|&g| groups.members[g].len())
        .max()
        .unwrap_or(0);

    let per_gene: Vec<(f64, Vec<f64>, Vec<f64>)> = kept
        .par_iter()
        .map_init(
            || Scratch::new(n_max, n_samples, q),
            |s, &g| {
                let exons = &groups.members[g];
                let n = exons.len();
                let mut y = Vec::with_capacity(n * n_samples);
                let mut off = Vec::with_capacity(n * n_samples);
                let mut disp = Vec::with_capacity(n * n_samples);
                let mut w = Vec::with_capacity(n * n_samples);
                let mut start = Vec::with_capacity(n * (1 + q));
                for &e in exons {
                    for smp in 0..n_samples {
                        y.push(
                            input.counts[e * n_samples + smp]
                                .to_f64()
                                .unwrap_or(f64::NAN),
                        );
                        off.push(input.offset.get(e, smp, n_samples));
                        disp.push(input.dispersion.get(e, smp, n_samples) / scale);
                        w.push(input.weights.map_or(1.0, |r| r.get(e, smp, n_samples)));
                    }
                    start.push(beta[e * n_coef + coef]);
                    start.extend(col_map.iter().map(|&c| beta[e * n_coef + c]));
                }
                let exon_dev: Vec<f64> = exons.iter().map(|&e| fit.deviance[e]).collect();
                let data = GeneData {
                    y: &y,
                    offset: &off,
                    disp: &disp,
                    weights: &w,
                };
                test_gene(s, &nd, &data, &start, &exon_dev, params.nexons_approx)
            },
        )
        .collect();

    // Gene-level quasi-dispersions from the exons' adjusted deviances.
    let (df_exon, dev_exon) = match (&fit.df_residual_adj, &fit.deviance_adj) {
        (Some(df), Some(dev)) if fit.average_ql_dispersion.is_some() => (df, dev),
        _ => (
            fit.df_residual_zeros.as_ref().ok_or_else(|| {
                EdgeErrors::InvalidArgument("the fit carries no residual df".to_string())
            })?,
            &fit.deviance,
        ),
    };
    let n_genes = kept.len();
    let mut gene_df = vec![0.0; n_genes];
    let mut gene_dev = vec![0.0; n_genes];
    let mut gene_alc = vec![0.0; n_genes];
    for (k, &g) in kept.iter().enumerate() {
        for &e in &groups.members[g] {
            gene_df[k] += df_exon[e];
            gene_dev[k] += dev_exon[e];
            gene_alc[k] += df_exon[e] * ave_log_cpm[e];
        }
    }
    let gene_s2: Vec<f64> = gene_dev.iter().zip(&gene_df).map(|(d, f)| d / f).collect();
    let covariate: Vec<f64> = gene_alc.iter().zip(&gene_df).map(|(a, f)| a / f).collect();
    let squeezed = squeeze_var(
        &gene_s2,
        &gene_df,
        (fit.s2_prior.len() > 1).then_some(covariate.as_slice()),
        Some(SqueezeVarParams {
            robust: params.robust.unwrap_or(fit.df_prior.len() > 1),
            ..Default::default()
        }),
    )?;
    let df_pool: f64 = gene_df.iter().sum();
    let gene_df_total: Vec<f64> = (0..n_genes)
        .map(|k| {
            let prior = squeezed.df_prior[if squeezed.df_prior.len() == 1 { 0 } else { k }];
            (gene_df[k] + prior).min(df_pool)
        })
        .collect();

    let mut out = DiffSpliceQlResult {
        genes: kept.iter().map(|&g| groups.ids[g]).collect(),
        gene_n_exons: kept.iter().map(|&g| groups.members[g].len()).collect(),
        exons: kept
            .iter()
            .flat_map(|&g| groups.members[g].iter().copied())
            .collect(),
        exon_log_fc: Vec::new(),
        exon_t: Vec::new(),
        exon_p_value: Vec::new(),
        gene_df_prior: squeezed.df_prior,
        gene_df_residual: gene_df,
        gene_df_total,
        gene_s2,
        gene_s2_prior: squeezed.var_prior,
        gene_s2_post: squeezed.var_post,
        gene_f: Vec::with_capacity(n_genes),
        gene_p_value: Vec::with_capacity(n_genes),
        gene_simes_p_value: Vec::with_capacity(n_genes),
        gene_bonferroni_p_value: Vec::with_capacity(n_genes),
    };
    for (k, (gene_lr, exon_lr, exon_coef)) in per_gene.into_iter().enumerate() {
        let (s2, df2) = (out.gene_s2_post[k], out.gene_df_total[k]);
        let n = exon_lr.len();
        let mut p = Vec::with_capacity(n);
        for (lr, c) in exon_lr.iter().zip(&exon_coef) {
            let f = lr / s2;
            // R's sign(0) is 0.
            let sign = if *c == 0.0 { 0.0 } else { c.signum() };
            out.exon_t.push(f.max(0.0).sqrt() * sign);
            let pv = f_sf(f.max(0.0), 1.0, df2)?;
            out.exon_p_value.push(pv);
            out.exon_log_fc.push(*c);
            p.push(pv);
        }
        let df1 = (n - 1) as f64;
        let f = gene_lr / df1 / s2;
        out.gene_f.push(f);
        out.gene_p_value.push(f_sf(f.max(0.0), df1, df2)?);
        out.gene_simes_p_value.push(simes(&p));
        let p_min = p.iter().copied().fold(f64::INFINITY, f64::min);
        out.gene_bonferroni_p_value.push((p_min * df1).min(1.0));
    }
    Ok(out)
}
