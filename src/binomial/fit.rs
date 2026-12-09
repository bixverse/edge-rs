//! Genewise binomial GLMs on the logit scale: edgeR's `binFit`.
//!
//! Port of edgeR 5.0's `binomial.c`. A one-way design fits each group by a
//! weighted mean (Newton on the group logit when offsets are present) and
//! rotates the group logits onto the design with one LU solve shared by every
//! gene. Anything else goes through IWLS. Rayon over genes in both paths.
//!
//! Responses are proportions `y / max(y + z, 1)` weighted by the coverage
//! `y + z`, so an uncovered observation carries no weight. edgeR's prior
//! weights are not ported: `aveLogCPM` would need them too.

use faer::MatRef;
use faer::linalg::solvers::Solve;
use rayon::prelude::*;

use crate::core::expression::check_counts;
use crate::limma::lm_fit::rank_revealing_qr;
use crate::prelude::*;
use crate::utils::design::matrix_rank;

////////////
// Consts //
////////////

/// Linear predictor beyond which the inverse logit is clamped. From R's
/// `family.c`, as edgeR uses it.
const ETA_THRESHOLD: f64 = 30.0;

/// Proportions within this of 0 or 1 count as degenerate. edgeR's `DOUEPS`.
const PROB_EPS: f64 = 1e-16;

/// Odds substituted above [`ETA_THRESHOLD`]. edgeR's `INVEPS`.
const PROB_INV_EPS: f64 = 1e16;

/// Iteration cap for the one-way Newton fit. edgeR's `mbinOneWay` default.
pub(crate) const MAXIT_ONE_WAY: usize = 50;

/// Relative step tolerance for the one-way Newton fit.
pub(crate) const TOL_ONE_WAY: f64 = 1e-8;

/// Iteration cap for IWLS. edgeR's `mbinIWLS` default.
pub(crate) const MAXIT_IWLS: usize = 100;

/// Relative deviance tolerance for IWLS.
pub(crate) const TOL_IWLS: f64 = 1e-6;

/// Two design rows within this of each other, entrywise, are one group.
/// edgeR's `get_groups_from_design`.
const GROUP_TOL: f64 = 1e-12;

///////////
// Types //
///////////

/// Paired counts and the design they are fitted against.
#[derive(Clone, Copy, Debug)]
pub struct BinInput<'a, T> {
    /// First count of each pair (methylated reads, cells in the population),
    /// row-major `n_genes * n_samples`.
    pub successes: &'a [T],
    /// Second count (unmethylated reads, cells elsewhere), same shape.
    pub failures: &'a [T],
    /// Number of genes or regions.
    pub n_genes: usize,
    /// Number of samples.
    pub n_samples: usize,
    /// Row-major `n_samples * n_coef`, full rank.
    pub design: &'a [f64],
    /// Number of coefficients.
    pub n_coef: usize,
}

/// A genewise binomial GLM fit.
#[derive(Clone, Debug)]
pub struct BinFit {
    /// Coefficients on the natural log-odds scale, row-major
    /// `n_genes * n_coef`. Shrunk by the prior count where one was used.
    pub coefficients: Vec<f64>,
    /// Coefficients without the prior count, when one was used.
    pub unshrunk_coefficients: Option<Vec<f64>>,
    /// Fitted proportions, row-major `n_genes * n_samples`.
    pub fitted: Vec<f64>,
    /// Residual deviance per gene, from the unshrunk fit.
    pub deviance: Vec<f64>,
    /// IWLS iterations per gene; zero on the one-way path.
    pub iter: Vec<usize>,
    /// Whether the fit for a gene hit its iteration cap.
    pub failed: Vec<bool>,
    /// Whether the one-way shortcut was taken.
    pub one_way: bool,
    /// Residual degrees of freedom, `n_samples - n_coef`.
    pub df_residual: usize,
}

/// Proportions and coverage built from paired counts.
pub(crate) struct Prepared {
    /// `y / max(y + z, 1)`, row-major `n_genes * n_samples`.
    pub prop: Vec<f64>,
    /// Coverage `y + z`, row-major. Doubles as the binomial weight.
    pub coverage: Vec<f64>,
}

/////////////
// Helpers //
/////////////

/// R's `sigmod`: the inverse logit with the linear predictor clamped.
///
/// ### Params
///
/// * `eta` - Linear predictor
///
/// ### Returns
///
/// The proportion.
#[inline]
fn inv_logit(eta: f64) -> f64 {
    let odds = if eta < -ETA_THRESHOLD {
        PROB_EPS
    } else if eta > ETA_THRESHOLD {
        PROB_INV_EPS
    } else {
        eta.exp()
    };
    odds / (1.0 + odds)
}

/// Derivative of [`inv_logit`], floored outside the clamp.
///
/// ### Params
///
/// * `eta` - Linear predictor
///
/// ### Returns
///
/// `p (1 - p)` at `eta`.
#[inline]
fn d_inv_logit(eta: f64) -> f64 {
    if !(-ETA_THRESHOLD..=ETA_THRESHOLD).contains(&eta) {
        PROB_EPS
    } else {
        let e = eta.exp();
        e / ((1.0 + e) * (1.0 + e))
    }
}

/// The logit, unclamped.
///
/// ### Params
///
/// * `mu` - Proportion
///
/// ### Returns
///
/// `log(mu / (1 - mu))`.
#[inline]
fn logit(mu: f64) -> f64 {
    (mu / (1.0 - mu)).ln()
}

/// The logit with the degenerate ends clamped to `-+ETA_THRESHOLD`.
///
/// ### Params
///
/// * `mu` - Proportion
///
/// ### Returns
///
/// The bounded logit.
#[inline]
fn logit_bounded(mu: f64) -> f64 {
    if mu.abs() < PROB_EPS {
        -ETA_THRESHOLD
    } else if (1.0 - mu).abs() < PROB_EPS {
        ETA_THRESHOLD
    } else {
        logit(mu)
    }
}

/// `y log(y / mu)`, zero when either is effectively zero.
///
/// ### Params
///
/// * `y` - Observed proportion
/// * `mu` - Fitted proportion
///
/// ### Returns
///
/// The term, as edgeR's `y_log_y`.
#[inline]
pub(crate) fn y_log_y(y: f64, mu: f64) -> f64 {
    if y.abs() > PROB_EPS && mu.abs() > PROB_EPS {
        y * (y / mu).ln()
    } else {
        0.0
    }
}

/// Binomial unit deviance per unit of coverage.
///
/// ### Params
///
/// * `y` - Observed proportion
/// * `mu` - Fitted proportion
///
/// ### Returns
///
/// `2 (y log(y / mu) + (1 - y) log((1 - y) / (1 - mu)))`.
#[inline]
pub(crate) fn unit_deviance(y: f64, mu: f64) -> f64 {
    2.0 * (y_log_y(y, mu) + y_log_y(1.0 - y, 1.0 - mu))
}

/// Proportions and coverage from paired counts.
///
/// ### Params
///
/// * `successes` - Row-major `n_genes * n_samples`
/// * `failures` - Same shape
/// * `n_samples` - Number of samples
/// * `pseudo` - Added to both counts first, for the prior-count refit
///
/// ### Returns
///
/// The prepared matrices.
pub(crate) fn prepare<T: EdgeFloat>(
    successes: &[T],
    failures: &[T],
    n_samples: usize,
    pseudo: f64,
) -> Prepared {
    let mut prop = vec![0.0; successes.len()];
    let mut coverage = vec![0.0; successes.len()];
    prop.par_chunks_mut(n_samples)
        .zip(coverage.par_chunks_mut(n_samples))
        .zip(
            successes
                .par_chunks(n_samples)
                .zip(failures.par_chunks(n_samples)),
        )
        .for_each(|((p, c), (y, z))| {
            for sample in 0..n_samples {
                let y = y[sample].to_f64().unwrap_or(f64::NAN) + pseudo;
                let z = z[sample].to_f64().unwrap_or(f64::NAN) + pseudo;
                c[sample] = y + z;
                p[sample] = y / (y + z).max(1.0);
            }
        });
    Prepared { prop, coverage }
}

/// Groups samples by identical design rows, in order of first appearance.
///
/// ### Params
///
/// * `design` - Row-major `n_samples * n_coef`
/// * `n_samples` - Number of samples
/// * `n_coef` - Number of coefficients
///
/// ### Returns
///
/// A group index per sample and the number of groups.
fn groups_from_design(design: &[f64], n_samples: usize, n_coef: usize) -> (Vec<usize>, usize) {
    let mut group = vec![usize::MAX; n_samples];
    let mut n_groups = 0;
    for i in 0..n_samples {
        if group[i] != usize::MAX {
            continue;
        }
        group[i] = n_groups;
        let row_i = &design[i * n_coef..(i + 1) * n_coef];
        for j in (i + 1)..n_samples {
            if group[j] == usize::MAX
                && row_i
                    .iter()
                    .zip(&design[j * n_coef..(j + 1) * n_coef])
                    .all(|(a, b)| (a - b).abs() <= GROUP_TOL)
            {
                group[j] = n_groups;
            }
        }
        n_groups += 1;
    }
    (group, n_groups)
}

/// Fits one group, or one gene with no covariates.
///
/// The weighted mean when the offsets are zero or the mean is degenerate;
/// otherwise Newton on the group logit with offsets.
///
/// ### Params
///
/// * `y` - Proportions
/// * `offset` - Offsets
/// * `w` - Binomial weights
/// * `zero_offset` - Whether the offsets are known to be zero for every gene
/// * `fitted` - Destination for the fitted proportions
///
/// ### Returns
///
/// `(logit, deviance, converged)`, the deviance unclamped.
fn fit_group(
    y: &[f64],
    offset: &[f64],
    w: &[f64],
    zero_offset: bool,
    fitted: &mut [f64],
) -> (f64, f64, bool) {
    let mut sum_counts = 0.0;
    let mut sum_weights = 0.0;
    for (yi, wi) in y.iter().zip(w) {
        sum_counts += yi * wi;
        sum_weights += wi;
    }
    let p = if sum_weights.abs() < PROB_EPS {
        0.5
    } else {
        sum_counts / sum_weights
    };

    let mut dev = 0.0;
    if zero_offset
        || p.abs() < PROB_EPS
        || (1.0 - p).abs() < PROB_EPS
        || sum_weights.abs() < PROB_EPS
    {
        for (i, f) in fitted.iter_mut().enumerate() {
            *f = p;
            dev += w[i] * unit_deviance(y[i], p);
        }
        return (logit_bounded(p), dev, true);
    }

    // Same loop shape as edgeR: the counter starts at 2 and the cap is hit at
    // `maxit`, so at most `maxit - 1` steps.
    let mut converged = true;
    let mut z = logit(p);
    let mut iter = 1;
    loop {
        iter += 1;
        let mut score = 0.0;
        let mut info = 0.0;
        for i in 0..y.len() {
            let eta = z + offset[i];
            score += w[i] * (y[i] - inv_logit(eta));
            info += w[i] * d_inv_logit(eta);
        }
        let step = score / info;
        z += step;
        if (step / z).abs() < TOL_ONE_WAY {
            break;
        }
        if iter == MAXIT_ONE_WAY {
            converged = false;
            break;
        }
    }
    for (i, f) in fitted.iter_mut().enumerate() {
        *f = inv_logit(z + offset[i]);
        dev += w[i] * unit_deviance(y[i], *f);
    }
    (z, dev, converged)
}

/// Per-thread scratch for the IWLS fit.
struct IwlsScratch {
    /// Weighted design, column-major `n_samples * n_coef`.
    a: Vec<f64>,
    /// Reflectors, column-major.
    hh: Vec<f64>,
    /// Reflector scales.
    tau: Vec<f64>,
    /// Upper triangle, row-major `n_coef * n_coef`.
    r: Vec<f64>,
    /// Accepted columns.
    est: Vec<usize>,
    /// Column norms before whitening.
    col_norm: Vec<f64>,
    /// Working response, overwritten by `Q' z`.
    z: Vec<f64>,
    /// Square-root working weights.
    sw: Vec<f64>,
    /// Linear predictor minus offset.
    eta: Vec<f64>,
}

impl IwlsScratch {
    /// Allocates scratch for one thread.
    ///
    /// ### Params
    ///
    /// * `n_samples` - Number of samples
    /// * `n_coef` - Number of coefficients
    ///
    /// ### Returns
    ///
    /// Zeroed buffers.
    fn new(n_samples: usize, n_coef: usize) -> Self {
        Self {
            a: vec![0.0; n_samples * n_coef],
            hh: vec![0.0; n_samples * n_coef],
            tau: vec![0.0; n_coef],
            r: vec![0.0; n_coef * n_coef],
            est: Vec::with_capacity(n_coef),
            col_norm: vec![0.0; n_coef],
            z: vec![0.0; n_samples],
            sw: vec![0.0; n_samples],
            eta: vec![0.0; n_samples],
        }
    }
}

/// Weighted least squares `sqrt(w) X b = sqrt(w) z` by rank-revealing QR.
///
/// Aliased columns get a zero coefficient, as `dqrls` leaves them. edgeR
/// passes `dqrls` a rank tolerance of `1e-6` on the first solve and `1e-12`
/// after; this uses the `1e-7` of `lm.fit`, which only matters for columns
/// within that tolerance of collinear.
///
/// ### Params
///
/// * `s` - Scratch; `s.sw` and `s.z` hold the weights and working response
/// * `design` - Row-major `n_samples * n_coef`
/// * `n_samples` - Number of samples
/// * `n_coef` - Number of coefficients
/// * `beta` - Destination for the coefficients
/// * `fitted_eta` - Destination for `X b`
fn weighted_ls(
    s: &mut IwlsScratch,
    design: &[f64],
    n_samples: usize,
    n_coef: usize,
    beta: &mut [f64],
    fitted_eta: &mut [f64],
) {
    for j in 0..n_coef {
        let mut norm = 0.0;
        for i in 0..n_samples {
            let v = design[i * n_coef + j] * s.sw[i];
            s.a[j * n_samples + i] = v;
            norm += v * v;
        }
        s.col_norm[j] = norm.sqrt();
    }
    let mut z = std::mem::take(&mut s.z);
    for (zi, wi) in z.iter_mut().zip(&s.sw) {
        *zi *= wi;
    }
    let rank = rank_revealing_qr(
        &mut s.a,
        Some(&mut z),
        &mut s.hh,
        &mut s.tau,
        &s.col_norm,
        &mut s.r,
        &mut s.est,
        n_samples,
        n_samples,
        n_coef,
        true,
    );
    beta.iter_mut().for_each(|b| *b = 0.0);
    // Back-substitute R b = Q'z over the accepted columns.
    for k in (0..rank).rev() {
        let mut v = z[k];
        for l in (k + 1)..rank {
            v -= s.r[k * n_coef + l] * beta[s.est[l]];
        }
        beta[s.est[k]] = v / s.r[k * n_coef + k];
    }
    for (i, e) in fitted_eta.iter_mut().enumerate() {
        *e = (0..n_coef).map(|j| design[i * n_coef + j] * beta[j]).sum();
    }
    s.z = z;
}

/// IWLS for one gene, following edgeR's `bin_iwls_vec`.
///
/// ### Params
///
/// * `s` - Scratch
/// * `y` - Proportions
/// * `offset` - Offsets
/// * `w` - Binomial weights
/// * `design` - Row-major design
/// * `n_coef` - Number of coefficients
/// * `beta` - Destination for the coefficients
/// * `fitted` - Destination for the fitted proportions
///
/// ### Returns
///
/// `(deviance, iterations, failed)`.
#[allow(clippy::too_many_arguments)]
fn fit_iwls(
    s: &mut IwlsScratch,
    y: &[f64],
    offset: &[f64],
    w: &[f64],
    design: &[f64],
    n_coef: usize,
    beta: &mut [f64],
    fitted: &mut [f64],
) -> (f64, usize, bool) {
    let n = y.len();
    // Start from the empirical logits, smoothed by half a count.
    for i in 0..n {
        let p = (y[i] * w[i] + 0.5) / (w[i] + 1.0);
        s.z[i] = logit(p) - offset[i];
        s.sw[i] = 1.0;
    }
    let mut eta = std::mem::take(&mut s.eta);
    weighted_ls(s, design, n, n_coef, beta, &mut eta);

    let mut dev = 0.0;
    for i in 0..n {
        fitted[i] = inv_logit(eta[i] + offset[i]);
        dev += 2.0 * w[i] * (y_log_y(y[i], fitted[i]) + y_log_y(1.0 - y[i], 1.0 - fitted[i]));
    }

    let mut iter = 1;
    let mut failed = false;
    loop {
        iter += 1;
        for i in 0..n {
            let p = fitted[i];
            let var = if p.abs() < PROB_EPS || (1.0 - p).abs() < PROB_EPS {
                PROB_EPS
            } else {
                p * (1.0 - p)
            };
            s.sw[i] = (w[i] * var).sqrt();
            // An unweighted row drops out of the solve whatever its response.
            s.z[i] = if w[i].abs() < PROB_EPS {
                0.0
            } else {
                (y[i] - p) / var + eta[i]
            };
        }
        weighted_ls(s, design, n, n_coef, beta, &mut eta);
        let mut new_dev = 0.0;
        for i in 0..n {
            if w[i].abs() < PROB_EPS {
                eta[i] = PROB_EPS;
            }
            fitted[i] = inv_logit(eta[i] + offset[i]);
            new_dev +=
                2.0 * w[i] * (y_log_y(y[i], fitted[i]) + y_log_y(1.0 - y[i], 1.0 - fitted[i]));
        }
        if (dev - new_dev).abs() / (dev.abs() + 1.0) < TOL_IWLS {
            break;
        }
        dev = new_dev;
        if iter > MAXIT_IWLS {
            failed = true;
            break;
        }
    }
    s.eta = eta;
    (dev, iter, failed)
}

///////////////////
// Matrix driver //
///////////////////

/// Fits the genewise binomial GLMs from prepared proportions and weights.
///
/// ### Params
///
/// * `prop` - Proportions, row-major `n_genes * n_samples`
/// * `weights` - Binomial weights, same shape
/// * `offset` - Offsets, recycled
/// * `shape` - Gene count, sample count and design; the counts are not read
///
/// ### Returns
///
/// The fit without prior-count shrinkage, or [`EdgeErrors`] if the one-way
/// rotation is singular.
pub(crate) fn fit_prepared<T>(
    prop: &[f64],
    weights: &[f64],
    offset: &Recycled<f64>,
    shape: &BinInput<'_, T>,
) -> Result<BinFit, EdgeErrors> {
    let BinInput {
        n_genes,
        n_samples,
        design,
        n_coef,
        ..
    } = *shape;
    let mut coefficients = vec![0.0; n_genes * n_coef];
    let mut fitted = vec![0.0; n_genes * n_samples];
    let mut deviance = vec![0.0; n_genes];
    let mut iter = vec![0usize; n_genes];
    let mut failed = vec![false; n_genes];

    let (group, n_groups) = groups_from_design(design, n_samples, n_coef);
    let one_way = n_groups == n_coef;

    if one_way {
        let members: Vec<Vec<usize>> = (0..n_groups)
            .map(|g| (0..n_samples).filter(|&s| group[s] == g).collect())
            .collect();
        let mut unique_rows = Vec::with_capacity(n_coef * n_coef);
        for m in &members {
            unique_rows.extend_from_slice(&design[m[0] * n_coef..(m[0] + 1) * n_coef]);
        }
        if matrix_rank(&unique_rows, n_coef, n_coef)? < n_coef {
            return Err(EdgeErrors::InvalidArgument(
                "the one-way design rows are singular".to_string(),
            ));
        }
        let lu = MatRef::from_row_major_slice(&unique_rows, n_coef, n_coef).partial_piv_lu();
        // A row-repeated offset that is zero over a group lets that group take
        // the closed form for every gene, as in edgeR.
        let shared_offset = matches!(offset, Recycled::Scalar(_) | Recycled::BySample(_));
        let zero_offset: Vec<bool> = members
            .iter()
            .map(|m| shared_offset && m.iter().all(|&s| offset.get(0, s, n_samples) == 0.0))
            .collect();

        coefficients
            .par_chunks_mut(n_coef)
            .zip(fitted.par_chunks_mut(n_samples))
            .zip(deviance.par_iter_mut())
            .zip(failed.par_iter_mut())
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0; n_samples],
                        vec![0.0; n_samples],
                        vec![0.0; n_samples],
                        vec![0.0; n_samples],
                        vec![0.0; n_groups],
                    )
                },
                |(ys, os, ws, us, logits), (gene, (((beta, fit), dev), fail))| {
                    let row = gene * n_samples;
                    *dev = 0.0;
                    for (g, m) in members.iter().enumerate() {
                        let k = m.len();
                        for (slot, &s) in m.iter().enumerate() {
                            ys[slot] = prop[row + s];
                            os[slot] = offset.get(gene, s, n_samples);
                            ws[slot] = weights[row + s];
                        }
                        let (logit_g, dev_g, conv) =
                            fit_group(&ys[..k], &os[..k], &ws[..k], zero_offset[g], &mut us[..k]);
                        for (slot, &s) in m.iter().enumerate() {
                            fit[s] = us[slot];
                        }
                        logits[g] = logit_g;
                        *dev += dev_g.max(0.0);
                        if !conv {
                            *fail = true;
                        }
                    }
                    let solved = lu.solve(MatRef::from_column_major_slice(logits, n_groups, 1));
                    for (c, b) in beta.iter_mut().enumerate() {
                        *b = solved[(c, 0)];
                    }
                },
            );
    } else {
        coefficients
            .par_chunks_mut(n_coef)
            .zip(fitted.par_chunks_mut(n_samples))
            .zip(deviance.par_iter_mut())
            .zip(iter.par_iter_mut())
            .zip(failed.par_iter_mut())
            .enumerate()
            .for_each_init(
                || (IwlsScratch::new(n_samples, n_coef), vec![0.0; n_samples]),
                |(s, os), (gene, ((((beta, fit), dev), it), fail))| {
                    let row = gene * n_samples;
                    for (sample, o) in os.iter_mut().enumerate() {
                        *o = offset.get(gene, sample, n_samples);
                    }
                    let (d, i, f) = fit_iwls(
                        s,
                        &prop[row..row + n_samples],
                        os,
                        &weights[row..row + n_samples],
                        design,
                        n_coef,
                        beta,
                        fit,
                    );
                    *dev = d.max(0.0);
                    *it = i;
                    *fail = f;
                },
            );
    }

    Ok(BinFit {
        coefficients,
        unshrunk_coefficients: None,
        fitted,
        deviance,
        iter,
        failed,
        one_way,
        df_residual: n_samples - n_coef,
    })
}

/// Checks paired counts and design before a fit.
///
/// ### Params
///
/// * `input` - Counts and design
///
/// ### Returns
///
/// `Ok(())`, or [`EdgeErrors`] naming the first problem.
pub(crate) fn validate<T: EdgeFloat>(input: &BinInput<'_, T>) -> Result<(), EdgeErrors> {
    check_counts(input.successes, input.n_genes, input.n_samples)?;
    check_counts(input.failures, input.n_genes, input.n_samples)?;
    if input.design.len() != input.n_samples * input.n_coef {
        return Err(EdgeErrors::LengthMismatch {
            name: "design",
            expected: input.n_samples * input.n_coef,
            got: input.design.len(),
        });
    }
    if input.n_coef == 0 || input.n_coef > input.n_samples {
        return Err(EdgeErrors::InvalidArgument(format!(
            "need between 1 and {} coefficients, got {}",
            input.n_samples, input.n_coef
        )));
    }
    let rank = matrix_rank(input.design, input.n_samples, input.n_coef)?;
    if rank < input.n_coef {
        return Err(EdgeErrors::DesignNotFullRank {
            n_cols: input.n_coef,
            rank,
        });
    }
    Ok(())
}

/// Checks a prior count.
///
/// ### Params
///
/// * `prior_count` - The prior count
///
/// ### Returns
///
/// `Ok(())`, or [`EdgeErrors::InvalidArgument`] if negative or not finite.
pub(crate) fn check_prior_count(prior_count: f64) -> Result<(), EdgeErrors> {
    if !prior_count.is_finite() || prior_count < 0.0 {
        return Err(EdgeErrors::InvalidArgument(format!(
            "prior_count must be non-negative and finite, got {prior_count}"
        )));
    }
    Ok(())
}

///////////////
// Front end //
///////////////

/// Fits a binomial GLM per gene to paired counts, edgeR's `binFit`.
///
/// ### Params
///
/// * `input` - Counts and design
/// * `offset` - Log-odds offsets, or `None` for zero
/// * `prior_count` - Added as `ceiling(prior_count) / 2` to both counts before
///   refitting the reported coefficients. The deviance, the fitted values and
///   the unshrunk coefficients come from the raw counts. edgeR's default is 1.
///
/// ### Returns
///
/// The fit, or [`EdgeErrors`] for mismatched shapes, negative counts or a rank
/// deficient design.
///
/// ### References
///
/// Chen and Smyth, edgeR 5.0 (`binFit`)
pub fn bin_fit<T: EdgeFloat>(
    input: &BinInput<'_, T>,
    offset: Option<&Recycled<f64>>,
    prior_count: f64,
) -> Result<BinFit, EdgeErrors> {
    validate(input)?;
    check_prior_count(prior_count)?;
    let zero = Recycled::scalar(0.0);
    let offset = match offset {
        Some(o) => {
            o.validate(input.n_genes, input.n_samples)?;
            o
        }
        None => &zero,
    };
    let p = prepare(input.successes, input.failures, input.n_samples, 0.0);
    let mut fit = fit_prepared(&p.prop, &p.coverage, offset, input)?;
    shrink(&mut fit, input, offset, prior_count)?;
    Ok(fit)
}

/// Swaps in coefficients refitted with `ceiling(prior_count) / 2` added to
/// both counts, keeping the raw ones as the unshrunk coefficients.
///
/// ### Params
///
/// * `fit` - The raw fit, updated in place
/// * `input` - Counts and design
/// * `offset` - Offsets
/// * `prior_count` - Prior count; zero leaves the fit alone
///
/// ### Returns
///
/// `Ok(())`, or [`EdgeErrors`] if the refit fails.
pub(crate) fn shrink<T: EdgeFloat>(
    fit: &mut BinFit,
    input: &BinInput<'_, T>,
    offset: &Recycled<f64>,
    prior_count: f64,
) -> Result<(), EdgeErrors> {
    if prior_count <= 0.0 {
        return Ok(());
    }
    let p = prepare(
        input.successes,
        input.failures,
        input.n_samples,
        prior_count.ceil() / 2.0,
    );
    let shrunk = fit_prepared(&p.prop, &p.coverage, offset, input)?.coefficients;
    fit.unshrunk_coefficients = Some(std::mem::replace(&mut fit.coefficients, shrunk));
    Ok(())
}
