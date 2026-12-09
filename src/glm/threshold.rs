//! Quasi-likelihood F tests against a fold-change threshold (TREAT and UPSHOT).
//!
//! Port of edgeR 5.0's `ftest_engine` (`src/ftest.c`), shared by the negative
//! binomial [`glm_ql_ftest`](crate::glm::test::glm_ql_ftest) and the binomial
//! [`bin_ql_ftest`](crate::binomial::bin_ql_ftest). The family only enters
//! through the null refit, passed in as a closure.
//!
//! For each quadrature node, genes whose `|logFC|` clears the scaled threshold
//! are refitted at every corner of the `[-lfc, lfc]` box, pinning the tested
//! coefficients at `min(lfc, |logFC|)` with each sign. The smallest corner
//! deviance gives that node's F test. UPSHOT averages the node p-values over a
//! uniform prior on the true fold change; plain TREAT averages the point-null
//! and worst-corner p-values.

use crate::numeric::dist::{f_isf, f_sf};
use crate::prelude::*;

////////////
// Consts //
////////////

/// UPSHOT Gauss-quadrature nodes, as fractions of `lfc`. Verbatim from edgeR.
const GQ_NODES: [f64; 8] = [
    0.1784842, 0.3512318, 0.5126905, 0.6576712, 0.7815140, 0.8802392, 0.9506755, 0.9905755,
];

/// Weights for [`GQ_NODES`]. Verbatim from edgeR.
const GQ_WEIGHTS: [f64; 8] = [
    0.1765627, 0.1680041, 0.1540458, 0.1351364, 0.1118839, 0.0850362, 0.0554595, 0.0241483,
];

/// Weight on the centre node (true fold change zero), which is the point-null
/// p-value. Verbatim from edgeR.
const GQ_CENTRE: f64 = 0.08972310;

///////////
// Types //
///////////

/// A fold-change threshold for a quasi-likelihood F test.
#[derive(Clone, Debug)]
pub struct FTestThreshold {
    /// Log2 fold-change threshold per tested coefficient, non-negative. One
    /// value is recycled over all of them.
    pub lfc: Vec<f64>,
    /// Integrate over a uniform prior on the true fold change (UPSHOT, edgeR's
    /// default) rather than averaging the point and worst-case p-values (TREAT).
    pub upshot: bool,
}

impl FTestThreshold {
    /// Builds a threshold.
    ///
    /// ### Params
    ///
    /// * `lfc` - Log2 fold-change threshold per tested coefficient
    /// * `upshot` - UPSHOT rather than TREAT
    ///
    /// ### Returns
    ///
    /// The threshold.
    pub fn new(lfc: Vec<f64>, upshot: bool) -> Self {
        Self { lfc, upshot }
    }

    /// The per-coefficient thresholds, recycled and checked.
    ///
    /// ### Params
    ///
    /// * `n_tested` - Number of tested coefficients
    ///
    /// ### Returns
    ///
    /// One threshold per tested coefficient, or [`EdgeErrors::InvalidArgument`]
    /// for a negative or non-finite value or a length that is neither one nor
    /// `n_tested`.
    pub(crate) fn resolve(&self, n_tested: usize) -> Result<Vec<f64>, EdgeErrors> {
        if self.lfc.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(EdgeErrors::InvalidArgument(format!(
                "lfc must be non-negative and finite, got {:?}",
                self.lfc
            )));
        }
        match self.lfc.len() {
            1 => Ok(vec![self.lfc[0]; n_tested]),
            n if n == n_tested => Ok(self.lfc.clone()),
            n => Err(EdgeErrors::LengthMismatch {
                name: "lfc",
                expected: n_tested,
                got: n,
            }),
        }
    }
}

/// Everything the threshold engine needs, family aside.
pub(crate) struct ThresholdProblem<'a> {
    /// Number of genes.
    pub n_genes: usize,
    /// Number of samples.
    pub n_samples: usize,
    /// Number of tested coefficients.
    pub n_tested: usize,
    /// Point-null likelihood ratio per gene, `null - full` deviance.
    pub lr: &'a [f64],
    /// Full-model deviance per gene.
    pub deviance: &'a [f64],
    /// Posterior quasi-dispersion per gene.
    pub s2_post: &'a [f64],
    /// Denominator degrees of freedom per gene.
    pub df_total: &'a [f64],
    /// Log2 threshold per tested coefficient.
    pub lfc: &'a [f64],
    /// Log2 fold change compared against the threshold, row-major
    /// `n_genes * n_tested`. Unshrunk where the fit has them.
    pub log_fc: &'a [f64],
    /// Tested columns of the design, row-major `n_samples * n_tested`, in the
    /// same order as `lfc` and `log_fc`.
    pub design_tested: &'a [f64],
    /// Offsets the corner offsets are built on. `None` is zero (binomial).
    pub offset: Option<&'a Recycled<f64>>,
    /// UPSHOT rather than TREAT.
    pub upshot: bool,
}

/////////////
// Engine  //
/////////////

/// QL F statistics and p-values against a fold-change threshold.
///
/// ### Params
///
/// * `p` - The problem
/// * `refit` - Fits the null model to the given genes at the given offsets
///   (row-major `genes.len() * n_samples`) and returns one deviance per gene
///
/// ### Returns
///
/// `(F, p_value)` per gene. Without a positive threshold this is the plain QL
/// F test. Otherwise the p-value is the TREAT or UPSHOT one and `F` its upper
/// F quantile, as edgeR reports it.
pub(crate) fn threshold_ftest(
    p: &ThresholdProblem<'_>,
    refit: impl Fn(&[usize], &[f64]) -> Result<Vec<f64>, EdgeErrors>,
) -> Result<(Vec<f64>, Vec<f64>), EdgeErrors> {
    let n_tested = p.n_tested as f64;
    let mut f_stat = Vec::with_capacity(p.n_genes);
    let mut p_base = Vec::with_capacity(p.n_genes);
    for gene in 0..p.n_genes {
        let f = p.lr[gene].max(0.0) / n_tested / p.s2_post[gene];
        f_stat.push(f);
        p_base.push(f_sf(f, n_tested, p.df_total[gene])?);
    }
    if !p.lfc.iter().any(|v| *v > 0.0) {
        return Ok((f_stat, p_base));
    }

    let nodes: &[f64] = if p.upshot { &GQ_NODES } else { &[1.0] };
    let n_corners = 1usize << p.n_tested;
    let ln2 = std::f64::consts::LN_2;

    let mut p_value: Vec<f64> = if p.upshot {
        p_base.iter().map(|v| GQ_CENTRE * v).collect()
    } else {
        p_base.clone()
    };

    for (node, &scale) in nodes.iter().enumerate() {
        // Genes inside the scaled interval cannot reject: node p-value 1.
        let selected: Vec<usize> = (0..p.n_genes)
            .filter(|&gene| {
                (0..p.n_tested)
                    .any(|c| p.log_fc[gene * p.n_tested + c].abs() * ln2 > p.lfc[c] * scale * ln2)
            })
            .collect();
        let mut node_p = vec![1.0; p.n_genes];

        if !selected.is_empty() {
            let mut min_dev = vec![f64::MAX; selected.len()];
            let mut offsets = vec![0.0; selected.len() * p.n_samples];
            let mut pinned = vec![0.0; p.n_tested];
            for corner in 0..n_corners {
                for (j, &gene) in selected.iter().enumerate() {
                    for (c, slot) in pinned.iter_mut().enumerate() {
                        let sign = if (corner >> c) & 1 == 1 { 1.0 } else { -1.0 };
                        let bound = (p.lfc[c] * scale * ln2)
                            .min(p.log_fc[gene * p.n_tested + c].abs() * ln2);
                        *slot = bound * sign;
                    }
                    let row = &mut offsets[j * p.n_samples..(j + 1) * p.n_samples];
                    for (sample, out) in row.iter_mut().enumerate() {
                        // The base offset seeds the sum, as in edgeR, so the
                        // rounding matches.
                        let mut e = p.offset.map_or(0.0, |o| o.get(gene, sample, p.n_samples));
                        for (c, v) in pinned.iter().enumerate() {
                            e += p.design_tested[sample * p.n_tested + c] * v;
                        }
                        *out = e;
                    }
                }
                let dev = refit(&selected, &offsets)?;
                for (m, d) in min_dev.iter_mut().zip(dev) {
                    *m = m.min(d);
                }
            }
            for (j, &gene) in selected.iter().enumerate() {
                let lr = (min_dev[j] - p.deviance[gene]).max(0.0);
                node_p[gene] = f_sf(lr / n_tested / p.s2_post[gene], n_tested, p.df_total[gene])?;
            }
        }

        if p.upshot {
            for (out, v) in p_value.iter_mut().zip(&node_p) {
                *out += GQ_WEIGHTS[node] * v;
            }
        } else {
            for gene in 0..p.n_genes {
                p_value[gene] = (p_base[gene] + node_p[gene]) / 2.0;
            }
        }
    }

    // The threshold p-value has no natural statistic: invert the F tail. The
    // UPSHOT weights sum to one only up to rounding, so a p-value can sit an
    // ulp above one, where R's `qf` gives NaN; clamp so it gives zero.
    for gene in 0..p.n_genes {
        f_stat[gene] = f_isf(p_value[gene].min(1.0), n_tested, p.df_total[gene])?;
    }
    Ok((f_stat, p_value))
}
