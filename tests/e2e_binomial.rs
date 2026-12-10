//! End-to-end parity for the binomial GLMs: `binFit`, `binQLFit` and
//! `binQLFTest` from edgeR 5.0.
//!
//! The dataset is 400 regions by 12 samples of beta-binomial counts, with the
//! last few rows planted at the degenerate ends: no successes, no failures,
//! uncovered samples, a coverage of one and a near-saturated region. The
//! group-only design takes the one-way path; the additive one goes through IWLS.
//!
//! Tolerances come from
//! `EDGE_RS_TOL_REPORT=1 cargo test --release --test e2e_binomial -- --nocapture`.

mod common;

use common::{Tol, assert_close, assert_close_scalar};

use edge_rs::binomial::{BinInput, bin_fit, bin_ql_fit, bin_ql_ftest};
use edge_rs::glm::test::Tested;
use edge_rs::glm::threshold::FTestThreshold;
use edge_rs::prelude::Recycled;

////////////////
// Tolerances //
////////////////

/// Coefficients and log odds ratios. IWLS stops on the deviance, so a
/// coefficient near zero only agrees absolutely. Needs `0` beyond a `1.2e-10`
/// absolute floor.
const TOL_COEF: Tol = Tol::new(1e-9, 1e-9);

/// Residual deviance. Needs `9.3e-15`.
const TOL_DEVIANCE: Tol = Tol::new(1e-10, 1e-9);

/// Average log-CPM, adjusted deviance and df, and the squeezed
/// quasi-dispersions. Needs `2.8e-10`, bound by `df_prior`.
const TOL_QL: Tol = Tol::new(1e-8, 1e-9);

/// F statistics, including the threshold ones inverted from a p-value near
/// one. Needs `2.2e-7` beyond a `4.6e-11` absolute floor.
const TOL_F: Tol = Tol::new(1e-6, 1e-9);

/// P-values. Needs `4.3e-9`.
const TOL_P_VALUE: Tol = Tol::new(1e-7, 1e-300);

/////////////
// Loading //
/////////////

/// The paired counts and both designs.
struct Loaded {
    /// Successes, row-major `n_genes * n_samples`.
    successes: Vec<f64>,
    /// Failures, same shape.
    failures: Vec<f64>,
    /// Number of regions.
    n_genes: usize,
    /// Number of samples.
    n_samples: usize,
    /// Group plus batch design, row-major.
    design: Vec<f64>,
    /// Columns of `design`.
    n_coef: usize,
    /// Group-only design, row-major.
    design_grp: Vec<f64>,
    /// Columns of `design_grp`.
    n_coef_grp: usize,
}

impl Loaded {
    /// The input for one of the two designs.
    ///
    /// ### Params
    ///
    /// * `grp` - The group-only design rather than the additive one
    ///
    /// ### Returns
    ///
    /// A borrowed input.
    fn input(&self, grp: bool) -> BinInput<'_, f64> {
        let (design, n_coef) = if grp {
            (self.design_grp.as_slice(), self.n_coef_grp)
        } else {
            (self.design.as_slice(), self.n_coef)
        };
        BinInput {
            successes: &self.successes,
            failures: &self.failures,
            n_genes: self.n_genes,
            n_samples: self.n_samples,
            design,
            n_coef,
        }
    }
}

/// Reads the binomial fixtures.
///
/// ### Returns
///
/// The loaded dataset.
fn load() -> Loaded {
    let (successes, n_genes, n_samples) = common::matrix("bin_successes.csv");
    let (failures, _, _) = common::matrix("bin_failures.csv");
    let (design, _, n_coef) = common::matrix("bin_design.csv");
    let (design_grp, _, n_coef_grp) = common::matrix("bin_design_grp.csv");
    Loaded {
        successes,
        failures,
        n_genes,
        n_samples,
        design,
        n_coef,
        design_grp,
        n_coef_grp,
    }
}

/// Column-major coefficient columns `prefix1..prefixN` as one row-major matrix.
///
/// ### Params
///
/// * `t` - The table
/// * `prefix` - Column name prefix
/// * `n_coef` - Number of columns
///
/// ### Returns
///
/// Row-major `n_rows * n_coef`.
fn coef_matrix(t: &common::Table, prefix: &str, n_coef: usize) -> Vec<f64> {
    let cols: Vec<&[f64]> = (1..=n_coef)
        .map(|k| t.column(&format!("{prefix}{k}")))
        .collect();
    (0..t.n_rows())
        .flat_map(|g| cols.iter().map(move |c| c[g]))
        .collect()
}

/////////
// Fit //
/////////

#[test]
fn test_bin_fit_matches_edger() {
    let l = load();
    let s = common::scalars();
    for (grp, file) in [(true, "bin_fit_grp.csv"), (false, "bin_fit_add.csv")] {
        let input = l.input(grp);
        let want = common::table(file);
        let fit = bin_fit(&input, None, 1.0).expect("bin_fit failed");
        assert_eq!(fit.one_way, grp, "{file}: path");
        assert_close(
            &fit.coefficients,
            &coef_matrix(&want, "coef", input.n_coef),
            TOL_COEF,
            &format!("{file}/coef"),
        );
        assert_close(
            fit.unshrunk_coefficients
                .as_deref()
                .expect("prior count set"),
            &coef_matrix(&want, "unshrunk", input.n_coef),
            TOL_COEF,
            &format!("{file}/unshrunk"),
        );
        assert_close(
            &fit.deviance,
            want.column("deviance"),
            TOL_DEVIANCE,
            &format!("{file}/deviance"),
        );
    }
    assert_eq!(s.get_usize("bin", "fit_grp_method_oneway"), 1);
}

#[test]
fn test_bin_fit_with_offsets_matches_edger() {
    // Non-zero offsets push the one-way path onto its Newton iteration.
    let l = load();
    let want = common::table("bin_fit_offset.csv");
    let (offset, _, _) = common::matrix("bin_offset.csv");
    let offset = Recycled::by_sample(offset);
    let input = l.input(true);
    let fit = bin_fit(&input, Some(&offset), 0.0).expect("bin_fit failed");
    assert!(fit.unshrunk_coefficients.is_none());
    assert_close(
        &fit.coefficients,
        &coef_matrix(&want, "coef", input.n_coef),
        TOL_COEF,
        "bin_offset/coef",
    );
    assert_close(
        &fit.deviance,
        want.column("deviance"),
        TOL_DEVIANCE,
        "bin_offset/deviance",
    );
}

////////
// QL //
////////

#[test]
fn test_bin_ql_fit_matches_edger() {
    let l = load();
    let want = common::table("bin_ql.csv");
    let s = common::scalars();
    let fit = bin_ql_fit(&l.input(false), None).expect("bin_ql_fit failed");

    assert_close(
        &fit.ave_log_cpm,
        want.column("ave_log_cpm"),
        TOL_QL,
        "bin_ql/ave_log_cpm",
    );
    assert_close(
        &fit.fit.deviance,
        want.column("deviance"),
        TOL_DEVIANCE,
        "bin_ql/deviance",
    );
    assert_close(
        &fit.df_residual_adj,
        want.column("df_residual_adj"),
        TOL_QL,
        "bin_ql/df_residual_adj",
    );
    assert_close(
        &fit.deviance_adj,
        want.column("deviance_adj"),
        TOL_QL,
        "bin_ql/deviance_adj",
    );
    assert_eq!(fit.df_prior.len(), s.get_usize("bin", "ql_df_prior_len"));
    assert_eq!(fit.s2_prior.len(), s.get_usize("bin", "ql_s2_prior_len"));
    assert_close(
        &fit.df_prior,
        want.column("df_prior"),
        TOL_QL,
        "bin_ql/df_prior",
    );
    assert_close(
        &fit.s2_prior,
        want.column("s2_prior"),
        TOL_QL,
        "bin_ql/s2_prior",
    );
    assert_close(
        &fit.s2_post,
        want.column("s2_post"),
        TOL_QL,
        "bin_ql/s2_post",
    );
    assert_close_scalar(
        fit.average_ql_dispersion,
        s.get("bin", "ql_average_ql_dispersion"),
        TOL_QL,
        "bin_ql/average_ql_dispersion",
    );
}

#[test]
fn test_bin_ql_ftest_matches_edger() {
    let l = load();
    let want = common::table("bin_ql_test.csv");
    let input = l.input(false);
    let fit = bin_ql_fit(&input, None).expect("bin_ql_fit failed");
    let contrast = Tested::Contrast {
        values: vec![0.0, 1.0, -1.0, 0.0],
        n_contrasts: 1,
    };

    let plain = bin_ql_ftest(&input, &fit, &Tested::Coef(vec![1]), None).expect("binQLFTest");
    assert_close(
        &plain.log_or,
        want.column("logOR"),
        TOL_COEF,
        "bin_test/logOR",
    );
    assert_close(
        &plain.df_total,
        want.column("df_total"),
        TOL_QL,
        "bin_test/df_total",
    );
    assert_close(&plain.f_stat, want.column("F"), TOL_F, "bin_test/F");
    assert_close(
        &plain.p_value,
        want.column("PValue"),
        TOL_P_VALUE,
        "bin_test/PValue",
    );

    let con = bin_ql_ftest(&input, &fit, &contrast, None).expect("binQLFTest");
    assert_close(
        &con.log_or,
        want.column("con_logOR"),
        TOL_COEF,
        "bin_test/con_logOR",
    );
    assert_close(&con.f_stat, want.column("con_F"), TOL_F, "bin_test/con_F");
    assert_close(
        &con.p_value,
        want.column("con_PValue"),
        TOL_P_VALUE,
        "bin_test/con_PValue",
    );

    for (tested, lor, upshot, label) in [
        (Tested::Coef(vec![1]), vec![1.0], true, "upshot"),
        (Tested::Coef(vec![1]), vec![1.0], false, "treat"),
        (Tested::Coef(vec![1, 2]), vec![1.0, 0.5], true, "multi"),
        (contrast.clone(), vec![0.5], true, "con_lor"),
    ] {
        let threshold = FTestThreshold::new(lor, upshot);
        let got = bin_ql_ftest(&input, &fit, &tested, Some(&threshold)).expect("binQLFTest");
        assert_close(
            &got.f_stat,
            want.column(&format!("{label}_F")),
            TOL_F,
            &format!("bin_test/{label}_F"),
        );
        assert_close(
            &got.p_value,
            want.column(&format!("{label}_PValue")),
            TOL_P_VALUE,
            &format!("bin_test/{label}_PValue"),
        );
    }
}

#[test]
fn test_bin_ql_on_the_one_way_design_matches_edger() {
    let l = load();
    let want = common::table("bin_ql_grp.csv");
    let input = l.input(true);
    let fit = bin_ql_fit(&input, None).expect("bin_ql_fit failed");
    assert_close(
        &fit.s2_post,
        want.column("s2_post"),
        TOL_QL,
        "bin_grp/s2_post",
    );
    let got = bin_ql_ftest(&input, &fit, &Tested::Coef(vec![1, 2]), None).expect("binQLFTest");
    assert_close(&got.f_stat, want.column("F"), TOL_F, "bin_grp/F");
    assert_close(
        &got.p_value,
        want.column("PValue"),
        TOL_P_VALUE,
        "bin_grp/PValue",
    );
}
