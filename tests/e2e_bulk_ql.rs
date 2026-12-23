//! End-to-end parity for the quasi-likelihood chain: `glmQLFit` then
//! `glmQLFTest`.
//!
//! Matches edgeR's `s2.post`, `F` and `PValue` columns. Abundances come from the
//! fixture, not a fresh `estimate_disp` run (gated in `e2e_bulk_classic.rs`).
//!
//! Both pipelines are covered. The current one carries `df.residual.adj`,
//! `deviance.adj` and `average.ql.dispersion`; the legacy one carries
//! `df.residual.zeros` instead, and is the only one where the Poisson bound
//! acts. On the near-Poisson dataset the bound moves 83 of 226 p-values under
//! the legacy pipeline and none under the current one, matching edgeR, which
//! forces the flag off when `df.residual.zeros` is absent.
//!
//! Tolerances come from
//! `EDGE_RS_TOL_REPORT=1 cargo test --release --test e2e_bulk_ql -- --nocapture`.

mod common;

use common::{Tol, assert_close, assert_close_scalar};

use edge_rs::glm::ql_fit::{QlFitParams, glm_ql_fit};
use edge_rs::glm::test::{GlmTestInput, Tested, TreatNull, glm_lrt, glm_ql_ftest, glm_treat};
use edge_rs::glm::threshold::FTestThreshold;
use edge_rs::prelude::Recycled;

////////////////
// Tolerances //
////////////////

/// Coefficients from the quasi-likelihood fit. As for the plain GLM, the stopping
/// rule is on the deviance, so the absolute leg does the work. Needs `0` beyond
/// a `2e-3` absolute floor.
const TOL_COEF: Tol = Tol::new(1e-5, 2e-3);

/// Residual deviance at a supplied dispersion. Needs `7.9e-7`.
const TOL_DEVIANCE: Tol = Tol::new(1e-5, 1e-9);

/// Residual deviance when `glm_ql_fit` estimates the dispersion itself. That
/// dispersion is only pinned to the Brent tolerance on its fourth root, and the
/// objective is flat enough at a near-Poisson dispersion that last-bit noise
/// moves edgeR's optimum by `8e-5`. Needs `3.2e-5`.
const TOL_QL_DEVIANCE: Tol = Tol::new(1e-4, 1e-9);

/// Posterior and prior quasi-likelihood dispersions, and the adjusted residual
/// degrees of freedom. These run the deviance through the Chebyshev
/// approximation in `src/ql/chebyshev.rs` and then through `squeezeVar`.
///
/// Needs `4.4e-5`, bound by `df_residual_adj` on the unbalanced set; `s2_post`
/// needs only `3.9e-6`.
const TOL_S2: Tol = Tol::new(2e-4, 1e-9);

/// Prior degrees of freedom from the empirical Bayes fit. Needs `3.3e-6`.
const TOL_DF_PRIOR: Tol = Tol::new(1e-5, 1e-9);

/// F statistics. Needs `0` beyond a `1e-4` absolute floor, which covers F around
/// `1e-4` (a p-value of one either way).
const TOL_F: Tol = Tol::new(1e-5, 1e-4);

/// P-values on the natural scale. Needs `1.6e-4`.
const TOL_P_VALUE: Tol = Tol::new(1e-3, 1e-300);

/// Everything on the weighted fit. Varying observation weights slow the
/// Levenberg damping, so the deviance stops further from its optimum and the
/// adjusted quantities inherit that. Needs `2.0e-4`, bound by `deviance_adj`.
const TOL_WEIGHTED: Tol = Tol::new(5e-4, 1e-9);

/// F statistics on the weighted fit and under a two-coefficient threshold,
/// where every corner is its own refit. Needs `8.6e-5` beyond the `1e-4`
/// absolute floor.
const TOL_REFIT_F: Tol = Tol::new(2e-4, 1e-4);

/// P-values on the weighted fit. The F error above lands on genes with small
/// p-values and large denominator degrees of freedom. Needs `7.1e-4`.
const TOL_WEIGHTED_P_VALUE: Tol = Tol::new(2e-3, 1e-300);

/// P-values as `log(p)`. Needs `0` beyond a `1e-3` absolute floor (covers `p`
/// near one).
const TOL_LOG_P: Tol = Tol::new(1e-5, 1e-3);

/////////////
// Loading //
/////////////

/// One dataset's fixture prefix and shape.
struct Dataset {
    /// Fixture prefix.
    tag: &'static str,
    /// Number of design columns.
    n_coef: usize,
}

/// The three bulk datasets.
const DATASETS: [Dataset; 3] = [
    Dataset {
        tag: "fac",
        n_coef: 3,
    },
    Dataset {
        tag: "unbal",
        n_coef: 4,
    },
    Dataset {
        tag: "pois",
        n_coef: 2,
    },
];

/// The retained counts, design and offsets for one dataset.
struct Loaded {
    /// Counts of retained genes, row-major.
    counts: Vec<f64>,
    /// Retained gene count.
    n_genes: usize,
    /// Sample count.
    n_samples: usize,
    /// Design, row-major `n_samples * n_coef`.
    design: Vec<f64>,
    /// Number of design columns.
    n_coef: usize,
    /// Log offsets, one per sample.
    offset: Recycled<f64>,
    /// Average log-CPM per gene, as `estimateDisp` reported it.
    ave_log_cpm: Vec<f64>,
    /// Trended dispersion, which the legacy pipeline requires.
    trended: Vec<f64>,
}

/// Loads one dataset.
///
/// ### Params
///
/// * `d` - Dataset description
///
/// ### Returns
///
/// Everything the quasi-likelihood fit needs, taken from the fixtures.
fn load(d: &Dataset) -> Loaded {
    let counts_t = common::table(&format!("{}_kept_counts.csv", d.tag));
    let n_genes = counts_t.n_rows();
    let n_samples = counts_t.n_cols();
    let counts = counts_t.row_major_counts();

    let (design, _, n_coef) = common::matrix(&format!("{}_design.csv", d.tag));
    assert_eq!(n_coef, d.n_coef, "{}: unexpected design width", d.tag);

    let ks = common::table(&format!("{}_kept_samples.csv", d.tag));
    let disp = common::table(&format!("{}_disp.csv", d.tag));

    Loaded {
        counts,
        n_genes,
        n_samples,
        design,
        n_coef,
        offset: Recycled::by_sample(ks.column("offset").to_vec()),
        ave_log_cpm: disp.column("ave_log_cpm").to_vec(),
        trended: disp.column("trended").to_vec(),
    }
}

//////////////////////////
// The current pipeline //
//////////////////////////

#[test]
fn test_glm_ql_fit_matches_edger() {
    let s = common::scalars();

    for d in &DATASETS {
        let l = load(d);
        let want = common::table(&format!("{}_ql.csv", d.tag));

        // `dispersion = None` estimates the NB dispersion from the most abundant
        // genes. The fixture uses glmQLFit.default
        // for the same reason: the DGEList method hardcodes a top decile.
        let fit = glm_ql_fit(
            &l.counts,
            l.n_genes,
            l.n_samples,
            &l.design,
            l.n_coef,
            None,
            &l.offset,
            None,
            &l.ave_log_cpm,
            None,
        )
        .expect("glm_ql_fit failed");

        assert_close_scalar(
            fit.average_ql_dispersion
                .expect("the current pipeline reports an average quasi-dispersion"),
            s.get(d.tag, "ql_average_ql_dispersion"),
            TOL_S2,
            &format!("{}/average_ql_dispersion", d.tag),
        );
        assert_close_scalar(
            fit.dispersion.get(0, 0, l.n_samples),
            s.get(d.tag, "ql_dispersion"),
            TOL_S2,
            &format!("{}/resolved_dispersion", d.tag),
        );

        // Every gene, unmasked: the prior count bounds the empty-group genes.
        let mut want_coef = Vec::with_capacity(l.n_genes * l.n_coef);
        for g in 0..l.n_genes {
            for c in 0..l.n_coef {
                want_coef.push(want.column(&format!("coef{}", c + 1))[g]);
            }
        }
        assert_close(
            &fit.coefficients,
            &want_coef,
            TOL_COEF,
            &format!("{}/ql_coefficients", d.tag),
        );

        assert_close(
            &fit.s2_post,
            want.column("s2_post"),
            TOL_S2,
            &format!("{}/s2_post", d.tag),
        );
        assert_close(
            &fit.deviance,
            want.column("deviance"),
            TOL_QL_DEVIANCE,
            &format!("{}/ql_deviance", d.tag),
        );

        // s2.prior and df.prior are length one or n_genes (trended vs robust),
        // so both are compared recycled.
        let n = l.n_genes;
        let s2_prior: Vec<f64> = (0..n)
            .map(|g| fit.s2_prior[g % fit.s2_prior.len()])
            .collect();
        assert_close(
            &s2_prior,
            want.column("s2_prior"),
            TOL_S2,
            &format!("{}/s2_prior", d.tag),
        );
        assert_eq!(
            fit.s2_prior.len(),
            s.get_usize(d.tag, "ql_s2_prior_len"),
            "{}: s2_prior length",
            d.tag
        );

        let df_prior: Vec<f64> = (0..n)
            .map(|g| fit.df_prior[g % fit.df_prior.len()])
            .collect();
        assert_close(
            &df_prior,
            want.column("df_prior"),
            TOL_DF_PRIOR,
            &format!("{}/df_prior", d.tag),
        );
        assert_eq!(
            fit.df_prior.len(),
            s.get_usize(d.tag, "ql_df_prior_len"),
            "{}: df_prior length",
            d.tag
        );

        let adj = fit
            .df_residual_adj
            .as_ref()
            .expect("the current pipeline reports adjusted residual degrees of freedom");
        assert_close(
            adj,
            want.column("df_residual_adj"),
            TOL_S2,
            &format!("{}/df_residual_adj", d.tag),
        );
        let dev_adj = fit
            .deviance_adj
            .as_ref()
            .expect("the current pipeline reports an adjusted deviance");
        assert_close(
            dev_adj,
            want.column("deviance_adj"),
            TOL_S2,
            &format!("{}/deviance_adj", d.tag),
        );

        assert!(
            fit.df_residual_zeros.is_none(),
            "{}: df_residual_zeros marks the legacy pipeline and must be absent here",
            d.tag
        );
    }
}

#[test]
fn test_glm_ql_ftest_matches_edger() {
    let s = common::scalars();

    for d in &DATASETS {
        let l = load(d);
        let want = common::table(&format!("{}_ql.csv", d.tag));

        let fit = glm_ql_fit(
            &l.counts,
            l.n_genes,
            l.n_samples,
            &l.design,
            l.n_coef,
            None,
            &l.offset,
            None,
            &l.ave_log_cpm,
            None,
        )
        .expect("glm_ql_fit failed");

        let base = fit.as_glm_fit();
        let ql = fit.ql_summary();
        assert!(
            ql.df_residual_zeros.is_none(),
            "the current pipeline has no df.residual.zeros"
        );

        let input = GlmTestInput {
            counts: &l.counts,
            n_genes: l.n_genes,
            n_samples: l.n_samples,
            design: &l.design,
            n_coef: l.n_coef,
            dispersion: &fit.dispersion,
            offset: &l.offset,
            weights: None,
            log_cpm: Some(&l.ave_log_cpm),
        };

        let got = glm_ql_ftest(&input, &base, &ql, &Tested::Coef(vec![1]), false, None)
            .expect("glm_ql_ftest failed");

        assert_close(
            &got.statistic,
            want.column("F"),
            TOL_F,
            &format!("{}/qlf_F", d.tag),
        );
        assert_close(
            &got.p_value,
            want.column("PValue"),
            TOL_P_VALUE,
            &format!("{}/qlf_PValue", d.tag),
        );

        let got_log: Vec<f64> = got.p_value.iter().map(|p| p.ln()).collect();
        assert_close(
            &got_log,
            want.column("logPValue"),
            TOL_LOG_P,
            &format!("{}/qlf_logPValue", d.tag),
        );

        let df_total = got
            .df_total
            .as_ref()
            .expect("the F test reports denominator df");
        assert_close(
            df_total,
            want.column("df_total"),
            TOL_DF_PRIOR,
            &format!("{}/qlf_df_total", d.tag),
        );
        assert_close_scalar(
            got.df_test,
            s.get(d.tag, "qlf_df_test"),
            Tol::rel(0.0),
            &format!("{}/qlf_df_test", d.tag),
        );
    }
}

#[test]
fn test_robust_ql_fit_with_outliers_matches_edger() {
    // Outliers are judged against the refitted prior from limma 4.0.1 on.
    let counts_t = common::table("outlier_counts.csv");
    let (n_genes, n_samples) = (counts_t.n_rows(), counts_t.n_cols());
    let counts = counts_t.row_major_counts();
    let (design, _, n_coef) = common::matrix("outlier_design.csv");
    let want = common::table("outlier_ql.csv");
    let ave_log_cpm = want.column("ave_log_cpm");

    let lib_size = |s: usize| counts.iter().skip(s).step_by(n_samples).sum::<f64>();
    let offset = Recycled::by_sample((0..n_samples).map(|s| lib_size(s).ln()).collect());

    let fit = glm_ql_fit(
        &counts,
        n_genes,
        n_samples,
        &design,
        n_coef,
        None,
        &offset,
        None,
        ave_log_cpm,
        Some(QlFitParams {
            robust: true,
            ..Default::default()
        }),
    )
    .expect("glm_ql_fit failed");

    assert_eq!(fit.df_prior.len(), n_genes, "no outlier was found");
    for (got, column, tol) in [
        (&fit.s2_prior, "s2_prior", TOL_S2),
        (&fit.df_prior, "df_prior", TOL_DF_PRIOR),
        (&fit.s2_post, "s2_post", TOL_S2),
    ] {
        assert_close(got, want.column(column), tol, &format!("outlier/{column}"));
    }

    let input = GlmTestInput {
        counts: &counts,
        n_genes,
        n_samples,
        design: &design,
        n_coef,
        dispersion: &fit.dispersion,
        offset: &offset,
        weights: None,
        log_cpm: Some(ave_log_cpm),
    };
    let got = glm_ql_ftest(
        &input,
        &fit.as_glm_fit(),
        &fit.ql_summary(),
        &Tested::Coef(vec![1]),
        false,
        None,
    )
    .expect("glm_ql_ftest failed");
    assert_close(&got.statistic, want.column("F"), TOL_F, "outlier/F");
    assert_close(
        &got.p_value,
        want.column("PValue"),
        TOL_P_VALUE,
        "outlier/PValue",
    );
}

//////////////
// glmTreat //
//////////////

#[test]
fn test_glm_treat_on_a_ql_fit_matches_edger() {
    // The F-test flavour edgeR 5.0 introduced, plus `legacy = TRUE`.
    let l = load(&DATASETS[0]);
    let want = common::table("fac_treat.csv");

    let fit = glm_ql_fit(
        &l.counts,
        l.n_genes,
        l.n_samples,
        &l.design,
        l.n_coef,
        None,
        &l.offset,
        None,
        &l.ave_log_cpm,
        None,
    )
    .expect("glm_ql_fit failed");
    let base = fit.as_glm_fit();
    let ql = fit.ql_summary();
    let input = GlmTestInput {
        counts: &l.counts,
        n_genes: l.n_genes,
        n_samples: l.n_samples,
        design: &l.design,
        n_coef: l.n_coef,
        dispersion: &fit.dispersion,
        offset: &l.offset,
        weights: None,
        log_cpm: Some(&l.ave_log_cpm),
    };

    for (null, legacy, column) in [
        (TreatNull::Interval, false, "ql_interval_PValue"),
        (TreatNull::WorstCase, false, "ql_worstcase_PValue"),
        (TreatNull::Interval, true, "ql_legacy_PValue"),
    ] {
        let got = glm_treat(
            &input,
            &base,
            Some(&ql),
            &Tested::Coef(vec![1]),
            1.0,
            null,
            legacy,
        )
        .expect("glm_treat failed");
        assert_close(
            &got.p_value,
            want.column(column),
            TOL_P_VALUE,
            &format!("fac/treat_{column}"),
        );
    }
}

#[test]
fn test_glm_ql_ftest_threshold_matches_edger() {
    // edgeR 5.0's `glmQLFTest(lfc = )`, by UPSHOT and by TREAT, on one
    // coefficient, two at once and a contrast.
    let l = load(&DATASETS[0]);
    let want = common::table("fac_ql_threshold.csv");
    let (contrasts, _, n_coef) = common::matrix("fac_contrasts.csv");

    let fit = glm_ql_fit(
        &l.counts,
        l.n_genes,
        l.n_samples,
        &l.design,
        l.n_coef,
        None,
        &l.offset,
        None,
        &l.ave_log_cpm,
        None,
    )
    .expect("glm_ql_fit failed");
    let base = fit.as_glm_fit();
    let ql = fit.ql_summary();
    let input = GlmTestInput {
        counts: &l.counts,
        n_genes: l.n_genes,
        n_samples: l.n_samples,
        design: &l.design,
        n_coef: l.n_coef,
        dispersion: &fit.dispersion,
        offset: &l.offset,
        weights: None,
        log_cpm: Some(&l.ave_log_cpm),
    };

    let second = Tested::Contrast {
        values: contrasts[n_coef..2 * n_coef].to_vec(),
        n_contrasts: 1,
    };
    for (tested, lfc, upshot, label) in [
        (Tested::Coef(vec![1]), vec![1.0], true, "upshot"),
        (Tested::Coef(vec![1]), vec![1.0], false, "treat"),
        (Tested::Coef(vec![1, 2]), vec![1.0, 0.5], true, "multi"),
        (second, vec![0.5], true, "con"),
    ] {
        let threshold = FTestThreshold::new(lfc, upshot);
        let got = glm_ql_ftest(&input, &base, &ql, &tested, true, Some(&threshold))
            .expect("glm_ql_ftest failed");
        assert_close(
            &got.statistic,
            want.column(&format!("{label}_F")),
            TOL_REFIT_F,
            &format!("fac/ql_threshold_{label}_F"),
        );
        assert_close(
            &got.p_value,
            want.column(&format!("{label}_PValue")),
            TOL_P_VALUE,
            &format!("fac/ql_threshold_{label}_PValue"),
        );
    }
}

#[test]
fn test_weighted_glm_ql_fit_matches_edger() {
    // Observation weights scale the QL working weight as prior weights from
    // edgeR 5.0, not the dispersion.
    let l = load(&DATASETS[0]);
    let want = common::table("fac_ql_weighted.csv");
    let (w, n_genes, n_samples) = common::matrix("fac_ql_weights.csv");
    let weights = Recycled::full(w, n_genes, n_samples).expect("weights shape");
    let counts = &l.counts[..n_genes * n_samples];
    let dispersion = Recycled::by_gene(l.trended[..n_genes].to_vec());
    let ave_log_cpm = &l.ave_log_cpm[..n_genes];

    let fit = glm_ql_fit(
        counts,
        n_genes,
        n_samples,
        &l.design,
        l.n_coef,
        Some(&dispersion),
        &l.offset,
        Some(&weights),
        ave_log_cpm,
        None,
    )
    .expect("glm_ql_fit failed");
    assert_close(
        &fit.deviance,
        want.column("deviance"),
        TOL_WEIGHTED,
        "fac/wql_deviance",
    );
    assert_close(
        fit.df_residual_adj.as_deref().expect("current pipeline"),
        want.column("df_residual_adj"),
        TOL_WEIGHTED,
        "fac/wql_df_residual_adj",
    );
    assert_close(
        fit.deviance_adj.as_deref().expect("current pipeline"),
        want.column("deviance_adj"),
        TOL_WEIGHTED,
        "fac/wql_deviance_adj",
    );
    assert_close(
        &fit.s2_post,
        want.column("s2_post"),
        TOL_WEIGHTED,
        "fac/wql_s2_post",
    );

    let input = GlmTestInput {
        counts,
        n_genes,
        n_samples,
        design: &l.design,
        n_coef: l.n_coef,
        dispersion: &fit.dispersion,
        offset: &l.offset,
        weights: Some(&weights),
        log_cpm: Some(ave_log_cpm),
    };
    let got = glm_ql_ftest(
        &input,
        &fit.as_glm_fit(),
        &fit.ql_summary(),
        &Tested::Coef(vec![1]),
        true,
        None,
    )
    .expect("glm_ql_ftest failed");
    assert_close(&got.statistic, want.column("F"), TOL_REFIT_F, "fac/wql_F");
    assert_close(
        &got.p_value,
        want.column("PValue"),
        TOL_WEIGHTED_P_VALUE,
        "fac/wql_PValue",
    );
}

/////////////////////////
// The legacy pipeline //
/////////////////////////

#[test]
fn test_glm_ql_fit_legacy_matches_edger() {
    // Legacy is the only pipeline reporting `df.residual.zeros`. R errors without
    // a supplied dispersion, so the trended one is passed.
    let l = load(&DATASETS[2]);
    let want = common::table("pois_ql_legacy.csv");
    let s = common::scalars();

    let dispersion = Recycled::by_gene(l.trended.clone());
    let params = QlFitParams {
        legacy: true,
        ..Default::default()
    };
    let fit = glm_ql_fit(
        &l.counts,
        l.n_genes,
        l.n_samples,
        &l.design,
        l.n_coef,
        Some(&dispersion),
        &l.offset,
        None,
        &l.ave_log_cpm,
        Some(params),
    )
    .expect("glm_ql_fit failed");

    assert!(
        fit.average_ql_dispersion.is_none(),
        "the legacy pipeline has no average quasi-dispersion"
    );
    assert!(
        fit.df_residual_adj.is_none(),
        "the legacy pipeline has no adjusted df"
    );

    let zeros = fit
        .df_residual_zeros
        .as_ref()
        .expect("the legacy pipeline reports residual df after dropping structural zeros");
    assert_close(
        zeros,
        want.column("df_residual_zeros"),
        TOL_S2,
        "pois/legacy_df_residual_zeros",
    );
    assert_close(
        &fit.s2_post,
        want.column("s2_post"),
        TOL_S2,
        "pois/legacy_s2_post",
    );
    assert_close(
        &fit.deviance,
        want.column("deviance"),
        TOL_DEVIANCE,
        "pois/legacy_deviance",
    );

    let n = l.n_genes;
    let df_prior: Vec<f64> = (0..n)
        .map(|g| fit.df_prior[g % fit.df_prior.len()])
        .collect();
    assert_close(
        &df_prior,
        want.column("df_prior"),
        TOL_DF_PRIOR,
        "pois/legacy_df_prior",
    );
    assert_eq!(
        fit.df_prior.len(),
        s.get_usize("pois_legacy", "df_prior_len"),
        "legacy df_prior length"
    );
}

#[test]
fn test_poisson_bound_moves_p_values_only_on_the_legacy_pipeline() {
    // edgeR forces `poisson.bound` off when `df.residual.zeros` is absent: live on
    // the legacy fit, dead on the current one. On the near-Poisson dataset it
    // moves 83 of 226 p-values.
    let l = load(&DATASETS[2]);
    let want = common::table("pois_ql_legacy.csv");
    let s = common::scalars();

    let dispersion = Recycled::by_gene(l.trended.clone());
    let params = QlFitParams {
        legacy: true,
        ..Default::default()
    };
    let fit = glm_ql_fit(
        &l.counts,
        l.n_genes,
        l.n_samples,
        &l.design,
        l.n_coef,
        Some(&dispersion),
        &l.offset,
        None,
        &l.ave_log_cpm,
        Some(params),
    )
    .expect("glm_ql_fit failed");

    let base = fit.as_glm_fit();
    let ql = fit.ql_summary();
    assert!(
        ql.df_residual_zeros.is_some(),
        "the legacy pipeline carries df.residual.zeros"
    );
    let input = GlmTestInput {
        counts: &l.counts,
        n_genes: l.n_genes,
        n_samples: l.n_samples,
        design: &l.design,
        n_coef: l.n_coef,
        dispersion: &fit.dispersion,
        offset: &l.offset,
        weights: None,
        log_cpm: Some(&l.ave_log_cpm),
    };

    let bounded = glm_ql_ftest(&input, &base, &ql, &Tested::Coef(vec![1]), true, None)
        .expect("glm_ql_ftest failed");
    let unbounded = glm_ql_ftest(&input, &base, &ql, &Tested::Coef(vec![1]), false, None)
        .expect("glm_ql_ftest failed");

    assert_close(
        &bounded.p_value,
        want.column("PValue_bound"),
        TOL_P_VALUE,
        "pois/legacy_PValue_bound",
    );
    assert_close(
        &unbounded.p_value,
        want.column("PValue_nobound"),
        TOL_P_VALUE,
        "pois/legacy_PValue_nobound",
    );
    assert_close(
        &bounded.statistic,
        want.column("F_bound"),
        TOL_F,
        "pois/legacy_F_bound",
    );

    // Guard against a vacuous test.
    let moved = (0..l.n_genes)
        .filter(|&g| bounded.p_value[g] != unbounded.p_value[g])
        .count();
    let expected = s.get_usize("pois_legacy", "n_bound_differs");
    assert!(
        moved > 0,
        "the Poisson bound changed nothing, so this fixture no longer tests it"
    );
    assert_eq!(
        moved, expected,
        "the bound moved {moved} p-values where edgeR moved {expected}"
    );

    let current = glm_ql_fit(
        &l.counts,
        l.n_genes,
        l.n_samples,
        &l.design,
        l.n_coef,
        None,
        &l.offset,
        None,
        &l.ave_log_cpm,
        None,
    )
    .expect("glm_ql_fit failed");
    let base_current = current.as_glm_fit();
    let ql_current = current.ql_summary();
    let input_current = GlmTestInput {
        counts: &l.counts,
        n_genes: l.n_genes,
        n_samples: l.n_samples,
        design: &l.design,
        n_coef: l.n_coef,
        dispersion: &current.dispersion,
        offset: &l.offset,
        weights: None,
        log_cpm: Some(&l.ave_log_cpm),
    };
    let on = glm_ql_ftest(
        &input_current,
        &base_current,
        &ql_current,
        &Tested::Coef(vec![1]),
        true,
        None,
    )
    .expect("glm_ql_ftest failed");
    let off = glm_ql_ftest(
        &input_current,
        &base_current,
        &ql_current,
        &Tested::Coef(vec![1]),
        false,
        None,
    )
    .expect("glm_ql_ftest failed");
    let moved_current = (0..l.n_genes)
        .filter(|&g| on.p_value[g] != off.p_value[g])
        .count();
    assert_eq!(
        moved_current, 0,
        "the Poisson bound is dead without df_residual_zeros, but it moved \
         {moved_current} p-values on the current pipeline"
    );
}

//////////////
// LRT seam //
//////////////

#[test]
fn test_lrt_and_ftest_disagree_as_they_should() {
    // A QL fit stores the undivided dispersion but fits with
    // `dispersion / average.ql.dispersion`, so an LRT on it must divide again
    // before refitting the null. Getting that wrong is silent (plausible
    // p-values on the wrong scale); passing the summary matches edgeR.
    let l = load(&DATASETS[0]);

    let fit = glm_ql_fit(
        &l.counts,
        l.n_genes,
        l.n_samples,
        &l.design,
        l.n_coef,
        None,
        &l.offset,
        None,
        &l.ave_log_cpm,
        None,
    )
    .expect("glm_ql_fit failed");

    let base = fit.as_glm_fit();

    let input = GlmTestInput {
        counts: &l.counts,
        n_genes: l.n_genes,
        n_samples: l.n_samples,
        design: &l.design,
        n_coef: l.n_coef,
        dispersion: &fit.dispersion,
        offset: &l.offset,
        weights: None,
        log_cpm: Some(&l.ave_log_cpm),
    };
    let ql = fit.ql_summary();

    let with = glm_lrt(&input, &base, &Tested::Coef(vec![1]), Some(&ql)).expect("glm_lrt failed");
    let without = glm_lrt(&input, &base, &Tested::Coef(vec![1]), None).expect("glm_lrt failed");

    let differing = (0..l.n_genes)
        .filter(|&g| with.statistic[g] != without.statistic[g])
        .count();
    assert!(
        differing > l.n_genes / 2,
        "passing the quasi-likelihood summary should rescale the null refit, but only \
         {differing} of {} genes moved",
        l.n_genes
    );
}
