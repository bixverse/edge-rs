//! End-to-end parity for `diffSplice` on a quasi-likelihood fit, against
//! edgeR 5.0's C solver.
//!
//! The exon dataset holds genes of 1 to 12 exons, so the two-exon shortcut,
//! the leave-one-out refits and the joint-fit approximation above
//! `nexons.approx` are all exercised. Both a coefficient and a contrast are
//! tested.
//!
//! Tolerances come from
//! `EDGE_RS_TOL_REPORT=1 cargo test --release --test e2e_splice_ql -- --nocapture`.

mod common;

use common::{Tol, assert_close, assert_close_scalar, assert_eq_usize};

use edge_rs::glm::ql_fit::{QlFitParams, glm_ql_fit};
use edge_rs::glm::test::{GlmTestInput, Tested};
use edge_rs::prelude::Recycled;
use edge_rs::splicing_ql::diff_splice_ql;

////////////////
// Tolerances //
////////////////

/// Exon coefficients relative to the rest of the gene. Absolute: needs
/// `2.6e-4`, all of it inherited from the fit's shrunk coefficients, which are
/// themselves that far from edgeR's. Given the same fit, edgeR's C solver and
/// this one agree to `4e-8`.
const TOL_COEF: Tol = Tol::new(1e-3, 5e-4);

/// Gene-level quasi-dispersions, df and F statistics, and the fit's
/// `average_ql_dispersion`. Needs `1.5e-5`, carried over from the fit's
/// adjusted deviances.
const TOL_STAT: Tol = Tol::new(5e-5, 1e-9);

/// Signed root of the exon F statistic. Needs `5.9e-5` absolute near zero.
const TOL_T: Tol = Tol::new(1e-4, 1e-4);

/// Exon and gene p-values. Needs `4.7e-5`.
const TOL_P_VALUE: Tol = Tol::new(1e-4, 1e-300);

///////////
// Tests //
///////////

#[test]
fn test_diff_splice_ql_matches_edger() {
    let counts_t = common::table("exon_counts.csv");
    let n_exons = counts_t.n_rows();
    let n_samples = counts_t.n_cols();
    let counts = counts_t.row_major_counts();
    let gene_id = common::table("exon_gene.csv").column_usize("gene");
    let (design, _, n_coef) = common::matrix("exon_design.csv");
    let ave_log_cpm = common::table("exon_avelogcpm.csv")
        .column("ave_log_cpm")
        .to_vec();
    let want = common::table("exon_diffsplice.csv");
    let want_gene = common::table("exon_diffsplice_gene.csv");
    let s = common::scalars();

    let lib: Vec<f64> = (0..n_samples)
        .map(|j| {
            (0..n_exons)
                .map(|i| counts[i * n_samples + j])
                .sum::<f64>()
                .ln()
        })
        .collect();
    let offset = Recycled::by_sample(lib);
    let params = QlFitParams {
        robust: true,
        ..Default::default()
    };
    let fit = glm_ql_fit(
        &counts,
        n_exons,
        n_samples,
        &design,
        n_coef,
        None,
        &offset,
        None,
        &ave_log_cpm,
        Some(params),
    )
    .expect("glm_ql_fit failed");
    assert_close_scalar(
        fit.average_ql_dispersion.expect("current pipeline"),
        s.get("exon", "ql_average_ql_dispersion"),
        TOL_STAT,
        "exon: average_ql_dispersion",
    );

    let input = GlmTestInput {
        counts: &counts,
        n_genes: n_exons,
        n_samples,
        design: &design,
        n_coef,
        dispersion: &fit.dispersion,
        offset: &offset,
        weights: None,
        log_cpm: Some(&ave_log_cpm),
    };
    let got = diff_splice_ql(&input, &fit, &gene_id, &Tested::Coef(vec![2]), None)
        .expect("diff_splice_ql failed");

    let want_rows: Vec<usize> = want
        .column_usize("exon_row")
        .iter()
        .map(|r| r - 1)
        .collect();
    assert_eq_usize(&got.exons, &want_rows, "exon: kept exons");
    assert_eq_usize(
        &got.genes,
        &want_gene.column_usize("gene"),
        "exon: kept genes",
    );
    assert_eq_usize(
        &got.gene_n_exons,
        &want_gene.column_usize("n_exons"),
        "exon: n_exons",
    );

    assert_close(
        &got.exon_log_fc,
        want.column("coef"),
        TOL_COEF,
        "exon: coef",
    );
    assert_close(&got.exon_t, want.column("t"), TOL_T, "exon: t");
    assert_close(
        &got.exon_p_value,
        want.column("p_value"),
        TOL_P_VALUE,
        "exon: p_value",
    );

    let n_genes = got.genes.len();
    let recycle = |v: &[f64]| -> Vec<f64> { (0..n_genes).map(|k| v[k % v.len()]).collect() };
    assert_close(
        &recycle(&got.gene_df_prior),
        want_gene.column("df_prior"),
        TOL_STAT,
        "gene: df_prior",
    );
    assert_close(
        &got.gene_df_residual,
        want_gene.column("df_residual"),
        TOL_STAT,
        "gene: df_residual",
    );
    assert_close(
        &got.gene_df_total,
        want_gene.column("df_total"),
        TOL_STAT,
        "gene: df_total",
    );
    assert_close(&got.gene_s2, want_gene.column("s2"), TOL_STAT, "gene: s2");
    assert_close(
        &recycle(&got.gene_s2_prior),
        want_gene.column("s2_prior"),
        TOL_STAT,
        "gene: s2_prior",
    );
    assert_close(
        &got.gene_s2_post,
        want_gene.column("s2_post"),
        TOL_STAT,
        "gene: s2_post",
    );
    assert_close(&got.gene_f, want_gene.column("F"), TOL_STAT, "gene: F");
    assert_close(
        &got.gene_p_value,
        want_gene.column("p_value"),
        TOL_P_VALUE,
        "gene: p_value",
    );
    assert_close(
        &got.gene_simes_p_value,
        want_gene.column("simes"),
        TOL_P_VALUE,
        "gene: simes",
    );
    assert_close(
        &got.gene_bonferroni_p_value,
        want_gene.column("bonferroni"),
        TOL_P_VALUE,
        "gene: bonferroni",
    );

    let contrast = vec![0.0, -1.0, 1.0];
    let con = diff_splice_ql(
        &input,
        &fit,
        &gene_id,
        &Tested::Contrast {
            values: contrast,
            n_contrasts: 1,
        },
        None,
    )
    .expect("diff_splice_ql contrast failed");
    assert_close(
        &con.exon_log_fc,
        want.column("con_coef"),
        TOL_COEF,
        "contrast: coef",
    );
    assert_close(
        &con.exon_p_value,
        want.column("con_p_value"),
        TOL_P_VALUE,
        "contrast: p_value",
    );
    assert_close(
        &con.gene_p_value,
        want_gene.column("con_p_value"),
        TOL_P_VALUE,
        "contrast: gene p_value",
    );
}
