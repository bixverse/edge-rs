[![CI](https://github.com/bixverse/edge-rs/actions/workflows/test.yml/badge.svg)](https://github.com/bixverse/edge-rs/actions/workflows/test.yml)
[![Crates.io Version](https://img.shields.io/crates/v/edge-rs.svg)](https://crates.io/crates/edge-rs)
[![docs.rs](https://img.shields.io/docsrs/edge-rs)](https://docs.rs/edge-rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# edge-rs

## Description

Differential expression for bulk and single-cell RNA-seq in pure Rust. Three
stacks, each gated against its R original:

- **edgeR 5.0**: TMM and friends, Cox-Reid dispersions, the NB GLM, the
  quasi-likelihood pipeline with fold-change thresholds, the exact test,
  binomial QL for proportions (`binQLFit`, `binQLFTest`) and `diffSplice`.
- **limma 4.0**: `voom`, `lmFit`, `contrasts.fit`, `eBayes`, `topTable`,
  `removeBatchEffect`.
- **NEBULA**: negative binomial gamma mixed models for single cell, with an
  optional GPU path.

No R runtime and no BLAS to hunt down. Python bindings ship on PyPI as
[`edge-rs`](https://pypi.org/project/edge-rs/).

## Install

```sh
cargo add edge-rs
```

SIMD dispatch happens at runtime (NEON, AVX2). The AVX-512 kernels are gated at
compile time and need `RUSTFLAGS="-C target-cpu=x86-64-v4"`; a bare `+avx512f`
is not enough.

## Python

[![PyPI](https://img.shields.io/pypi/v/edge-rs.svg)](https://pypi.org/project/edge-rs/)

Built from `python/` with PyO3, versioned on its own. Bulk and pseudobulk take
NumPy counts and return polars frames; NEBULA runs straight on an `AnnData`.

```sh
uv pip install edge-rs              # bulk
uv pip install 'edge-rs[anndata]'   # plus NEBULA on AnnData
```

```python
import edge_rs

# Bulk: counts are (n_genes, n_samples), as in edgeR
res = edge_rs.run_edger_ql(counts, design, feature_ids=genes, coef="treated")
res = edge_rs.run_limma_voom(counts, design, feature_ids=genes, coef="treated")

# Single cell: donors as the random effect, raw counts from layers["counts"]
res = edge_rs.nebula(adata, "donor", "~ condition", genes=hvgs)
res = edge_rs.nebula(adata, "donor", "~ condition", genes=hvgs, device="gpu")
# TMM between donors, for composition bias
res = edge_rs.nebula(adata, "donor", "~ condition", genes=hvgs, norm="tmm")
```

The step functions are there too (`filter_by_expr`, `glm_ql_fit`,
`glm_ql_ftest`, `bin_ql_fit`, `voom_lm_fit`, `ebayes` and friends). Docs and
vignettes: <https://bixverse.github.io/edge-rs/>.

## Quick start

### The GLM chain

Filter, normalise, estimate dispersions, fit, test, rank.
Counts are dense and gene-major throughout, `n_genes` rows of `n_samples`
values, row-major, so one gene is a contiguous slice.

```rust
use edge_rs::core::dgelist::DgeList;
use edge_rs::core::expression::ave_log_cpm;
use edge_rs::core::filtering::filter_by_expr;
use edge_rs::core::normalisation::{NormMethod, calc_norm_factors};
use edge_rs::dispersion::estimate::estimate_disp;
use edge_rs::glm::fit::glm_fit;
use edge_rs::glm::test::{GlmTestInput, Tested, glm_lrt};
use edge_rs::prelude::*;
use edge_rs::results::{SortBy, top_tags};

let dge = DgeList::new(counts, n_genes, n_samples, Some(group))?;

let keep = filter_by_expr(
    &dge.counts, dge.n_genes, dge.n_samples,
    None, dge.group.as_deref(), None, None,
)?;
let mut dge = dge.subset_genes(&keep)?;

dge.norm_factors = calc_norm_factors(
    &dge.counts, dge.n_genes, dge.n_samples,
    None, NormMethod::Tmm, None, None,
)?;

// Log of lib.size * norm.factors, one value per sample.
let offset = dge.offset()?;
let abundance = ave_log_cpm(
    &dge.counts, dge.n_genes, dge.n_samples,
    None, Some(&offset), 2.0, None,
)?;

let disp = estimate_disp(
    &dge.counts, dge.n_genes, dge.n_samples,
    &design, n_coef, &offset, None, Some(&abundance), None,
)?;
let dispersion = Recycled::by_gene(disp.tagwise.expect("tagwise is on by default"));

let fit = glm_fit(
    &dge.counts, dge.n_genes, dge.n_samples,
    &design, n_coef, &dispersion, &offset, None, 0.125,
)?;

let input = GlmTestInput {
    counts: &dge.counts,
    n_genes: dge.n_genes,
    n_samples: dge.n_samples,
    design: &design,
    n_coef,
    dispersion: &dispersion,
    offset: &offset,
    weights: None,
    log_cpm: Some(&abundance),
};
let lrt = glm_lrt(&input, &fit, &Tested::Coef(vec![n_coef - 1]), None)?;

let top = top_tags(
    &lrt.log_fc,
    lrt.log_cpm.as_deref().unwrap(),
    Some(&lrt.statistic),
    &lrt.p_value,
    10,
    SortBy::PValue,
    1.0,
)?;
```

Swap `glm_fit` for `glm_ql_fit` and `glm_lrt` for `glm_ql_ftest` for the
quasi-likelihood pipeline, and pass an `FTestThreshold` to test against a fold
change. Paired counts such as methylation go to `binomial::bin_ql_fit`, exon
counts to `splicing_ql::diff_splice_ql`, single cell to `nebula_sparse`.

### NEBULA on the GPU

The `gpu` feature adds `nebula_sparse_gpu`, which runs NEBULA's stage two
(every evaluation a penalised fit over every cell) via
[CubeCL](https://github.com/tracel-ai/cubecl) and wgpu. Same inputs, same
`NebulaFit` out as `nebula_sparse`.

```toml
edge-rs = { version = "0.6", features = ["gpu"] }
cubecl = { version = "0.11", features = ["wgpu"] }
cubecl-utils-rs = "0.2"
```

```rust
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use cubecl_utils_rs::prelude::Runtime;
use edge_rs::gpu::stage_two::nebula_sparse_gpu;

let client = <WgpuRuntime>::client(&WgpuDevice::default());
let fit = nebula_sparse_gpu(
    &counts, &subject_id, &design, n_coef, Some(&offset), None, &client,
)?;
```

The device fits in `f32` and the host finishes in `f64`. Designs up to eight
columns; no `reml`. Forced NEBULA-HL on an M1 Max runs 4x to 7.5x faster than
the 10-thread CPU path at 20000 to 100000 cells. Under the default NEBULA-LN
most genes never reach stage two and the GPU buys nothing.

### limma-voom

`MArrayLm` is limma's `MArrayLM`: each stage consumes it and hands it back with
more on it.

```rust
use edge_rs::limma::contrasts::{contrasts_fit, make_contrasts};
use edge_rs::limma::ebayes::{EBayesParams, EBayesTrend, ebayes};
use edge_rs::limma::marray::MArrayLm;
use edge_rs::limma::toptable::{TopTableParams, TopTableSort, top_table};
use edge_rs::limma::voom::voom_lmfit;

// Mean-variance trend, precision weights and the weighted least squares fit,
// in one pass over the counts.
let (voom, lm) = voom_lmfit(
    &counts, n_genes, n_samples, &design, n_coef, None, None, None,
)?;
let fit = MArrayLm::from_lm_fit(lm, &design, n_coef, n_samples, Some(voom.amean))?;

// Rotate onto the comparisons of interest. Names are the design columns.
let (contrasts, n_contrasts) = make_contrasts(
    &["Int", "grpB", "batb2"],
    &["grpB", "grpB - 0.5 * batb2"],
)?;
let fit = contrasts_fit(fit, &contrasts, n_contrasts)?;

// Moderate, trending the prior against average log-expression.
let fit = ebayes(fit, Some(EBayesParams {
    trend: EBayesTrend::Amean,
    ..Default::default()
}))?;

// Rank the first contrast.
let top = top_table(&fit, 0, Some(TopTableParams {
    number: 10,
    sort_by: TopTableSort::PValue,
    ..Default::default()
}))?;
```

For limma-trend, skip `voom_lmfit` and put log-CPM straight into `lm_fit`.
`top_table_f` ranks on the moderated F. `remove_batch_effect` is for plotting
only: for testing, put the batch in the design.

Containers are generic over `EdgeFloat`, so single-cell counts can sit in `f32`.
Likelihoods, determinants, optimisers and p-values always run in `f64`.

## What is not in here

Not a general limma port: no `treat`, `topTreat`, limma's `decideTests`,
`mrlm`, `vooma` or `voomWithQualityWeights`, and `voom_lmfit` takes no `block`.
No prior weights in the binomial fits. No plots, no enrichment. NEBULA is
`NBGMM` only.

## Parity

The end-to-end suites gate against committed CSV fixtures from
`tests/r/generate_fixtures.R`, run under R 4.6.1 with edgeR 5.0.1, limma
4.0.1, statmod 1.5.2 and nebula 1.5.9. CI never runs the R. Every tolerance
records the worst error actually measured:

```sh
EDGE_RS_TOL_REPORT=1 cargo test --release --test 'e2e_*' -- --nocapture
```

## Deviations

The working reference was [edgePython](https://github.com/pachterlab/edgePython),
but edgeR, limma and nebula win wherever it disagrees with them. NEBULA is
ported from the nebula C++. In a handful of places edgeR or limma are
themselves wrong, verified in the installed package, and this crate does not
copy the bug. Each case, with the upstream line and the test that guards it, is
in [docs/UPSTREAM_DEVIATIONS.md](docs/UPSTREAM_DEVIATIONS.md).

## References

Using edge-rs? Cite the methods it implements.

- edgeR: Chen, Chen, Lun, Baldoni and Smyth, *Nucleic Acids Research* 53,
  gkaf018, 2025
- NB dispersion and exact test: Robinson and Smyth, *Biostatistics* 9(2), 2008
- TMM: Robinson and Oshlack, *Genome Biology*, 2010
- NB GLM and Cox-Reid: McCarthy, Chen and Smyth, *Nucleic Acids Research*
  40(10), 2012
- QL F-test: Lund, Nettleton, McCarthy and Smyth, *SAGMB* 11(5), 2012
- QL pipeline and `diffSplice`: Chen, Lun and Smyth, *F1000Research* 5:1438, 2016
- TREAT: McCarthy and Smyth, *Bioinformatics* 25(6), 2009
- limma: Ritchie et al., *Nucleic Acids Research* 43(7), e47, 2015
- Empirical Bayes: Smyth, *SAGMB* 3(1), 2004; robust: Phipson et al., *Annals
  of Applied Statistics*, 2016
- voom: Law et al., *Genome Biology*, 2014
- NEBULA: He et al., *Communications Biology* 4, 629, 2021

## Licence

MIT License

Copyright (c) 2026 Gregor Lueg

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

<p align="center">
  <a href="https://github.com/bixverse">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-dark.png">
      <img alt="Part of bixverse" src="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-light.png" width="240">
    </picture>
  </a>
</p>
