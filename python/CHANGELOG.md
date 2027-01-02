# Changelog

Versions here track the Python package, not the `edge-rs` crate. Each release
says which crate version it builds against.

## 0.5.0

Builds against the `edge-rs` crate at 0.6.2, which tracks edgeR 5.0.1 and
limma 4.0.1.

**Features**

- `nebula` takes `norm="tmm"` or `norm="tmmwsp"`, which scales each cell's
  library size by its subject's pseudobulk normalisation factor. The default
  `norm="none"` leaves results unchanged.

**Fixes**

- `nebula` no longer slows down on x86-64 after faer's matrix multiply leaves
  the AVX registers dirty. This hit repeated calls in one process and every fit
  with more than 8 design columns. Results are unchanged.
- The edgeR and limma functions clear those registers after their faer calls
  too. Results are unchanged.

## 0.4.1

Builds against the `edge-rs` crate at 0.6.1, which tracks edgeR 5.0.1 and
limma 4.0.1.

**Fixes**

- Robust fits judge outliers against the refitted prior, as limma 4.0.1 does.
  Results differ when outliers are found: `robust=True` in `glm_ql_fit`,
  `ebayes` and the pipelines, and `bin_ql_fit` and `edger_binomial`, which are
  robust by default.
- NEBULA genes with convergence code -10 keep their own shrunk overdispersion
  instead of the median prior. `cell_overdispersion_shrunk` differs; fold
  changes and p-values don't.

## 0.4.0

Builds against the `edge-rs` crate at 0.6.0, which tracks edgeR 5.0.0.

- `edger_binomial`: edgeR's quasi-binomial test (`binQLFit`, `binQLFTest`) on
  AnnData, for differential abundance of populations between samples. Takes
  cells (`sample_key`, `groupby`) or a sample by population count table, and an
  optional `obs` column as the per-sample denominator.
- `edger` and `run_edger_ql` take `lfc` and `upshot`, passed to `glm_ql_ftest`.
  The default `lfc=0.0` leaves results unchanged.

## 0.3.0

Builds against the `edge-rs` crate at 0.6.0, which tracks edgeR 5.0.0.

**Breaking changes**

- `glm_ql_fit`, `glm_ql_ftest` and the pipelines follow edgeR 5.0. Results
  differ.
- `filter_by_expr` caps the sample requirement at `max_n_samples=40`, so
  designs with large groups keep more genes.

**Features**

- `bin_ql_fit`, `bin_ql_ftest` and `BinQLFit`: quasi-binomial differential
  proportions, with a vignette.
- `glm_ql_ftest` gains `lfc` and `upshot` to test against a fold-change
  threshold.
- `filter_by_expr` gains `max_n_samples`, `min_sample_size` and `preset`.

## 0.2.2

Builds against the `edge-rs` crate at 0.5.0.

**Changes**

- `edger(adata, design)` now returns a pandas DataFrame instead of a polars
  DataFrame, consistent with `NebulaFit.test()`. The underlying Polars API
  in `run_edger_ql` is unchanged.

## 0.2.1

Builds against the `edge-rs` crate at 0.5.0.

**Features**

- `edger(adata, design)`: edgeR quasi-likelihood DE on pseudobulk `AnnData`,
  behind the `anndata` extra. Takes a Formulaic formula over `obs` or a design
  matrix. Delegates to `run_edger_ql` (filtering, TMM, QL fitting, F-test,
  Benjamini-Hochberg FDR). Returns a polars frame:
  `feature_id`, `log_fc` (log2), `log_cpm`, `f_stat`, `p_value`, `fdr`.

**Fixes**

- `nebula()` handles count matrices with more than 2^32 stored values instead
  of overflowing the row offsets. No API change; results are identical at the
  same seed.

## 0.2.0

Builds against the `edge-rs` crate at 0.4.0. NEBULA parity is tested against
nebula 1.5.9 on the crate's committed fixtures.

**Features**

- `nebula(adata, subject_key, design)`: NEBULA's negative binomial gamma mixed
  model straight on an `AnnData`, behind the new `anndata` extra. Takes a
  Formulaic formula over `obs` or a design matrix, and `mask_obs` to fit a
  subset of cells.
- `nebula()` returns a `NebulaFit`; `fit.test(coef=..., contrast=...)` runs the
  Wald test, as often as you like off one fit, and returns a pandas frame
  indexed by gene.
- Cells need not be sorted by subject.
- `nebula(..., device="gpu")` runs stage two on the wgpu device in `float32`,
  so results differ slightly from the CPU path. `gpu_available()` reports
  whether this machine can. Wheels now carry the GPU path.

## 0.1.0

Builds against the `edge-rs` crate at 0.4.0. Parity is tested against edgeR
4.8.2 and limma 3.66.0 on the crate's committed fixtures.

**Features**

- First release. The bulk edgeR quasi-likelihood stack (`filter_by_expr`,
  `calc_norm_factors`, `cpm`, `ave_log_cpm`, `glm_ql_fit`, `glm_ql_ftest`,
  `top_tags`) and limma-voom (`voom`, `voom_lm_fit`, `lm_fit`,
  `make_contrasts`, `contrasts_fit`, `ebayes`, `top_table`), plus
  `remove_batch_effect`.
- `run_edger_ql` and `run_limma_voom` chain the steps in one call.
- Optional `make_dgelist`/`DgeList` record: counts, library sizes and
  normalisation factors in one place, keeping the library sizes through a gene
  filter. Every function that takes counts also takes it.
- Counts are genes x samples, designs a NumPy matrix or a polars frame, results
  polars frames. Pseudobulk from bixverse goes in as `pb.counts.T`.
- Docs site with two vignettes: bulk DGE on GSE60450, and pseudobulk DGE on the
  Kang PBMCs with bixverse.
