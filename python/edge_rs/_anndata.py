"""NEBULA on `AnnData`, returning a pandas frame.

The counts are read straight out of the layer's CSR buffers: the Rust side
transposes them one gene block at a time, so peak memory is the matrix plus
one block. Scanpy itself is never imported.

Imported on first access of ``edge_rs.nebula``, so `anndata` stays an optional
dependency.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from beartype import beartype
from formulaic import Formula, model_matrix
from formulaic.formula import SimpleFormula
from scipy import sparse

from edge_rs import _edge_rs
from edge_rs._binomial import bin_ql_fit, bin_ql_ftest
from edge_rs._edger import top_tags
from edge_rs._limma import make_contrasts
from edge_rs._pipelines import run_edger_ql
from edge_rs._validate import CONF, Coef, Contrast, tested

###########
# Globals #
###########

# Per-gene fit diagnostics, contrast independent, in output order.
GENE_COLUMNS: tuple[str, ...] = (
    "subject_overdispersion",
    "cell_overdispersion",
    "cell_overdispersion_shrunk",
    "convergence",
    "sigma_at_bound",
)


#########
# Types #
#########


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class NebulaFit:
    """A NEBULA fit for every gene that passed the expression filter.

    The fit does not depend on what is tested, so `test` takes any number of
    coefficients or contrasts without refitting.

    Attributes:
        coef_names: Design column names, empty for a NumPy design.
        coefficients: `(n_genes, n_coef)` fixed effects, natural log scale,
            indexed by gene name.
        covariance: `(n_genes, n_coef (n_coef + 1) / 2)` covariance of the
            fixed effects per gene, packed upper triangular and column-major:
            `(i, j)` with `i <= j` at `j (j + 1) / 2 + i`.
        genes: Per-gene diagnostics indexed by gene name:
            ``subject_overdispersion`` (sigma^2), ``cell_overdispersion``
            (phi^-1), ``cell_overdispersion_shrunk`` when shrinking,
            ``convergence`` (at or below -20 is a likely failure) and
            ``sigma_at_bound``.
    """

    coef_names: list[str]
    coefficients: pd.DataFrame
    covariance: np.ndarray
    genes: pd.DataFrame

    def test(
        self,
        *,
        coef: int | str | None = None,
        contrast: str | np.ndarray | Sequence[float] | pl.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Wald test of one coefficient or contrast per gene.

        The test is asymptotic in the number of subjects. With fewer than about
        20, p-values for differences between subjects come out too small; prefer
        `edger` on the pseudobulk there.

        Args:
            coef: A 0-based design column or its name, e.g.
                ``"condition[T.treated]"``. `None` with no `contrast` takes the
                last column.
            contrast: One weight per design column, a one-column frame from
                `make_contrasts`, or an expression over `coef_names` such as
                ``"cell[T.b] - cell[T.c]"``. Exclusive with `coef`.

        Returns:
            One row per gene: ``log_fc`` (natural log), ``se``, ``z``,
            ``p_value``, ``fdr``, then the columns of `genes`.

        Raises:
            ValueError: On both `coef` and `contrast`, an unknown name, or a
                contrast that is not a single column of one weight per
                coefficient.
        """
        n_coef = self.coefficients.shape[1]
        if isinstance(contrast, str):
            contrast = make_contrasts([contrast], self.coef_names)
        pos, weights = tested(self.coef_names, n_coef, coef, contrast)
        if weights is None:
            assert pos is not None
            weights = np.zeros((n_coef, 1))
            weights[pos[0], 0] = 1.0
        if weights.shape[1] != 1 or not np.isfinite(weights).all():
            raise ValueError(
                "Test one finite contrast at a time; call `test` once per contrast."
            )
        res = _edge_rs.nebula_wald(
            np.ascontiguousarray(self.coefficients.to_numpy()),
            self.covariance,
            weights[:, 0].tolist(),
        )
        out = pd.DataFrame(res, index=self.coefficients.index)
        return pd.concat([out, self.genes], axis=1)


###########
# Helpers #
###########


@beartype(conf=CONF)
def _counts(adata: AnnData, layer: str | None) -> tuple[sparse.csr_matrix, pd.Index]:
    """The count matrix as a canonical CSR, and its gene names.

    A layer of that name wins over ``"raw"``, which otherwise means
    ``adata.raw.X``. CSR with `float32` or `float64` data passes through
    uncopied; anything else costs one conversion.

    Raises:
        ValueError: If the layer does not exist.
        TypeError: If the matrix is neither sparse nor a NumPy array.
    """
    match layer:
        case None:
            x, var_names = adata.X, adata.var_names
        case str() if layer in adata.layers:
            x, var_names = adata.layers[layer], adata.var_names
        case "raw" if adata.raw is not None:
            x, var_names = adata.raw.X, adata.raw.var_names
        case _:
            raise ValueError(
                f"No layers[{layer!r}]. Layers are {list(adata.layers)}; "
                "`layer=None` reads X, `layer='raw'` reads adata.raw.X."
            )
    if not isinstance(x, np.ndarray | sparse.spmatrix | sparse.sparray):
        raise TypeError(
            f"The counts are a {type(x).__name__}; load them into memory as a "
            "scipy sparse matrix or a NumPy array."
        )
    # Shares the buffers of a CSR matrix or array; converts anything else.
    csr = sparse.csr_matrix(x)
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    if csr.dtype not in (np.float32, np.float64):
        csr = sparse.csr_matrix(
            (csr.data.astype(np.float32), csr.indices, csr.indptr), shape=csr.shape
        )
    return csr, var_names


@beartype(conf=CONF)
def _formula(design: str) -> SimpleFormula:
    """A one-sided Formulaic formula.

    Raises:
        ValueError: On a formula with a left-hand side or several parts.
    """
    # FormulaMeta dispatches to a concrete subclass; ty only sees the ABC.
    formula = Formula(design)  # ty: ignore[abstract-class-instantiation]
    if not isinstance(formula, SimpleFormula):
        raise ValueError(f"The design must be a one-sided formula, got {design!r}.")
    return formula


@beartype(conf=CONF)
def _model_matrix(
    obs: pd.DataFrame, formula: SimpleFormula
) -> tuple[np.ndarray, list[str]]:
    """The Formulaic design over complete cells, and its column names.

    Unused categories are dropped first, so a level that lost all its cells to
    the missing-value filter does not leave an all-zero column.

    Raises:
        ValueError: If a transform yields a non-finite value.
    """
    obs = obs.apply(
        lambda s: (
            s.cat.remove_unused_categories()
            if isinstance(s.dtype, pd.CategoricalDtype)
            else s
        )
    )
    mm = model_matrix(formula, obs, na_action="raise")
    names = [str(c) for c in mm.columns]
    mm = np.ascontiguousarray(mm.to_numpy(dtype=np.float64))
    if not np.isfinite(mm).all():
        bad = [
            n
            for n, ok in zip(names, np.isfinite(mm).all(axis=0), strict=True)
            if not ok
        ]
        raise ValueError(f"The design columns {bad} hold non-finite values.")
    return mm, names


@beartype(conf=CONF)
def _check_rank(mm: np.ndarray, names: list[str]) -> None:
    """Rejects a design that is not of full column rank.

    Raises:
        ValueError: If the columns are linearly dependent. nebula only warns
            and the fit then reports zero standard errors.
    """
    if np.linalg.matrix_rank(mm) < mm.shape[1]:
        names = names or [str(j) for j in range(mm.shape[1])]
        # Name each column that adds nothing to the ones before it.
        dependent = [
            names[j]
            for j in range(1, mm.shape[1])
            if np.linalg.matrix_rank(mm[:, : j + 1]) == np.linalg.matrix_rank(mm[:, :j])
        ]
        raise ValueError(
            f"The design is not of full rank: {dependent} are constant or "
            f"linear combinations of the columns before them in {names}."
        )


@beartype(conf=CONF)
def _obs_mask(
    mask_obs: str | np.ndarray | pd.Series | None, obs: pd.DataFrame
) -> np.ndarray:
    """The cells to fit as a boolean array over obs, all when `None`.

    Raises:
        ValueError: On an unknown column, a non-boolean or incomplete mask, or
            one of the wrong length.
    """
    match mask_obs:
        case None:
            return np.ones(obs.shape[0], dtype=bool)
        case str():
            if mask_obs not in obs.columns:
                raise ValueError(f"obs has no column {mask_obs!r} for `mask_obs`.")
            mask = obs[mask_obs]
        case pd.Series():
            # Aligned by label; an unmatched cell is NaN and rejected below.
            mask = mask_obs.reindex(obs.index)
        case _:
            mask = pd.Series(mask_obs.ravel()) if mask_obs.ndim == 1 else None
    if (
        mask is None
        or len(mask) != obs.shape[0]
        or not pd.api.types.is_bool_dtype(mask)
        or mask.isna().any()
    ):
        raise ValueError(
            f"`mask_obs` needs {obs.shape[0]} booleans, one per obs; a Series is "
            "matched to obs_names by its index."
        )
    return mask.to_numpy(dtype=bool)


@beartype(conf=CONF)
def _gene_indices(
    genes: Sequence[str] | np.ndarray | pd.Index | None, var_names: pd.Index
) -> np.ndarray:
    """0-based `uint32` genes from names or a boolean mask, all when `None`.

    Raises:
        ValueError: On an unknown or repeated name, or a mask of the wrong length.
    """
    if genes is None:
        return np.arange(len(var_names), dtype=np.uint32)
    if isinstance(genes, np.ndarray) and genes.dtype == bool:
        if genes.shape != (len(var_names),):
            raise ValueError(f"The gene mask needs {len(var_names)} entries.")
        return np.flatnonzero(genes).astype(np.uint32)
    idx = var_names.get_indexer(list(genes))
    if (idx < 0).any():
        missing = [g for g, i in zip(genes, idx, strict=True) if i < 0][:5]
        raise ValueError(f"Genes not in var_names, e.g. {missing}.")
    if np.unique(idx).size != idx.size:
        raise ValueError("`genes` lists a gene twice.")
    return idx.astype(np.uint32)


###############
# Entry point #
###############


@beartype(conf=CONF)
def nebula(
    adata: AnnData,
    subject_key: str,
    design: str | np.ndarray | pd.DataFrame,
    *,
    layer: str | None = "counts",
    genes: Sequence[str] | np.ndarray | pd.Index | None = None,
    mask_obs: str | np.ndarray | pd.Series | None = None,
    offset: np.ndarray | pd.Series | Sequence[float] | None = None,
    norm: Literal["none", "tmm", "tmmwsp"] = "none",
    method: Literal["ln", "hl"] = "ln",
    cpc: float = 0.005,
    mincp: int = 5,
    min_subjects: int = 0,
    shrink_dispersion: bool = True,
    gene_block_size: int = 1000,
    device: Literal["cpu", "gpu"] = "cpu",
) -> NebulaFit:
    """NEBULA's negative binomial gamma mixed model, per gene.

    The variance splits into a subject-level random effect and a cell-level
    overdispersion, so donors are modelled rather than pseudoreplicated. A fit
    takes milliseconds to seconds per gene, so pass the HVGs or a candidate set
    as `genes` rather than all of them. Cells need not be sorted by subject.

    Args:
        adata: Annotated data matrix with raw counts.
        subject_key: obs column with the subject (donor), the random effect.
        design: A Formulaic formula over obs, e.g.
            ``"~ condition * age"``, or a precomputed design with one row per
            obs. A DataFrame is matched to `obs_names` by its index and its
            columns name the coefficients; an array goes by position and its
            coefficients by number. Formulaic treatment codes against the
            first level (category order, else sorted) and names the columns
            ``condition[T.treated]``.
        layer: Where the counts are. ``None`` reads ``X``, ``"raw"`` reads
            ``adata.raw.X`` unless a layer of that name exists.
        genes: Gene names or a boolean mask over var. `None` fits every gene.
        mask_obs: Fit only these cells, e.g. one cell type, without
            subsetting the AnnData. A boolean array over obs, a boolean Series
            matched to `obs_names` by its index, or the name of a boolean obs
            column. `None` fits every cell. The default offset is still each
            cell's library size over every gene, and `norm` factors come from
            the fitted cells only.
        offset: Strictly positive scaling per cell, one per obs. A Series is
            matched to `obs_names` by its index, anything else by position.
            `None` uses the library size over every gene of the layer, times
            the subject's `norm` factor.
        norm: Corrects composition bias between subjects in the default offset.
            ``"tmm"`` or ``"tmmwsp"`` computes `calc_norm_factors` on the
            pseudobulk (counts summed per subject over the fitted cells and
            every gene of the layer) and multiplies each cell's library size by
            its subject's factor. Excludes `offset`. One factor per subject
            cannot correct a contrast within a subject, such as control and
            stimulated cells of each donor. For that, make each donor and
            condition pair a subject and put the donor in the design, as in
            the last example.
        method: ``"ln"`` for NEBULA-LN, ``"hl"`` for NEBULA-HL. LN falls back
            to HL below 30 cells per subject, as in R.
        cpc: Drop a gene whose mean count per cell is at most this.
        mincp: Drop a gene expressed in fewer cells than this.
        min_subjects: Drop a gene fewer subjects than this express. ``0`` is off.
        shrink_dispersion: Also shrink the cell-level overdispersions towards
            an empirical Bayes prior. Does not change the test.
        gene_block_size: Genes transposed and fitted at a time. Bounds the
            memory on top of the counts.
        device: ``"gpu"`` runs the penalised fits on the wgpu device (Metal,
            Vulkan or DX12) in `float32`, so results land close to the CPU
            path but not on it. A design of categoricals only runs the CPU
            path anyway, which is faster there. Check
            `edge_rs.gpu_available()` first.

    Returns:
        The `NebulaFit` over the genes that passed the expression filter, in
        input order. Its `test` runs the Wald test.

    Raises:
        ValueError: On a missing layer or column, non-integral counts, a
            two-sided formula, a design of the wrong shape or not of full
            rank, a bad offset, `offset` together with `norm`, or no gene
            passing the filter.
        RuntimeError: With ``device="gpu"`` and no usable GPU.

    References:
        He et al., Communications Biology 4, 629, 2021; Robinson and Oshlack,
        Genome Biology, 2010 (TMM).

    Examples:
        >>> fit = edge_rs.nebula(adata, "donor", "~ condition + age", genes=hvgs)
        >>> fit.test(coef="condition[T.treated]").sort_values("p_value").head()
        >>> fit.test(coef="age")
        >>> fit = edge_rs.nebula(
        ...     adata, "donor_condition", "~ donor + condition", norm="tmm"
        ... )
    """
    if device == "gpu" and not _edge_rs.gpu_available():
        raise RuntimeError(
            "No usable GPU: this build lacks the GPU path or wgpu finds no "
            "adapter (Metal, Vulkan or DX12). Use device='cpu'."
        )
    if offset is not None and norm != "none":
        raise ValueError(
            f"`norm={norm!r}` scales the default offset; drop `offset` or `norm`."
        )
    x, var_names = _counts(adata, layer)
    formula, full, names, terms = None, None, [], []
    match design:
        case str():
            formula = _formula(design)
            terms = sorted(formula.required_variables)
        case pd.DataFrame():
            # Aligned by label, as an offset Series is; unmatched cells are NaN.
            names = [str(c) for c in design.columns]
            full = design.reindex(adata.obs_names).to_numpy(dtype=np.float64)
        case _:
            full = np.asarray(design, dtype=np.float64)
    if full is not None and (full.ndim != 2 or full.shape[0] != adata.n_obs):
        raise ValueError(
            f"A design matrix needs one row per obs ({adata.n_obs}), got shape "
            f"{full.shape}."
        )
    needed = list(dict.fromkeys([*terms, subject_key]))
    obs_all = adata.obs
    if not isinstance(obs_all, pd.DataFrame):
        raise TypeError("obs is not a pandas DataFrame; load the AnnData into memory.")
    missing = [c for c in needed if c not in obs_all.columns]
    if missing:
        raise ValueError(f"obs has no column(s) {missing}.")

    keep = _obs_mask(mask_obs, obs_all)
    complete = obs_all[needed].notna().all(axis=1).to_numpy()
    if full is not None:
        # Not `&=`: under copy-on-write, `to_numpy` can hand back a read-only view.
        complete = complete & np.isfinite(full).all(axis=1)
    if not complete[keep].all():
        warnings.warn(
            f"Dropping {int((~complete[keep]).sum())} cell(s) with a missing "
            "design or subject value.",
            stacklevel=2,
        )
    cells = np.flatnonzero(complete & keep)
    if cells.size == 0:
        raise ValueError(
            "No cells left after `mask_obs` and dropping missing design or "
            "subject values."
        )

    subject_codes, subjects = pd.factorize(obs_all[subject_key].iloc[cells])
    if len(subjects) < 2:
        warnings.warn(
            "Only one subject found. The subject-level variance has nothing to "
            "estimate from and NEBULA collapses to a plain negative binomial.",
            stacklevel=2,
        )
    # Cells grouped by subject, the order the Rust side reads the subjects in.
    order = np.argsort(subject_codes, kind="stable")
    cells = cells[order]
    if formula is not None:
        mm, names = _model_matrix(obs_all.iloc[cells][terms], formula)
    else:
        assert full is not None
        mm = np.ascontiguousarray(full[cells])
    _check_rank(mm, names)

    off = None
    if offset is not None:
        if isinstance(offset, pd.Series):
            # Aligned by label, not position; unmatched cells become NaN below.
            offset = offset.reindex(adata.obs_names)
        off = np.asarray(offset, dtype=np.float64).ravel()
        if off.shape != (adata.n_obs,) or not (np.isfinite(off) & (off > 0)).all():
            raise ValueError(
                f"`offset` needs {adata.n_obs} finite, strictly positive values; "
                "a Series is matched to obs_names by its index."
            )
        off = np.ascontiguousarray(off[cells])

    res = _edge_rs.nebula_cell_major(
        x.data,
        x.indices,
        x.indptr.astype(x.indices.dtype, copy=False),
        x.shape[1],
        cells.astype(np.uint32),
        subject_codes[order].astype(np.uint32),
        _gene_indices(genes, var_names),
        mm,
        offset=off,
        norm=norm,
        method=method,
        cpc=cpc,
        mincp=mincp,
        min_subjects=min_subjects,
        shrink_dispersion=shrink_dispersion,
        gene_block_size=gene_block_size,
        device=device,
    )
    index = var_names[res["gene_idx"]]
    return NebulaFit(
        coef_names=names,
        coefficients=pd.DataFrame(
            res["coefficients"], index=index, columns=names or None
        ),
        covariance=res["covariance"],
        genes=pd.DataFrame(
            {c: res[c] for c in GENE_COLUMNS if res[c] is not None}, index=index
        ),
    )


###############
# edgeR QL on pseudobulk AnnData #
###############


@beartype(conf=CONF)
def _counts_pseudobulk(
    adata: AnnData, layer: str | None
) -> tuple[np.ndarray, pd.Index]:
    """The count matrix as dense (n_genes, n_samples), and gene names.

    Pseudobulk AnnData is (n_samples, n_genes) in the layer.
    We transpose to (n_genes, n_samples) for edge-rs.
    """
    match layer:
        case None:
            x, var_names = adata.X, adata.var_names
        case str() if layer in adata.layers:
            x, var_names = adata.layers[layer], adata.var_names
        case "raw" if adata.raw is not None:
            x, var_names = adata.raw.X, adata.raw.var_names
        case _:
            raise ValueError(
                f"No layers[{layer!r}]. Layers are {list(adata.layers)}; "
                "`layer=None` reads X, `layer='raw'` reads adata.raw.X."
            )
    if not isinstance(x, np.ndarray | sparse.spmatrix | sparse.sparray):
        raise TypeError(
            f"The counts are a {type(x).__name__}; load them into memory as a "
            "scipy sparse matrix or a NumPy array."
        )
    # Convert to dense; pseudobulk is small enough
    mat = sparse.csr_matrix(x).toarray()
    if mat.ndim != 2:
        raise ValueError("Counts must be 2-D")
    # Transpose: pseudobulk is (samples, genes) -> edge-rs wants (genes, samples)
    return mat.T, var_names


@beartype(conf=CONF)
def _design_frame(
    design: str | np.ndarray | pd.DataFrame, obs: pd.DataFrame
) -> pl.DataFrame:
    """The design as a polars frame, one row per row of `obs`.

    A formula is evaluated over `obs`, a frame is aligned on its index, an
    array is taken as is.

    Raises:
        ValueError: If the design has a different number of rows than `obs`.
    """
    if isinstance(design, str):
        mm, names = _model_matrix(obs, _formula(design))
    elif isinstance(design, pd.DataFrame):
        mm = design.reindex(obs.index).to_numpy(dtype=np.float64)
        names = list(design.columns)
    else:
        mm = np.asarray(design, dtype=np.float64)
        names = [f"coef_{i}" for i in range(mm.shape[1])]
    if mm.shape[0] != len(obs):
        raise ValueError(
            f"The design has {mm.shape[0]} rows but there are {len(obs)} samples. "
            "One row per sample."
        )
    return pl.DataFrame(mm, schema=names, orient="row")


@beartype(conf=CONF)
def edger(
    adata: AnnData,
    design: str | np.ndarray | pd.DataFrame,
    *,
    layer: str | None = "sum",
    coef: Coef | None = None,
    contrast: Contrast | None = None,
    norm_method: Literal["TMM", "TMMwsp", "RLE", "upperquartile", "none"] = "TMM",
    filter: bool = True,
    robust: bool = False,
    legacy: bool = False,
    lfc: float | Sequence[float] = 0.0,
    upshot: bool = True,
) -> pd.DataFrame:
    """edgeR quasi-likelihood DE on pseudobulk AnnData.

    Pseudobulk the cells first, for example with `scanpy.get.aggregate`, so
    that the samples, not the cells, are the replicates.

    Args:
        adata: Pseudobulk AnnData (e.g., from scanpy.get.aggregate).
               Rows = samples, columns = genes. Layer should hold raw counts.
        design: Formulaic formula over adata.obs, or precomputed design matrix.
        layer: Count layer. Default "sum" for pseudobulk.
        coef: Coefficient(s) to test (position, name, or sequence).
        contrast: Contrast weights over design columns. Exclusive with coef.
        norm_method: Normalisation method.
        filter: Run filter_by_expr first (default True).
        robust: Robust empirical Bayes.
        legacy: edgeR pre-4.0 pipeline.
        lfc: Log2 fold-change threshold, one value or one per tested
            coefficient. Zero tests the point null.
        upshot: Under a threshold, UPSHOT (edgeR's default) rather than TREAT.

    Returns:
        pandas DataFrame: feature_id, log_fc (log2), log_cpm, f_stat, p_value, fdr.
        `log_fc` is the unthresholded estimate; the p-value tests `lfc`.
    """
    # Get counts and gene names (transposed to gene-major)
    counts, var_names = _counts_pseudobulk(adata, layer)
    design_matrix = _design_frame(design, pd.DataFrame(adata.obs))

    res = run_edger_ql(
        counts=counts,
        design=design_matrix,
        feature_ids=list(var_names),
        coef=coef,
        contrast=contrast,
        norm_method=norm_method,
        filter=filter,
        robust=robust,
        legacy=legacy,
        lfc=lfc,
        upshot=upshot,
    )
    # Convert polars to pandas without pyarrow
    return pd.DataFrame(res.to_dicts())


##########################################
# edgeR quasi-binomial on AnnData counts #
##########################################


@beartype(conf=CONF)
def _population_counts(
    adata: AnnData, sample_key: str, groupby: str
) -> tuple[np.ndarray, pd.DataFrame, pd.Index]:
    """Cells tallied into a `(n_samples, n_populations)` table.

    Returns the table, `adata.obs` reduced to one row per sample (indexed by
    sample, in sorted order) and the population names.

    Raises:
        ValueError: On a missing key or a missing label.
    """
    obs = pd.DataFrame(adata.obs)
    for key in (sample_key, groupby):
        if key not in obs:
            raise ValueError(f"No obs column {key!r}. Columns are {list(obs)}.")
        if obs[key].isna().any():
            raise ValueError(f"obs[{key!r}] has missing values.")
    # A subset keeps its empty levels; drop them from copies, not from `adata`.
    samples = pd.Categorical(obs[sample_key]).remove_unused_categories()
    pops = pd.Categorical(obs[groupby]).remove_unused_categories()
    table = np.zeros((len(samples.categories), len(pops.categories)))
    np.add.at(table, (samples.codes, pops.codes), 1.0)
    first = np.unique(samples.codes, return_index=True)[1]
    per_sample = obs.iloc[first].set_index(samples.categories[np.unique(samples.codes)])
    return table, per_sample, pd.Index(pops.categories)


@beartype(conf=CONF)
def edger_binomial(
    adata: AnnData,
    design: str | np.ndarray | pd.DataFrame,
    *,
    sample_key: str | None = None,
    groupby: str | None = None,
    layer: str | None = None,
    denominator: str | None = None,
    coef: Coef | None = None,
    contrast: Contrast | None = None,
    lor: float | Sequence[float] = 0.0,
    upshot: bool = True,
    abundance_trend: bool = False,
    robust: bool = True,
    prior_count: float = 1.0,
) -> pd.DataFrame:
    """edgeR's quasi-binomial test (`binQLFit`, `binQLFTest`) on AnnData.

    Differential abundance of populations between samples. Each population is
    tested as successes out of a per-sample denominator, so the samples are the
    replicates and the cells are only counted. Two inputs:

    - Cells: one row per cell, with `sample_key` (the biological replicate) and
      `groupby` (the population) in `obs`. Counts are tabulated per sample.
    - Counts: one row per sample, one variable per population, counts in `X`
      or `layer`. Leave `sample_key` and `groupby` unset.

    The proportions are compositional: when one population grows the others
    shrink, so a significant population is relative to the sample total.

    Args:
        adata: Cells or sample counts, see above.
        design: Formulaic formula over the sample table, a frame indexed by
            sample, or a `(n_samples, n_coef)` array. With cells, the columns
            the formula uses must be constant within a sample. A frame or an
            array follows the sorted sample names, or the category order if
            `sample_key` is categorical.
        sample_key: `obs` column with the sample of each cell.
        groupby: `obs` column with the population of each cell.
        layer: Count layer of the counts input. `None` reads `X`. Not allowed
            with cells.
        denominator: `obs` column with the total per sample, for example every
            cell of the sample including unannotated ones. With cells it must
            be constant within a sample. `None` uses the sum over the
            populations.
        coef: Coefficient(s) to test (position, name or sequence).
        contrast: Contrast weights over the design columns. Exclusive with
            `coef`.
        lor: Log2 odds-ratio threshold, one value or one per tested
            coefficient. Zero tests the point null.
        upshot: Under a threshold, UPSHOT (edgeR's default) rather than TREAT.
        abundance_trend: Trend the prior quasi-dispersion on abundance. Off
            here, against `bin_ql_fit`: with one denominator per sample every
            population has the same coverage, so there is nothing to trend on.
        robust: Robust empirical Bayes.
        prior_count: Shrinks the reported `log_or`; the test is unaffected.

    Returns:
        `feature_id` (the population), `log_or` (log2 odds ratio, unthresholded),
        `prop` (proportion of all denominators), `f_stat`, `p_value` and `fdr`.

    Raises:
        ValueError: If `sample_key` and `groupby` are not given together, on
            covariates that vary within a sample, on non-integer counts or
            counts above their denominator.
    """
    if (sample_key is None) != (groupby is None):
        raise ValueError("`sample_key` and `groupby` go together.")
    if sample_key is not None and groupby is not None:
        if layer is not None:
            raise ValueError("`layer` applies to sample counts, not to cells.")
        table, samples, names = _population_counts(adata, sample_key, groupby)
        used = (
            {str(v) for v in _formula(design).required_variables}
            if isinstance(design, str)
            else set()
        )
        if denominator is not None:
            used.add(denominator)
        per_sample = pd.DataFrame(adata.obs).groupby(sample_key, observed=True)
        varying = [
            c
            for c in sorted(used & set(samples.columns))
            if (per_sample[c].nunique(dropna=False) > 1).any()
        ]
        if varying:
            raise ValueError(
                f"obs{varying} vary within a sample; the design and the "
                "denominator are per sample."
            )
    else:
        counts, names = _counts_pseudobulk(adata, layer)
        table, samples = counts.T.astype(np.float64), pd.DataFrame(adata.obs)
    if not np.array_equal(table, np.round(table)):
        raise ValueError("The counts must be integers.")
    if denominator is None:
        total = table.sum(axis=1)
    elif denominator in samples:
        total = samples[denominator].to_numpy(dtype=np.float64)
    else:
        raise ValueError(
            f"No obs column {denominator!r} for the denominator. "
            f"Columns are {list(samples)}."
        )
    if (total < table.sum(axis=1)).any():
        raise ValueError("The denominator is below the counts of a sample.")

    fit = bin_ql_fit(
        np.ascontiguousarray(table.T),
        np.ascontiguousarray((total[:, None] - table).T),
        _design_frame(design, samples),
        abundance_trend=abundance_trend,
        robust=robust,
        prior_count=prior_count,
    )
    res = bin_ql_ftest(fit, coef=coef, contrast=contrast, lor=lor, upshot=upshot)
    out = pd.DataFrame(
        top_tags(res, feature_ids=list(names), sort_by="none").to_dicts()
    )
    out = out.rename(columns={"log_fc": "log_or"}).drop(columns="log_cpm")
    out.insert(2, "prop", table.sum(axis=0) / total.sum())
    return out
