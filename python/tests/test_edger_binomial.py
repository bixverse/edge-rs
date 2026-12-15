"""edge_rs.edger_binomial and the `lfc`/`upshot` of edge_rs.edger.

The numerics are gated against edgeR in test_parity.py (`bin_ql_*`,
`glm_ql_ftest` thresholds). These tests check the AnnData glue against the
public functions it calls: cell aggregation, the design read from `obs`, the
denominators and the threshold pass-through.
"""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from conftest import DATA
from scipy import sparse

anndata = pytest.importorskip("anndata")

import edge_rs  # noqa: E402

N_SAMPLES, N_POP = 12, 6
POPS = [f"pop{i}" for i in range(N_POP)]
SAMPLES = [f"s{i:02d}" for i in range(N_SAMPLES)]


@pytest.fixture(scope="module")
def table() -> tuple[np.ndarray, pd.DataFrame]:
    """Sample x population counts and a 2-group, 2-batch sample table."""
    rng = np.random.default_rng(3)
    counts = rng.multinomial(300, rng.dirichlet(np.full(N_POP, 5.0)), N_SAMPLES)
    obs = pd.DataFrame(
        {
            "grp": np.tile(["a", "b"], N_SAMPLES // 2),
            "batch": np.repeat(["x", "y", "z"], N_SAMPLES // 3),
            "total": counts.sum(axis=1) + rng.integers(20, 80, N_SAMPLES),
        },
        index=SAMPLES,
    )
    return counts, obs


@pytest.fixture(scope="module")
def pre(table) -> "anndata.AnnData":
    counts, obs = table
    return anndata.AnnData(
        X=sparse.csr_matrix(counts.astype(np.float32)),
        obs=obs,
        var=pd.DataFrame(index=POPS),
    )


def _direct(counts, obs, total=None, **kw):
    """The public edge-rs chain the AnnData function must reproduce."""
    total = counts.sum(axis=1) if total is None else total
    design = pd.get_dummies(obs[["grp", "batch"]], drop_first=True, dtype=float)
    design.insert(0, "Intercept", 1.0)
    lor, upshot = kw.pop("lor", 0.0), kw.pop("upshot", True)
    fit = edge_rs.bin_ql_fit(
        counts.T.astype(float),
        (total[None, :] - counts.T).astype(float),
        design.to_numpy(),
        **kw,
    )
    return edge_rs.bin_ql_ftest(fit, coef=1, lor=lor, upshot=upshot)


def _same(res: pd.DataFrame, want) -> None:
    np.testing.assert_array_equal(res["log_or"], want.log_fc)
    np.testing.assert_array_equal(res["f_stat"], want.f_stat)
    np.testing.assert_array_equal(res["p_value"], want.p_value)


def test_columns_and_prop(pre, table):
    counts, obs = table
    res = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1)
    assert list(res.columns) == [
        "feature_id",
        "log_or",
        "prop",
        "f_stat",
        "p_value",
        "fdr",
    ]
    assert list(res["feature_id"]) == POPS
    np.testing.assert_allclose(res["prop"], counts.sum(0) / counts.sum())
    want = edge_rs.top_tags(_direct(counts, obs, abundance_trend=False), sort_by="none")
    np.testing.assert_array_equal(res["fdr"], want["fdr"])


def test_preaggregated_matches_bin_ql(pre, table):
    counts, obs = table
    res = edge_rs.edger_binomial(pre, "~ grp + batch", coef="grp[T.b]")
    _same(res, _direct(counts, obs, abundance_trend=False))


def test_abundance_trend_and_robust_are_forwarded(pre, table):
    counts, obs = table
    res = edge_rs.edger_binomial(
        pre, "~ grp + batch", coef=1, abundance_trend=True, robust=False
    )
    _same(res, _direct(counts, obs, abundance_trend=True, robust=False))


def test_denominator_column(pre, table):
    counts, obs = table
    res = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1, denominator="total")
    _same(res, _direct(counts, obs, total=obs["total"].to_numpy()))
    default = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1)
    assert not np.allclose(res["p_value"], default["p_value"])


@pytest.mark.parametrize("upshot", [True, False])
def test_lor_threshold(pre, table, upshot):
    counts, obs = table
    res = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1, lor=0.5, upshot=upshot)
    want = _direct(counts, obs, lor=0.5, upshot=upshot, abundance_trend=False)
    _same(res, want)
    point = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1)
    np.testing.assert_array_equal(res["log_or"], point["log_or"])


def test_layer_and_contrast(pre, table):
    counts, obs = table
    adata = pre.copy()
    adata.layers["n"] = counts.astype(np.int64)  # dense, integer
    adata.X = np.zeros_like(counts, dtype=np.float32)
    res = edge_rs.edger_binomial(
        adata, "~ grp + batch", layer="n", contrast=[0, 1, 0, 0]
    )
    _same(res, _direct(counts, obs, abundance_trend=False))


def _cells(counts, obs, rng) -> "anndata.AnnData":
    """One row per cell, shuffled, carrying its sample's covariates."""
    sample = np.repeat(np.arange(N_SAMPLES), counts.sum(axis=1))
    pop = np.concatenate(
        [np.repeat(np.arange(N_POP), counts[i]) for i in range(N_SAMPLES)]
    )
    perm = rng.permutation(sample.size)
    cell_obs = obs.iloc[sample[perm]].reset_index(names="sample")
    cell_obs["type"] = pd.Categorical([POPS[p] for p in pop[perm]], categories=POPS)
    cell_obs.index = cell_obs.index.astype(str)
    cell_obs["noise"] = np.arange(sample.size)  # varies within sample, unused
    return anndata.AnnData(
        X=sparse.csr_matrix((sample.size, 3), dtype=np.float32), obs=cell_obs
    )


@pytest.mark.parametrize("denominator", [None, "total"])
def test_cell_level_matches_preaggregated(pre, table, denominator):
    counts, obs = table
    cells = _cells(counts, obs, np.random.default_rng(0))
    got = edge_rs.edger_binomial(
        cells,
        "~ grp + batch",
        sample_key="sample",
        groupby="type",
        coef=1,
        denominator=denominator,
    )
    want = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1, denominator=denominator)
    assert list(got["feature_id"]) == list(want["feature_id"])
    for col in ("log_or", "prop", "f_stat", "p_value", "fdr"):
        np.testing.assert_allclose(got[col], want[col], rtol=1e-12)


def test_unused_sample_level_is_dropped(pre, table):
    counts, obs = table
    cells = _cells(counts, obs, np.random.default_rng(0))
    cells.obs["sample"] = pd.Categorical(
        cells.obs["sample"], categories=[*SAMPLES, "ghost"]
    )
    want = edge_rs.edger_binomial(pre, "~ grp + batch", coef=1)
    got = edge_rs.edger_binomial(
        cells, "~ grp + batch", sample_key="sample", groupby="type", coef=1
    )
    np.testing.assert_allclose(got["p_value"], want["p_value"], rtol=1e-12)
    assert "ghost" in cells.obs["sample"].cat.categories  # input left untouched


def test_unused_population_level_is_dropped(pre, table):
    counts, obs = table
    cells = _cells(counts, obs, np.random.default_rng(0))
    cells.obs["type"] = cells.obs["type"].cat.add_categories("ghost")
    got = edge_rs.edger_binomial(
        cells, "~ grp + batch", sample_key="sample", groupby="type", coef=1
    )
    assert list(got["feature_id"]) == POPS
    assert "ghost" in cells.obs["type"].cat.categories  # input left untouched


def test_design_frame_is_aligned_on_sample_names(pre, table):
    counts, obs = table
    design = pd.get_dummies(obs[["grp", "batch"]], drop_first=True, dtype=float)
    design.insert(0, "Intercept", 1.0)
    res = edge_rs.edger_binomial(pre, design.iloc[::-1], coef="grp_b")
    _same(res, _direct(counts, obs, abundance_trend=False))


def test_input_errors(pre, table):
    counts, obs = table
    cells = _cells(counts, obs, np.random.default_rng(0))
    with pytest.raises(ValueError, match="together"):
        edge_rs.edger_binomial(pre, "~ grp", sample_key="sample")
    with pytest.raises(ValueError, match="together"):
        edge_rs.edger_binomial(cells, "~ grp", groupby="type")
    with pytest.raises(ValueError, match="layer"):
        edge_rs.edger_binomial(
            cells, "~ grp", sample_key="sample", groupby="type", layer="x"
        )
    with pytest.raises(ValueError, match="noise"):  # varies within a sample
        edge_rs.edger_binomial(
            cells, "~ noise", sample_key="sample", groupby="type", coef=1
        )
    with pytest.raises(ValueError, match="denominator"):  # below the counts
        small = pre.copy()
        small.obs["total"] = 1
        edge_rs.edger_binomial(small, "~ grp", denominator="total")
    with pytest.raises(ValueError, match="integer"):
        frac = pre.copy()
        frac.X = frac.X.toarray() + 0.5
        edge_rs.edger_binomial(frac, "~ grp")
    with pytest.raises(ValueError, match="No obs column"):
        edge_rs.edger_binomial(pre, "~ grp", denominator="nope")


# edger: `lfc` and `upshot` -------------------------------------------------


@pytest.fixture(scope="module")
def pb(fac) -> "anndata.AnnData":
    counts = fac["counts"].T
    obs = pd.read_csv(DATA / "fac_design.csv")[["grpB", "batb2"]]
    obs.index = [str(i) for i in range(counts.shape[0])]
    var = pd.DataFrame(index=[f"g{i + 1}" for i in range(counts.shape[1])])
    x = sparse.csr_matrix(counts.astype(np.float32))
    return anndata.AnnData(X=x, obs=obs, var=var, layers={"sum": x.copy()})


def test_edger_lfc_zero_is_the_default(pb):
    default = edge_rs.edger(pb, "~ grpB + batb2", coef="grpB")
    zero = edge_rs.edger(pb, "~ grpB + batb2", coef="grpB", lfc=0.0)
    pd.testing.assert_frame_equal(default, zero)


@pytest.mark.parametrize("upshot", [True, False])
def test_edger_threshold_matches_glm_ql_ftest(pb, upshot):
    got = edge_rs.edger(pb, "~ grpB + batb2", coef="grpB", lfc=1.0, upshot=upshot)
    design = pb.obs[["grpB", "batb2"]].to_numpy(dtype=float)
    want = edge_rs.run_edger_ql(
        pb.layers["sum"].toarray().T.astype(float),
        pl.DataFrame(
            np.column_stack([np.ones(len(design)), design]),
            schema=["Intercept", "grpB", "batb2"],
            orient="row",
        ),
        coef="grpB",
        lfc=1.0,
        upshot=upshot,
    )
    np.testing.assert_allclose(got["p_value"], want["p_value"], rtol=1e-12)
    np.testing.assert_allclose(got["f_stat"], want["f_stat"], rtol=1e-12)
    # the reported effect stays the unthresholded estimate
    point = edge_rs.edger(pb, "~ grpB + batb2", coef="grpB")
    np.testing.assert_array_equal(got["log_fc"], point["log_fc"])
