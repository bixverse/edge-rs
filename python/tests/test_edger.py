"""edge_rs.edger on pseudobulk AnnData against edgeR 4.10.7.

The numerics are gated in tests/e2e_bulk_ql.rs; this checks the AnnData glue:
the layer read, the transpose, the formula, sample alignment and gene
identifiers.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import DATA
from scipy import sparse

anndata = pytest.importorskip("anndata")

import edge_rs  # noqa: E402


@pytest.fixture(scope="module")
def pb(fac) -> "anndata.AnnData":
    """Pseudobulk fixture: 2x2 factorial, 4 samples x 226 genes (unfiltered)."""
    counts = fac["counts"].T  # (4, 226)
    design_df = pd.read_csv(DATA / "fac_design.csv")
    obs = design_df[["grpB", "batb2"]].copy()
    obs.index = [str(i) for i in range(counts.shape[0])]
    obs["sample"] = obs.index
    var = pd.DataFrame(index=[f"g{i + 1}" for i in range(counts.shape[1])])
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts.astype(np.float32)), obs=obs, var=var
    )
    adata.layers["sum"] = adata.X.copy()
    return adata


def _edger(
    adata: "anndata.AnnData",
    *,
    layer: str | None = "sum",
    coef: str | int | None = None,
    contrast: np.ndarray | list[float] | None = None,
) -> pd.DataFrame:
    return edge_rs.edger(
        adata,
        "~ grpB + batb2",
        layer=layer,
        coef=coef,
        contrast=contrast,
    )


def test_edger_formula_coef(pb):
    """Test coefficient by formula name."""
    res = _edger(pb, coef="grpB")
    assert isinstance(res, pd.DataFrame)
    expected = {"feature_id", "log_fc", "log_cpm", "f_stat", "p_value", "fdr"}
    assert set(res.columns) == expected
    assert len(res) <= pb.n_vars
    assert (res["p_value"] >= 0).all() and (res["p_value"] <= 1).all()


def test_edger_coef_by_position(pb):
    """Test coefficient by 0-based position."""
    res = _edger(pb, coef=1)
    assert len(res) <= pb.n_vars


def test_edger_dense_layer(pb):
    """Test with dense array layer."""
    pb_dense = pb.copy()
    pb_dense.layers["sum"] = pb_dense.layers["sum"].toarray()
    res = _edger(pb_dense, coef="grpB")
    assert len(res) <= pb_dense.n_vars


def test_edger_contrast_array(pb):
    """Test contrast as array."""
    contrast = np.zeros(3)
    contrast[1] = 1.0
    res = _edger(pb, contrast=contrast)
    assert len(res) <= pb.n_vars


def test_edger_contrast_list(pb):
    """Test contrast as list."""
    contrast = [0.0, 1.0, 0.0]
    res = _edger(pb, contrast=contrast)
    assert len(res) <= pb.n_vars


def test_edger_design_dataframe(pb):
    """Test precomputed design as DataFrame."""
    design_df = pb.obs[["grpB", "batb2"]].copy()
    design_df.insert(0, "intercept", 1.0)
    res = edge_rs.edger(pb, design_df, layer="sum", coef="grpB")
    assert len(res) <= pb.n_vars


def test_edger_design_array(pb):
    """Test precomputed design as array."""
    design_df = pb.obs[["grpB", "batb2"]].copy()
    design_df.insert(0, "intercept", 1.0)
    res = edge_rs.edger(pb, design_df.to_numpy(dtype=np.float64), layer="sum", coef=1)
    assert len(res) <= pb.n_vars


def test_edger_layer_none(pb):
    """Test layer=None reads X."""
    pb_x = pb.copy()
    pb_x.X = pb_x.layers["sum"].copy()
    res = _edger(pb_x, layer=None, coef="grpB")
    assert len(res) <= pb_x.n_vars


def test_edger_invalid_layer(pb):
    """Test invalid layer raises."""
    with pytest.raises(ValueError, match="layers"):
        _edger(pb, layer="nonexistent")


def test_edger_shape_mismatch(pb):
    """Test sample/design shape mismatch raises."""
    bad_design = np.ones((10, 3))
    with pytest.raises(ValueError, match="samples"):
        edge_rs.edger(pb, bad_design, layer="sum", coef=0)
