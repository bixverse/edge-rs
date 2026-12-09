"""edgeR's binomial quasi-likelihood pipeline: `binQLFit` and `binQLFTest`.

Differential proportions from paired counts: methylated and unmethylated reads,
cells in and out of a population, inclusion and exclusion reads of an exon.

>>> fit = edge_rs.bin_ql_fit(methylated, unmethylated, design)
>>> res = edge_rs.bin_ql_ftest(fit, coef="treated")
>>> edge_rs.top_tags(res, feature_ids=regions)
"""

from collections.abc import Sequence

import numpy as np
from beartype import beartype

from edge_rs import _edge_rs
from edge_rs._edge_rs import BinQLFit
from edge_rs._edger import QLTest
from edge_rs._validate import CONF, Coef, Contrast, Design, as_counts, as_design, tested


@beartype(conf=CONF)
def bin_ql_fit(
    successes: np.ndarray,
    failures: np.ndarray,
    design: Design,
    *,
    abundance_trend: bool = True,
    robust: bool = True,
    prior_count: float = 1.0,
) -> BinQLFit:
    """Fit a quasi-likelihood binomial GLM per feature, edgeR's `binQLFit`.

    The deviance is adjusted for leverage and for the small-count bias of the
    binomial, then squeezed against the average log-CPM of the coverage
    `successes + failures`. No normalisation and no library sizes: the
    coverage is the binomial weight.

    Args:
        successes: `(n_features, n_samples)` first count of each pair.
        failures: Second count of each pair, same shape.
        design: `(n_samples, n_coef)` design with an intercept. A polars
            frame's column names can later be used as `coef`.
        abundance_trend: Trend the prior quasi-dispersion on abundance.
        robust: Robust empirical Bayes, so outlier features get a smaller prior.
        prior_count: Added as `ceil(prior_count) / 2` to both counts for the
            reported coefficients. The test uses the unshrunk ones.

    Returns:
        The `BinQLFit`, to hand to `bin_ql_ftest`.

    Raises:
        ValueError: On mismatched shapes or negative counts.
        EdgeRsError: If the design is not full rank.
    """
    y = as_counts(successes)
    z = as_counts(failures)
    if y.shape != z.shape:
        raise ValueError(
            f"`successes` is {y.shape} but `failures` is {z.shape}; they must match."
        )
    mm, names = as_design(design, y.shape[1])
    return _edge_rs.bin_ql_fit(y, z, mm, abundance_trend, robust, prior_count, names)


@beartype(conf=CONF)
def bin_ql_ftest(
    fit: BinQLFit,
    *,
    coef: Coef | None = None,
    contrast: Contrast | None = None,
    lor: float | Sequence[float] = 0.0,
    upshot: bool = True,
) -> QLTest:
    """Quasi-likelihood F-test per feature, edgeR's `binQLFTest`.

    `log_fc` on the result is the log2 odds ratio. With `lor > 0` the null is
    an odds ratio inside `[-lor, lor]` on the log2 scale rather than one, and
    `f_stat` is the F quantile of the threshold p-value.

    Args:
        fit: The `BinQLFit`.
        coef: 0-based design column(s) or names to drop from the null model.
            Several give an F-test on all of them. `None` tests the last
            column.
        contrast: Weights over the design columns, a vector or an
            `(n_coef, n_contrasts)` matrix. Exclusive with `coef`.
        lor: Log2 odds-ratio threshold, one value or one per tested
            coefficient.
        upshot: Under a threshold, integrate over a uniform prior on the true
            odds ratio (UPSHOT, edgeR's default) rather than TREAT.

    Returns:
        The `QLTest`, to hand to `top_tags`.

    Raises:
        ValueError: On an unknown coefficient, both `coef` and `contrast`, or a
            negative `lor`.
    """
    coefs, c = tested(fit.coef_names, fit.n_coef, coef, contrast)
    res = _edge_rs.bin_ql_ftest(
        fit,
        coefs,
        None if c is None else c.ravel(order="F").tolist(),
        1 if c is None else c.shape[1],
        [float(lor)] if isinstance(lor, (int, float)) else [float(v) for v in lor],
        upshot,
    )
    return QLTest(
        log_fc=np.ascontiguousarray(res["log_or"][:, 0]),
        log_cpm=res["log_cpm"],
        f_stat=res["f_stat"],
        p_value=res["p_value"],
        df_test=res["df_test"],
        df_total=res["df_total"],
    )
