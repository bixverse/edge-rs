# %% [markdown]
# # Differential proportions
#
# ## Intro
#
# Some questions come as pairs of counts rather than one: methylated and
# unmethylated reads at a CpG region, cells inside and outside a population,
# reads including and skipping an exon. What changes between conditions is the
# *proportion*, and the coverage only says how sure we are about it.
#
# edgeR 5.0 added a binomial counterpart to its quasi-likelihood pipeline for
# exactly this: `binQLFit()` and `binQLFTest()`. `edge_rs` ports both, checked
# against edgeR 5.0.0. The shape is the one you know from the negative binomial
# side:
#
# ```
# bin_ql_fit()  -> bin_ql_ftest()  -> top_tags()
# ```
#
# There is no normalisation step. The coverage `successes + failures` is the
# binomial weight, so library size never enters.

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import edge_rs

# %% [markdown]
# ## The data
#
# Simulated, so we know the answer. 3000 regions in eight samples, four
# controls and four treated, with methylation drawn from a beta-binomial: the
# extra-binomial spread between replicates is what the quasi-likelihood
# dispersion has to soak up. Coverage runs from a handful of reads to a few
# hundred, and one region in ten gets a real shift on the logit scale.

# %%
rng = np.random.default_rng(42)
n_regions, n_per_group = 3000, 4
group = np.repeat(["control", "treated"], n_per_group)

base = rng.normal(0.0, 1.5, n_regions)
shift = np.zeros(n_regions)
changed = rng.choice(n_regions, n_regions // 10, replace=False)
shift[changed] = rng.choice([-1.0, 1.0], changed.size) * rng.uniform(
    0.5, 2.5, changed.size
)
coverage_mu = np.exp(rng.uniform(np.log(5), np.log(300), n_regions))

methylated = np.empty((n_regions, group.size))
unmethylated = np.empty((n_regions, group.size))
for j, g in enumerate(group):
    p = 1 / (1 + np.exp(-(base + shift * (g == "treated"))))
    p = rng.beta(p * 30, (1 - p) * 30)
    n = rng.negative_binomial(5, 5 / (5 + coverage_mu))
    methylated[:, j] = rng.binomial(n, p)
    unmethylated[:, j] = n - methylated[:, j]

design = pl.DataFrame(
    {"intercept": np.ones(group.size), "treated": (group == "treated").astype(float)}
)
design

# %% [markdown]
# ## Fit
#
# One call. Each region gets a binomial GLM on the logit scale, its deviance is
# adjusted for leverage and for the small-count bias of the binomial (exact
# below 20 reads, a Poisson approximation above), and the resulting
# quasi-dispersions are squeezed towards a trend in abundance.

# %%
fit = edge_rs.bin_ql_fit(methylated, unmethylated, design)
fit

# %% [markdown]
# The trend is worth a look, as `plotQLDisp()` would show it. Low-coverage
# regions are noisier, and the prior follows that down the abundance axis.

# %%
order = np.argsort(fit.ave_log_cpm)
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(fit.ave_log_cpm, np.sqrt(fit.s2_post), s=3, alpha=0.4, label="posterior")
ax.plot(
    fit.ave_log_cpm[order], np.sqrt(fit.s2_prior[order]), c="C3", label="prior trend"
)
ax.set(xlabel="Average log2-CPM of coverage", ylabel="sqrt quasi-dispersion")
ax.legend()
plt.show()

# %% [markdown]
# ## Test
#
# `log_fc` on the result is the log2 odds ratio, treated against control.

# %%
ids = [f"region{i}" for i in range(n_regions)]
res = edge_rs.bin_ql_ftest(fit, coef="treated")
table = edge_rs.top_tags(res, feature_ids=ids)
table.head()

# %% [markdown]
# With the truth in hand we can score the calls at 5% FDR.

# %%
called = set(table.filter(pl.col("fdr") < 0.05)["feature_id"].to_list())
truth = {f"region{i}" for i in changed}
print(f"called {len(called)}, true positives {len(called & truth)} of {len(truth)}")
print(f"observed FDR {len(called - truth) / max(len(called), 1):.3f}")

# %% [markdown]
# ## Testing against a threshold
#
# A significant odds ratio of 1.05 is rarely what anyone is after. edgeR 5.0
# lets the null be an interval instead: `lor=1` tests whether the log2 odds
# ratio is beyond one in absolute value. The default integrates over the true
# effect inside the interval (UPSHOT); `upshot=False` gives the older TREAT
# p-value. Both are far less blunt than filtering on fold change after the
# fact.

# %%
res_lor = edge_rs.bin_ql_ftest(fit, coef="treated", lor=1.0)
big = edge_rs.top_tags(res_lor, feature_ids=ids, p_cutoff=0.05)
print(f"{big.height} regions with |log2 OR| credibly beyond 1")
hit = np.isin(ids, big["feature_id"].to_list())

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(res.log_cpm, res.log_fc, s=3, c="lightgrey")
ax.scatter(res.log_cpm[hit], res.log_fc[hit], s=4, c="C3", label="lor = 1, 5% FDR")
ax.axhline(1, ls=":", c="k")
ax.axhline(-1, ls=":", c="k")
ax.set(xlabel="Average log2-CPM of coverage", ylabel="log2 odds ratio")
ax.legend()
plt.show()

# %% [markdown]
# Contrasts and several coefficients at once work as in `glm_ql_ftest`: pass
# `contrast=` or a list to `coef=`, and `lor=` takes one threshold per tested
# coefficient.
#
# ## References
#
# Lizhong Chen and Gordon Smyth wrote `binQLFit()` and `binQLFTest()` for
# edgeR 5.0; see their help pages in Bioconductor 3.24.
#
# Lund, Nettleton, McCarthy and Smyth (2012). Detecting differential
# expression in RNA-sequence data using quasi-likelihood with shrunken
# dispersion estimates. *SAGMB* 11(5).
#
# McCarthy and Smyth (2009). Testing significance relative to a fold-change
# threshold is a TREAT. *Bioinformatics* 25(6).
