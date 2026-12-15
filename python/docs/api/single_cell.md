# Single cell

NEBULA, edgeR quasi-likelihood and the edgeR quasi-binomial test on an
`AnnData`, returning a pandas frame. Needs the `anndata` extra.

`edger` takes pseudobulk, and `edger_binomial` takes cells or sample counts, so
the samples stay the replicates. Aggregate cells with `scanpy.get.aggregate`
before `edger`.

Worked through in [NEBULA on AnnData](../vignettes/nebula_anndata.ipynb).

::: edge_rs
    options:
      members:
        - nebula
        - edger
        - edger_binomial
        - gpu_available
