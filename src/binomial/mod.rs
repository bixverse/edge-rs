//! Binomial GLMs for paired counts: edgeR 5.0's `binFit`, `binQLFit` and
//! `binQLFTest`, for differential proportions (methylation, cell-type
//! composition, alternative splicing ratios).

pub mod fit;
pub mod ql;

pub use fit::{BinFit, BinInput, bin_fit};
pub use ql::{BinQlFit, BinQlParams, BinQlTest, bin_ql_fit, bin_ql_ftest};
