//! NEBULA: negative binomial mixed models for single cell.
//!
//! Ported from the `nebula` package sources, not edgePython, which skips
//! NEBULA-LN's variance refit and so has standard errors up to 56 per cent off.
//! See `UPSTREAM_DEVIATIONS.md` A20.

pub mod nebula;
pub mod pml;
pub mod ptmg;
pub mod shrink;
pub mod test;
pub(crate) mod zeros;
