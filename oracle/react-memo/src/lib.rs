//! Component shapes for the React memoization matrix (`oracle/react-memo/run.mjs`).
//!
//! Every exported root has a TSX twin of the same name under `tsx/`. Both render byte-identical
//! DOM; the runner counts the `data-m` subtrees and `probe`d computations each toolchain redoes
//! without need. Sources stay idiomatic for their language: no manual memoization unless a
//! scenario is about manual memoization.

mod common;
mod composition;
mod derived;
mod items;
mod lists;
