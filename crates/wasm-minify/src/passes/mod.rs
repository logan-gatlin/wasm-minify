// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! The individual passes. Each module's `run` function (or functions) takes a
//! [`walrus::Module`] and returns counts of what it changed. [`crate::Pass`]
//! is usually the easier way to call them.

pub mod addr_cse;
pub mod block_results;
pub mod branches;
pub mod const_hoist;
pub mod dead_args;
pub mod dead_slots;
pub mod dedupe;
pub mod exnref;
pub mod fold_branches;
pub mod inline;
pub mod locals;
pub mod memory_packing;
pub mod merge_similar;
pub mod tails;
pub mod thunks;
