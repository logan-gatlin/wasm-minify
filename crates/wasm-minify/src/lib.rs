// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! The size-reducing parts of `wasm-opt -Oz`, as passes over a [`walrus::Module`].
//!
//! The quickest way in is [`shrink`], which takes a module's bytes and returns
//! the optimized bytes:
//!
//! ```no_run
//! let wasm = std::fs::read("in.wasm").unwrap();
//! let out = wasm_minify::shrink(&wasm).unwrap();
//! ```
//!
//! To work on a module yourself, parse it with a config that
//! [`reorder_functions`] has set up, call [`optimize`] and emit it. To run a
//! subset of passes or report what each one did, run [`Pass`]es one at a
//! time:
//!
//! ```no_run
//! # let mut module = walrus::Module::default();
//! use wasm_minify::Pass;
//! wasm_minify::gc(&mut module);
//! for pass in Pass::DEFAULT {
//!     let stats = pass.run(&mut module);
//!     eprintln!("{pass}: {stats}");
//! }
//! wasm_minify::gc(&mut module);
//! ```
//!
//! Output is deterministic: the same input always produces the same bytes,
//! even though the passes run in parallel.

mod labels;
pub mod passes;
mod reorder;
mod size;
mod stack;
#[cfg(test)]
mod test_util;
mod util;

pub use reorder::{most_used_first, reorder_functions};
pub use util::gc;

use passes::*;
use std::fmt;
use std::str::FromStr;
use walrus::Module;

/// One optimization pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Pass {
    /// Remove functions that are in a table but cannot be called from there
    /// ([`dead_slots`]).
    DeadSlots,
    /// Drop the zero bytes of active data segments ([`memory_packing`]).
    MemoryPacking,
    /// Replace calls to forwarding thunks with calls to their target ([`thunks`]).
    Thunks,
    /// Merge functions with identical bodies ([`dedupe`]).
    Dedupe,
    /// Merge functions that differ only in constants ([`merge_similar`]).
    MergeSimilar,
    /// Remove parameters and results that carry nothing ([`dead_args`]).
    DeadArgs,
    /// Inline functions where that makes the module smaller ([`inline`]).
    Inline,
    /// Simplify branches, remove the ones that go where control already
    /// does, and remove code after instructions that never fall through
    /// ([`branches`]).
    Branches,
    /// Compute repeated `$base + C` addresses once ([`addr_cse`]).
    AddrCse,
    /// Share identical code that ends in a terminator ([`tails::fold`]).
    FoldTails,
    /// Share identical code before branches to the same place ([`fold_branches`]).
    FoldBranches,
    /// Remove writes of a constant a local already holds ([`locals::redundant`]).
    RedundantSets,
    /// Keep a constant used many times in a local ([`const_hoist`]).
    ConstHoist,
    /// Return a value from a block on the stack instead of in a local
    /// ([`block_results`]).
    BlockResults,
    /// Reuse locals whose lifetimes don't overlap, and remove writes that
    /// are never read ([`locals::coalesce`]).
    CoalesceLocals,
    /// Remove `local.set`/`local.get` pairs the stack can carry ([`locals::stackify`]).
    Stackify,
    /// Rewrite legacy exception handling (`try`, `delegate`, `rethrow`) as
    /// `try_table` and `throw_ref` ([`exnref`]). Not part of the default
    /// pipeline: it changes which engines can run the module, not its size.
    TranslateToExnref,
}

impl Pass {
    /// Every pass, once each.
    pub const ALL: &[Pass] = &[
        Pass::DeadSlots,
        Pass::MemoryPacking,
        Pass::Thunks,
        Pass::Dedupe,
        Pass::MergeSimilar,
        Pass::DeadArgs,
        Pass::Inline,
        Pass::Branches,
        Pass::AddrCse,
        Pass::FoldTails,
        Pass::FoldBranches,
        Pass::RedundantSets,
        Pass::ConstHoist,
        Pass::BlockResults,
        Pass::CoalesceLocals,
        Pass::Stackify,
        Pass::TranslateToExnref,
    ];

    /// The default pipeline, in order. Some passes appear twice.
    pub const DEFAULT: &[Pass] = &[
        // First, so that no pass works on functions that then go, or counts
        // them as callers.
        Pass::DeadSlots,
        Pass::MemoryPacking,
        Pass::Thunks,
        Pass::Dedupe,
        Pass::MergeSimilar,
        // After merge-similar, which passes on parameters that need not be
        // there. Running it before instead lost 0.02% of the module, and after
        // inline 0.03%; running it in both places gained nothing.
        Pass::DeadArgs,
        // Before inline and fold-tails: addr-cse only sees a frame pointer
        // defined at the top level of a function, and both nest code. Running
        // it after inline instead lost about 0.1% of the module.
        Pass::AddrCse,
        Pass::Inline,
        // Again: functions that call different copies of one function are only
        // similar once those are inlined.
        Pass::MergeSimilar,
        Pass::FoldTails,
        // After fold-tails: a folded tail leaves `block … end  br $tail`
        // behind, which branches threads. Running branches before addr-cse as
        // well made the output larger. Branches also removes the dead code
        // inlining leaves.
        Pass::Branches,
        Pass::FoldBranches,
        // Before const-hoist, which turns the constants into `local.get`s.
        Pass::RedundantSets,
        Pass::ConstHoist,
        // Before stackify, which removes the write behind a block when a read
        // follows. Running it before the second stackify as well saved 40
        // bytes in 40 MB.
        Pass::BlockResults,
        // Before coalesce-locals: stackify turns `local.set` into `local.tee`
        // where the stack can carry the value, and coalesce-locals then
        // removes the tees whose local is not read again.
        Pass::Stackify,
        Pass::CoalesceLocals,
        Pass::Stackify,
        // A second coalesce-locals after stackify changed no output in the
        // corpus, and neither did running dedupe and thunks again at the end.
    ];

    /// The pass's command-line name, such as `coalesce-locals`.
    pub fn name(self) -> &'static str {
        match self {
            Pass::DeadSlots => "dead-slots",
            Pass::MemoryPacking => "memory-packing",
            Pass::Thunks => "thunks",
            Pass::Dedupe => "dedupe",
            Pass::MergeSimilar => "merge-similar",
            Pass::DeadArgs => "dead-args",
            Pass::Inline => "inline",
            Pass::Branches => "branches",
            Pass::AddrCse => "addr-cse",
            Pass::FoldTails => "fold-tails",
            Pass::FoldBranches => "fold-branches",
            Pass::RedundantSets => "redundant-sets",
            Pass::ConstHoist => "const-hoist",
            Pass::BlockResults => "block-results",
            Pass::CoalesceLocals => "coalesce-locals",
            Pass::Stackify => "stackify",
            Pass::TranslateToExnref => "translate-to-exnref",
        }
    }

    /// Run the pass on `m`.
    ///
    /// Passes can leave unused items behind, and do better on a module
    /// without any: run [`gc`] before the first pass and after the last.
    pub fn run(self, m: &mut Module) -> Stats {
        match self {
            Pass::DeadSlots => Stats::DeadSlots(dead_slots::run(m)),
            Pass::MemoryPacking => Stats::MemoryPacking(memory_packing::run(m)),
            Pass::Thunks => Stats::Thunks(thunks::run(m)),
            Pass::Dedupe => Stats::Dedupe(dedupe::run(m)),
            Pass::MergeSimilar => Stats::MergeSimilar(merge_similar::run(m)),
            Pass::DeadArgs => Stats::DeadArgs(dead_args::run(m)),
            Pass::Inline => Stats::Inline(inline::run(m, 50)),
            Pass::Branches => Stats::Branches(branches::run(m)),
            Pass::AddrCse => Stats::AddrCse(addr_cse::run(m)),
            Pass::FoldTails => Stats::FoldTails(tails::fold(m)),
            Pass::FoldBranches => Stats::FoldBranches(fold_branches::run(m)),
            Pass::RedundantSets => Stats::RedundantSets(locals::redundant(m)),
            Pass::ConstHoist => Stats::ConstHoist(const_hoist::run(m)),
            Pass::BlockResults => Stats::BlockResults(block_results::run(m)),
            Pass::CoalesceLocals => Stats::CoalesceLocals(locals::coalesce(m)),
            Pass::Stackify => Stats::Stackify(locals::stackify(m)),
            Pass::TranslateToExnref => Stats::TranslateToExnref(exnref::run(m)),
        }
    }
}

impl fmt::Display for Pass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Pass {
    type Err = UnknownPass;

    fn from_str(s: &str) -> Result<Pass, UnknownPass> {
        Pass::ALL
            .iter()
            .copied()
            .find(|p| p.name() == s)
            .ok_or_else(|| UnknownPass(s.to_string()))
    }
}

/// A pass name that [`Pass::from_str`] doesn't know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownPass(pub String);

impl fmt::Display for UnknownPass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown pass `{}` (known:", self.0)?;
        for p in Pass::ALL {
            write!(f, " {p}")?;
        }
        f.write_str(")")
    }
}

impl std::error::Error for UnknownPass {}

/// What one [`Pass::run`] did. `Display` prints the counts.
#[derive(Debug)]
#[non_exhaustive]
pub enum Stats {
    DeadSlots(dead_slots::Stats),
    MemoryPacking(memory_packing::Stats),
    Thunks(thunks::Stats),
    Dedupe(dedupe::Stats),
    MergeSimilar(merge_similar::Stats),
    DeadArgs(dead_args::Stats),
    Inline(inline::Stats),
    Branches(branches::Stats),
    AddrCse(addr_cse::Stats),
    FoldTails(tails::Stats),
    FoldBranches(fold_branches::Stats),
    RedundantSets(locals::RedundantStats),
    ConstHoist(const_hoist::Stats),
    BlockResults(block_results::Stats),
    CoalesceLocals(locals::CoalesceStats),
    Stackify(locals::StackifyStats),
    TranslateToExnref(exnref::Stats),
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stats::DeadSlots(s) => write!(f, "{s:?}"),
            Stats::MemoryPacking(s) => write!(f, "{s:?}"),
            Stats::Thunks(s) => write!(f, "{s:?}"),
            Stats::Dedupe(s) => write!(f, "{s:?}"),
            Stats::MergeSimilar(s) => write!(f, "{s:?}"),
            Stats::DeadArgs(s) => write!(f, "{s:?}"),
            Stats::Inline(s) => write!(f, "{s:?}"),
            Stats::FoldTails(s) => write!(f, "{s:?}"),
            Stats::FoldBranches(s) => write!(f, "{s:?}"),
            Stats::Branches(s) => write!(f, "{s:?}"),
            Stats::AddrCse(s) => write!(f, "{s:?}"),
            Stats::RedundantSets(s) => write!(f, "{s:?}"),
            Stats::ConstHoist(s) => write!(f, "{s:?}"),
            Stats::BlockResults(s) => write!(f, "{s:?}"),
            Stats::CoalesceLocals(s) => write!(f, "{s:?}"),
            Stats::Stackify(s) => write!(f, "{s:?}"),
            Stats::TranslateToExnref(s) => write!(f, "{s:?}"),
        }
    }
}

/// Run [`gc`], the [default pipeline](Pass::DEFAULT), then [`gc`] again.
pub fn optimize(m: &mut Module) {
    // First, so that no pass counts an unused function as a caller or
    // merges a function with one.
    gc(m);
    for pass in Pass::DEFAULT {
        pass.run(m);
    }
    gc(m);
}

/// Parse `wasm`, [`optimize`] it and emit it with [the most-used functions
/// first](reorder_functions).
pub fn shrink(wasm: &[u8]) -> walrus::Result<Vec<u8>> {
    let mut config = walrus::ModuleConfig::new();
    reorder_functions(&mut config);
    let mut m = config.parse(wasm)?;
    optimize(&mut m);
    Ok(m.emit_wasm())
}

#[cfg(test)]
mod tests {
    use super::Pass;

    #[test]
    fn pass_names_round_trip() {
        for &p in Pass::ALL {
            assert_eq!(p.name().parse::<Pass>(), Ok(p));
        }
        assert!("no-such-pass".parse::<Pass>().is_err());
    }

    #[test]
    fn default_pipeline_uses_known_passes() {
        for p in Pass::DEFAULT {
            assert!(Pass::ALL.contains(p), "{p}");
        }
        for p in [Pass::RedundantSets, Pass::ConstHoist] {
            assert!(Pass::DEFAULT.contains(&p), "{p}");
        }
    }

    /// The name section does not ship, so it must not change the code. The
    /// callee costs more to inline (four argument `local.set`s) than its
    /// function entry saves; only its long name would have paid for it.
    #[test]
    fn names_do_not_change_code() {
        let name = "x".repeat(200);
        let wat = format!(
            "(module
               (func ${name} (param i32 i32 i32 i32) (result i32)
                 local.get 0  local.get 1  i32.add  local.get 2  i32.add  local.get 3  i32.add)
               (func $f (export \"f\") (result i32)
                 i32.const 1  i32.const 2  i32.const 3  i32.const 4  call ${name}))"
        );
        let named = wat::parse_str(&wat).unwrap();
        let mut m = walrus::Module::from_buffer(&named).unwrap();
        for f in m.funcs.iter_mut() {
            f.name = None;
        }
        let unnamed = m.emit_wasm();
        let code = |wasm: &[u8]| {
            let out = super::shrink(wasm).unwrap();
            crate::test_util::validate(&out);
            wasmparser::Parser::new(0)
                .parse_all(&out)
                .find_map(|p| match p.unwrap() {
                    wasmparser::Payload::CodeSectionStart { range, .. } => {
                        Some(out[range].to_vec())
                    }
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(code(&named), code(&unnamed));
    }

    /// Nor may a config that leaves the name section out: `dedupe` and
    /// `merge-similar` have to find each function in a module that has none.
    #[test]
    fn works_without_a_name_section() {
        let twin = |name: &str| {
            format!(
                "(func (export \"{name}\") (param i32) (result i32)
                   local.get 0  i32.load offset=8  i32.const 9  i32.mul)"
            )
        };
        let similar = |name: &str, factor: i32| {
            let loads = "local.get 0  i32.load offset=16  i32.add ".repeat(8);
            format!(
                "(func (export \"{name}\") (param i32) (result i32)
                   local.get 0  i32.const {factor}  i32.mul {loads})"
            )
        };
        let wat = format!(
            "(module (memory 1) {} {} {} {})",
            twin("a"),
            twin("b"),
            similar("c", 100000),
            similar("d", 200000)
        );
        let wasm = wat::parse_str(&wat).unwrap();
        for names in [true, false] {
            let mut m = walrus::ModuleConfig::new()
                .generate_name_section(names)
                .parse(&wasm)
                .unwrap();
            let deduped = super::passes::dedupe::run(&mut m);
            assert_eq!(deduped.removed, 1, "names: {names}");
            let similar = super::passes::merge_similar::run(&mut m);
            assert_eq!(similar.merged, 2, "names: {names}");
            crate::test_util::emit(&mut m);
        }
    }

    /// The whole pipeline on a function with something for most passes: the
    /// result validates and its code is smaller than a walrus round trip's.
    #[test]
    fn shrink_validates() {
        let wasm = wat::parse_str(
            "(module (memory 1)
               (func $g (param i32) (result i32) local.get 0)
               (func $f (export \"f\") (param i32) (result i32) (local i32 i32)
                 i32.const 0  local.set 1
                 block
                   local.get 0  if
                     i32.const 1048576  call $g  local.set 2
                     local.get 0  i32.const 1048576  i32.store
                     local.get 2  local.set 1
                     br 1
                   end
                   i32.const 1048576  call $g  local.set 1
                   i32.const 1048576  call $g  drop
                 end
                 local.get 1))",
        )
        .unwrap();
        let out = super::shrink(&wasm).unwrap();
        crate::test_util::validate(&out);
        let round_trip = walrus::Module::from_buffer(&wasm).unwrap().emit_wasm();
        assert!(
            out.len() < round_trip.len(),
            "{} -> {}",
            round_trip.len(),
            out.len()
        );
        // The four uses of the address share one constant, and the branch
        // out of the `if` became an `else`.
        let text = crate::test_util::function_text(&out, "f");
        assert_eq!(text.matches("i32.const 1048576").count(), 1, "{text}");
        assert!(text.contains(" else ") && !text.contains("br "), "{text}");
    }
}
