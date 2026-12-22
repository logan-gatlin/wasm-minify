// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! A function's labels and the branches to them, for passes that change every
//! way out of a block at once.

use crate::passes::branches::children;
use crate::passes::inline::branch_targets;
use crate::passes::tails::{dce_function, terminates};
use crate::util::{HashMap, HashSet};
use walrus::LocalFunction;
use walrus::ir::*;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Block,
    If,
    Loop,
}

/// A `block`, `loop` or `if`.
pub struct Label {
    pub kind: Kind,
    /// Its body, or both arms of an `if`.
    pub seqs: Vec<InstrSeqId>,
    /// Where the instruction is.
    pub parent: InstrSeqId,
    pub at: usize,
}

#[derive(Default)]
pub struct Labels {
    /// Parents before children, and siblings in order. A pass that goes
    /// through them backwards finds each [`Label::at`] still right, as long as
    /// it only edits code inside the label and behind it.
    pub labels: Vec<Label>,
    /// The sequences that end in a `br` to each label.
    pub brs: HashMap<InstrSeqId, Vec<InstrSeqId>>,
    /// The sequences with a `br_if` to each label, once for each `br_if`.
    pub br_ifs: HashMap<InstrSeqId, Vec<InstrSeqId>>,
    /// The labels that any other instruction can branch to.
    pub pinned: HashSet<InstrSeqId>,
    pub places: HashMap<InstrSeqId, Place>,
    /// The deepest [`Place::depth`].
    pub depth: usize,
    pub has_try: bool,
}

#[derive(Clone, Copy)]
pub struct Place {
    /// How many labels the sequence is in, not counting its own.
    pub depth: usize,
    /// How many `try_table` bodies it is in.
    pub tries: usize,
}

impl Labels {
    /// Removes dead code, so that a `br` is always the last instruction of its
    /// sequence. `None` for a function with legacy exception handling, whose
    /// `delegate` and `rethrow` count labels.
    pub fn of(f: &mut LocalFunction) -> Option<Labels> {
        let mut out = Labels::default();
        let mut stack = vec![(f.entry_block(), Place { depth: 0, tries: 0 })];
        while let Some((s, place)) = stack.pop() {
            out.places.insert(s, place);
            out.depth = out.depth.max(place.depth);
            let depth = place.depth + 1;
            let instrs = &f.block(s).instrs;
            for (at, (i, _)) in instrs.iter().enumerate() {
                if at + 1 < instrs.len() && terminates(i) {
                    dce_function(f);
                    return Labels::of(f);
                }
                let kind = match i {
                    Instr::Block(_) => Kind::Block,
                    Instr::IfElse(_) => Kind::If,
                    Instr::Loop(_) => Kind::Loop,
                    Instr::Try(_) | Instr::Rethrow(_) => return None,
                    Instr::Br(b) => {
                        out.brs.entry(b.block).or_default().push(s);
                        continue;
                    }
                    Instr::BrIf(b) => {
                        out.br_ifs.entry(b.block).or_default().push(s);
                        continue;
                    }
                    _ => {
                        out.pinned.extend(branch_targets(i));
                        if let Instr::TryTable(t) = i {
                            let tries = place.tries + 1;
                            stack.push((t.seq, Place { depth, tries }));
                            out.has_try = true;
                        }
                        continue;
                    }
                };
                let seqs = children(i);
                stack.extend(seqs.iter().map(|&c| (c, Place { depth, ..place })));
                out.labels.push(Label {
                    kind,
                    seqs,
                    parent: s,
                    at,
                });
            }
        }
        Some(out)
    }
}

/// Whether control can reach the end of `s`, in a function without dead code.
pub fn falls_through(f: &LocalFunction, s: InstrSeqId) -> bool {
    !f.block(s).instrs.last().is_some_and(|(i, _)| terminates(i))
}
