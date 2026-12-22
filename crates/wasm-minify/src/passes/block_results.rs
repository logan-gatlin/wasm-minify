// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Returning a value from a block on the stack instead of in a local (the
//! block and `if` return values of binaryen's `simplify-locals`).
//!
//! LLVM lowers a phi to a write of the same local on every path into a block's
//! end. When each of those writes could leave its value on the stack instead,
//! the value becomes the block's result, and one write behind the block
//! replaces them all:
//!
//! ```text
//! block $b                            block $b (result i32)
//!   … <v1>  local.set $x  br $b         … <v1>  br $b
//!   … <v2>  local.set $x         →      … <v2>
//! end                                 end
//!                                     local.set $x
//! ```
//!
//! `stackify` then often finds the read right behind the new write, and the
//! local is not needed at all.
//!
//! The write does not have to be the last thing on its path. Its value can wait
//! under the code that follows it, provided that code
//! - leaves the stack as it found it,
//! - does not mention `$x`, and
//! - cannot leave for anywhere but the block's end while the function still
//!   runs: on such a path, the write to `$x` would be lost.
//!
//! A `br_if $b` leaves its value on the stack when it does not branch, so there
//! the write moves behind the `br_if`. That saves nothing by itself, but lets
//! the block's other exits change.

use crate::labels::{Kind, Label, Labels, falls_through};
use crate::passes::branches::children;
use crate::passes::inline::{branch_targets, local_of};
use crate::stack::effect_with_br_if;
use crate::util::HashSet;
use walrus::ir::*;
use walrus::{LocalFunction, LocalId, Module, ValType};

#[derive(Default, Debug)]
pub struct Stats {
    pub blocks: usize,
    pub writes: usize,
}

crate::sum_stats!(Stats: blocks, writes);

/// A way to a label: the `br` or `br_if` at `seq[at]`, or the end of `seq`.
#[derive(Clone, Copy)]
struct Exit {
    seq: InstrSeqId,
    at: usize,
    conditional: bool,
}

/// How many instructions, with those nested in them, a value may wait for.
/// More hardly ever helps, and without a bound nested blocks would be walked
/// once for each of their parents.
const REACH: usize = 256;

/// Every exit to `label`, unless there is one that cannot carry a value.
fn exits(f: &LocalFunction, labels: &Labels, label: &Label) -> Option<Vec<Exit>> {
    let mut exits = Vec::new();
    for l in &label.seqs {
        if labels.pinned.contains(l) {
            return None;
        }
        for &seq in labels.brs.get(l).into_iter().flatten() {
            exits.push(Exit {
                seq,
                at: f.block(seq).instrs.len() - 1,
                conditional: false,
            });
        }
        let mut with_br_if = labels.br_ifs.get(l).cloned().unwrap_or_default();
        with_br_if.sort_unstable();
        with_br_if.dedup();
        for seq in with_br_if {
            let instrs = f.block(seq).instrs.iter().enumerate();
            exits.extend(
                instrs
                    .filter(|(_, (i, _))| matches!(i, Instr::BrIf(b) if b.block == *l))
                    .map(|(at, _)| Exit {
                        seq,
                        at,
                        conditional: true,
                    }),
            );
        }
        if falls_through(f, *l) {
            exits.push(Exit {
                seq: *l,
                at: f.block(*l).instrs.len(),
                conditional: false,
            });
        }
    }
    Some(exits)
}

/// Add the locals that `i` and the code in it mention to `seen`. Returns
/// whether a write may move from before `i` to after it as far as control flow
/// goes: when `i` is done, control goes on to the next instruction or leaves
/// the function.
fn passes_through(
    f: &LocalFunction,
    i: &Instr,
    has_try: bool,
    seen: &mut HashSet<LocalId>,
    reach: &mut usize,
) -> bool {
    // A handler in this function may read what was written before the call.
    let throws = |i: &Instr| {
        has_try
            && matches!(
                i,
                Instr::Call(_)
                    | Instr::CallIndirect(_)
                    | Instr::CallRef(_)
                    | Instr::Throw(_)
                    | Instr::ThrowRef(_)
            )
    };
    let mut targets = branch_targets(i);
    let mut inside: HashSet<InstrSeqId> = HashSet::default();
    if throws(i) {
        return false;
    }
    seen.extend(local_of(i));
    let mut stack = children(i);
    while let Some(s) = stack.pop() {
        inside.insert(s);
        for (i, _) in &f.block(s).instrs {
            if *reach == 0 || throws(i) {
                return false;
            }
            *reach -= 1;
            seen.extend(local_of(i));
            targets.extend(branch_targets(i));
            stack.extend(children(i));
        }
    }
    targets.iter().all(|t| inside.contains(t))
}

/// The writes whose value could wait on the stack until `exit`, nearest first:
/// the local, and the index of its `local.set` in the exit's sequence.
fn waiting_writes(
    m: &Module,
    f: &LocalFunction,
    labels: &Labels,
    loops: &HashSet<InstrSeqId>,
    exit: Exit,
) -> Vec<(LocalId, usize)> {
    let instrs = &f.block(exit.seq).instrs;
    let mut out = Vec::new();
    let mut seen = HashSet::default();
    let mut reach = REACH;
    // What the instructions from `k` to the exit pop from below, and how many
    // more values they push than pop. A `br_if` has its condition on top.
    let (mut need, mut net) = (0isize, 0isize);
    let on_top = isize::from(exit.conditional);
    for k in (0..exit.at).rev() {
        let i = &instrs[k].0;
        if let Instr::LocalSet(x) = i
            && need == 0
            && net == on_top
            && !seen.contains(&x.local)
        {
            out.push((x.local, k));
        }
        let Some((pop, push)) = effect_with_br_if(m, f, loops, i) else {
            break;
        };
        let (pop, push) = (pop as isize, push as isize);
        need = pop + (need - push).max(0);
        net += push - pop;
        if reach == 0 || !passes_through(f, i, labels.has_try, &mut seen, &mut reach) {
            break;
        }
        reach -= 1;
    }
    out
}

/// The local to return from `label`, and for each exit its `local.set`.
fn plan(
    m: &Module,
    f: &LocalFunction,
    labels: &Labels,
    loops: &HashSet<InstrSeqId>,
    label: &Label,
) -> Option<(LocalId, Vec<(Exit, usize)>)> {
    let exits = exits(f, labels, label)?;
    // Best is the local that is read right behind the block.
    let read = match f.block(label.parent).instrs.get(label.at + 1) {
        Some((Instr::LocalGet(g), _)) => Some(g.local),
        _ => None,
    };
    // A `br_if` keeps its write, so only the other exits save one, and the
    // write behind the block costs one unless it meets a read.
    let saved = exits.iter().filter(|e| !e.conditional).count();
    if saved < 2 && (saved == 0 || read.is_none()) {
        return None;
    }
    let mut writes: Vec<Vec<(LocalId, usize)>> = Vec::new();
    let mut common: Vec<LocalId> = Vec::new();
    for (n, &exit) in exits.iter().enumerate() {
        let found = waiting_writes(m, f, labels, loops, exit);
        if n == 0 {
            common = found.iter().map(|w| w.0).collect();
            // A reference type can take more bytes than no type.
            common.retain(|&l| !matches!(m.locals.get(l).ty(), ValType::Ref(_)));
        } else {
            common.retain(|l| found.iter().any(|w| w.0 == *l));
        }
        if common.is_empty() {
            return None;
        }
        writes.push(found);
    }
    let local = match read {
        Some(l) if common.contains(&l) => l,
        _ if saved < 2 => return None,
        _ => common[0],
    };
    let write = |found: &Vec<(LocalId, usize)>| found.iter().find(|w| w.0 == local).unwrap().1;
    let mut moves: Vec<(Exit, usize)> = exits
        .into_iter()
        .zip(&writes)
        .map(|(exit, found)| (exit, write(found)))
        .collect();
    // Later ones first, so that the indices of the others stay right.
    moves.sort_by_key(|&(exit, k)| (exit.seq, std::cmp::Reverse(k)));
    Some((local, moves))
}

/// Give a result to every block and `if` that can have one. Returns whether
/// there were any.
pub(crate) fn function(m: &Module, f: &mut LocalFunction, stats: &mut Stats) -> bool {
    let Some(mut labels) = Labels::of(f) else {
        return false;
    };
    let loops = crate::stack::loops(f);
    let mut changed = false;
    // Inner labels first and later siblings first, so that every edit is
    // behind the `at` of the labels still to come.
    for label in std::mem::take(&mut labels.labels).into_iter().rev() {
        if label.kind == Kind::Loop || f.block(label.seqs[0]).ty != InstrSeqType::Simple(None) {
            continue;
        }
        let Some((local, moves)) = plan(m, f, &labels, &loops, &label) else {
            continue;
        };
        let set = || (LocalSet { local }.into(), InstrLocId::default());
        stats.blocks += 1;
        stats.writes += moves.len();
        for (exit, k) in moves {
            let instrs = &mut f.block_mut(exit.seq).instrs;
            if exit.conditional {
                instrs.insert(exit.at + 1, set());
            }
            instrs.remove(k);
        }
        let ty = InstrSeqType::Simple(Some(m.locals.get(local).ty()));
        for &l in &label.seqs {
            f.block_mut(l).ty = ty;
        }
        f.block_mut(label.parent).instrs.insert(label.at + 1, set());
        changed = true;
    }
    changed
}

pub fn run(m: &mut Module) -> Stats {
    let mut stats = Stats::default();
    for (_, s) in crate::util::par_take(m, |m, _, f| {
        let mut stats = Stats::default();
        function(m, f, &mut stats);
        stats
    }) {
        stats += s;
    }
    stats
}

#[cfg(test)]
mod tests {
    use crate::test_util::{flat, run};

    const PRELUDE: &str = "(memory 1) (tag $e)
        (func $g (param i32)) (func $v (result i32) i32.const 7)";

    /// `$f` has two parameters and one more local, 2.
    fn check(body: &str, want: &str) {
        let wat =
            format!("(module {PRELUDE} (func $f (param i32 i32) (result i32) (local i32) {body}))");
        let got = run(&wat, |m| {
            super::run(m);
        });
        assert_eq!(got, flat(&format!("(local i32) {want}")));
    }

    fn unchanged(body: &str) {
        check(body, body);
    }

    #[test]
    fn the_arms_of_an_if_return_their_value() {
        check(
            "local.get 0
             if  call $v  local.set 2  else  i32.const 5  local.set 2  end
             local.get 2",
            "local.get 0
             if (result i32)  call $v  else  i32.const 5  end
             local.set 2
             local.get 2",
        );
    }

    #[test]
    fn a_value_waits_under_the_code_after_its_write() {
        check(
            "block
               local.get 0
               if  call $v  local.set 2  i32.const 1  call $g  br 1  end
               i32.const 5  local.set 2
               local.get 1  if  i32.const 2  call $g  end
             end
             local.get 2",
            "block (result i32)
               local.get 0
               if  call $v  i32.const 1  call $g  br 1  end
               i32.const 5
               local.get 1  if  i32.const 2  call $g  end
             end
             local.set 2
             local.get 2",
        );
    }

    #[test]
    fn a_br_if_keeps_its_write_for_when_it_does_not_branch() {
        check(
            "block
               call $v  local.set 2
               local.get 0  br_if 0
               local.get 2  call $g
               i32.const 5  local.set 2
             end
             local.get 2",
            "block (result i32)
               call $v
               local.get 0  br_if 0
               local.set 2
               local.get 2  call $g
               i32.const 5
             end
             local.set 2
             local.get 2",
        );
    }

    /// The write must not move past a branch to somewhere that still reads the
    /// local. An earlier version of this pass did that; most real programs
    /// broke, and no fuzz case did.
    #[test]
    fn a_write_does_not_move_past_a_way_out() {
        unchanged(
            "block
               block
                 local.get 0
                 if  call $v  local.set 2  local.get 1  br_if 2  br 1  end
                 i32.const 5  local.set 2
               end
               local.get 2  call $g
             end
             local.get 2",
        );
        // The same with the branch inside another block.
        unchanged(
            "block
               block
                 local.get 0
                 if
                   call $v  local.set 2
                   local.get 1  if  i32.const 1  call $g  br 3  end
                   br 1
                 end
                 i32.const 5  local.set 2
               end
               local.get 2  call $g
             end
             local.get 2",
        );
    }

    #[test]
    fn a_write_does_not_move_past_a_call_that_a_handler_may_follow() {
        unchanged(
            "block
               try_table (catch_all 0 (;@1;))
                 local.get 0
                 if    call $v  local.set 2  i32.const 1  call $g
                 else  i32.const 5  local.set 2  i32.const 2  call $g
                 end
                 local.get 2  call $g
               end
             end
             local.get 2",
        );
    }

    #[test]
    fn a_write_does_not_move_past_a_read() {
        unchanged(
            "local.get 0
             if    call $v  local.set 2  local.get 2  call $g
             else  i32.const 5  local.set 2
             end
             local.get 2",
        );
    }

    #[test]
    fn every_exit_needs_a_write() {
        unchanged(
            "block
               local.get 0  if  i32.const 1  call $g  br 1  end
               i32.const 5  local.set 2
             end
             local.get 2",
        );
    }
}
