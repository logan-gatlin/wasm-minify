// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Sharing the code that paths have in common before they meet (the part of
//! binaryen's `code-folding` that `fold-tails` does not cover).
//!
//! The arms of a `match` often end alike: they store a result, bump a counter
//! or call the same destructor, and then branch to the same place. When every
//! way out of a block or `if` ends in the same code, one copy of it moves
//! behind the block:
//!
//! ```text
//! block $b                       block $b
//!   … <tail>  br $b                …  br $b
//!   … <tail>                →      …
//! end                            end
//!                                <tail>
//! ```
//!
//! When only some of them do, those leave through a new inner block:
//!
//! ```text
//! block $b                       block $b
//!   … <tail>  br $b                block $inner
//!   … <tail>  br $b         →        …  br $inner
//!   … br $b                          …  br $inner
//!   …                                …  br $b
//! end                                …  br $b
//!                                  end
//!                                  <tail>
//!                                end
//! ```
//!
//! Branches back to the start of a loop can be shared the same way, with the
//! one copy at the end of the loop's body.
//!
//! A tail is straight-line code that only uses values it pushes itself, and
//! leaves exactly the values the label takes.

use crate::labels::{Kind, Label, Labels, falls_through};
use crate::passes::branches::children;
use crate::passes::inline::branch_targets;
use crate::passes::tails::terminates;
use crate::size;
use crate::stack::effect;
use crate::util::{HashSet, Key, leb_len};
use walrus::ir::*;
use walrus::{LocalFunction, Module, ValType};

#[derive(Default, Debug)]
pub struct Stats {
    pub tails: usize,
    pub sites: usize,
}

crate::sum_stats!(Stats: tails, sites);

/// A place from which control goes to a label.
#[derive(Clone, Copy)]
struct Exit {
    seq: InstrSeqId,
    /// The index of the `br`, or the length of a sequence that falls through.
    end: usize,
    falls_through: bool,
}

/// A tail that some of a label's exits share.
struct Shared {
    exits: Vec<usize>,
    len: usize,
    gain: i64,
    /// Every way to the label ends in this tail.
    whole: bool,
}

/// The largest branch depth that takes one byte.
const SHORT_DEPTH: usize = 127;

/// The exits to `label` that code can move out of, and whether that is all of
/// them.
fn exits(f: &LocalFunction, labels: &Labels, label: &Label) -> (Vec<Exit>, bool) {
    let mut exits = Vec::new();
    let mut all = !label
        .seqs
        .iter()
        .any(|l| labels.pinned.contains(l) || labels.br_ifs.contains_key(l));
    for l in &label.seqs {
        for &seq in labels.brs.get(l).into_iter().flatten() {
            // What code in a `try_table` throws may be caught there.
            if labels.places[&seq].tries == labels.places[l].tries {
                exits.push(Exit {
                    seq,
                    end: f.block(seq).instrs.len() - 1,
                    falls_through: false,
                });
            } else {
                all = false;
            }
        }
        if label.kind != Kind::Loop && falls_through(f, *l) {
            exits.push(Exit {
                seq: *l,
                end: f.block(*l).instrs.len(),
                falls_through: true,
            });
        }
    }
    (exits, all)
}

/// How many branches take a byte more when a block is put around the code in
/// `body`: those that leave it, or go to its own label, over exactly
/// [`SHORT_DEPTH`] labels.
fn lengthened(f: &LocalFunction, labels: &Labels, body: InstrSeqId) -> usize {
    if labels.depth < SHORT_DEPTH {
        return 0;
    }
    let mut n = 0;
    let mut inside = HashSet::default();
    let mut stack = vec![(body, labels.places[&body].depth)];
    while let Some((s, depth)) = stack.pop() {
        for (i, _) in &f.block(s).instrs {
            n += branch_targets(i)
                .iter()
                .filter(|t| !inside.contains(*t))
                .filter(|t| depth - labels.places[*t].depth == SHORT_DEPTH)
                .count();
            for c in children(i) {
                inside.insert(c);
                stack.push((c, depth + 1));
            }
        }
    }
    n
}

/// Whether `i` can be part of a tail.
fn movable(m: &Module, f: &LocalFunction, i: &Instr) -> bool {
    match i {
        // A non-nullable local has to be written in a block that encloses
        // its reads, and the tail moves out of the ones it is in.
        Instr::LocalGet(g) => {
            !matches!(m.locals.get(g.local).ty(), ValType::Ref(r) if !r.nullable)
                || f.args.contains(&g.local)
        }
        // Conditional branches are not straight-line code; the label may not
        // even be in scope behind the block.
        Instr::BrIf(_)
        | Instr::BrOnNull(_)
        | Instr::BrOnNonNull(_)
        | Instr::BrOnCast(_)
        | Instr::BrOnCastFail(_) => false,
        _ => children(i).is_empty() && !terminates(i),
    }
}

/// The most profitable tail that two or more of `exits` share. `arity` is the
/// number of values the label takes, `all` whether `exits` are all of the ways
/// to it.
fn best_tail(
    m: &Module,
    f: &LocalFunction,
    label: &Label,
    exits: &[Exit],
    all: bool,
    arity: isize,
    call_leb: usize,
) -> Option<Shared> {
    /// Exits whose last `len` instructions before the end are the same.
    struct Group {
        exits: Vec<usize>,
        len: usize,
        /// What the instructions pop from below, and how many more values
        /// they push than pop.
        need: isize,
        net: isize,
        bytes: usize,
    }
    let mut best: Option<Shared> = None;
    let mut groups = vec![Group {
        exits: (0..exits.len()).collect(),
        len: 0,
        need: 0,
        net: 0,
        bytes: 0,
    }];
    while let Some(g) = groups.pop() {
        // Split the group by the instruction before.
        let mut keys: Vec<(Key, usize)> = g
            .exits
            .iter()
            .filter_map(|&e| {
                let k = exits[e].end.checked_sub(g.len + 1)?;
                let i = &f.block(exits[e].seq).instrs[k].0;
                movable(m, f, i).then(|| (Key::of(i), e))
            })
            .collect();
        keys.sort();
        for same in keys.chunk_by(|a, b| a.0 == b.0).filter(|s| s.len() > 1) {
            let Exit { seq, end, .. } = exits[same[0].1];
            let i = &f.block(seq).instrs[end - g.len - 1].0;
            let Some((pop, push)) = effect(m, f, i) else {
                continue;
            };
            let (pop, push) = (pop as isize, push as isize);
            let group = Group {
                exits: same.iter().map(|s| s.1).collect(),
                len: g.len + 1,
                need: pop + (g.need - push).max(0),
                net: g.net + push - pop,
                bytes: g.bytes + size::instr(f, i, call_leb),
            };
            if group.need == 0 && group.net == arity {
                let whole = all && label.kind != Kind::Loop && same.len() == exits.len();
                let saved = (same.len() as i64 - 1) * group.bytes as i64;
                // The inner block, and a `br` around the tail for a body that
                // falls through without it, or back to the start of the loop.
                let skips = label.kind == Kind::Loop
                    || (0..exits.len())
                        .any(|e| exits[e].falls_through && !group.exits.contains(&e));
                let cost = if whole { 0 } else { 3 + 2 * i64::from(skips) };
                // An `if` would need the block around it, which costs more
                // than it can save on two arms.
                let possible = whole || label.kind != Kind::If;
                let gain = saved - cost;
                if possible
                    && gain > 0
                    && best
                        .as_ref()
                        .is_none_or(|b| (gain, whole) > (b.gain, b.whole))
                {
                    best = Some(Shared {
                        exits: group.exits.clone(),
                        len: group.len,
                        gain,
                        whole,
                    });
                }
            }
            groups.push(group);
        }
    }
    best
}

/// Fold at most one tail per label. Returns whether it did any.
fn fold(m: &Module, f: &mut LocalFunction, stats: &mut Stats, call_leb: usize) -> bool {
    let Some(mut labels) = Labels::of(f) else {
        return false;
    };
    let mut changed = false;
    // Inner labels first and later siblings first, so that every edit is
    // behind the `at` of the labels still to come.
    for label in std::mem::take(&mut labels.labels).into_iter().rev() {
        let body = label.seqs[0];
        let arity = match f.block(body).ty {
            InstrSeqType::Simple(None) => 0,
            InstrSeqType::Simple(Some(_)) => 1,
            InstrSeqType::MultiValue(_) => continue,
        };
        // The way out of a loop's end would run into the shared tail.
        if label.kind == Kind::Loop && (arity != 0 || falls_through(f, body)) {
            continue;
        }
        let (exits, all) = exits(f, &labels, &label);
        if exits.len() < 2 {
            continue;
        }
        let Some(shared) = best_tail(m, f, &label, &exits, all, arity, call_leb) else {
            continue;
        };
        if !shared.whole && lengthened(f, &labels, body) as i64 >= shared.gain {
            continue;
        }
        let loc = InstrLocId::default();
        let mut tail = Vec::new();
        for &e in &shared.exits {
            let Exit { seq, end, .. } = exits[e];
            tail = f
                .block_mut(seq)
                .instrs
                .drain(end - shared.len..end)
                .collect();
        }
        if shared.whole {
            for &l in &label.seqs {
                f.block_mut(l).ty = InstrSeqType::Simple(None);
            }
            let after = label.at + 1;
            f.block_mut(label.parent).instrs.splice(after..after, tail);
        } else {
            let inner = f
                .builder_mut()
                .dangling_instr_seq(InstrSeqType::Simple(None))
                .id();
            let mut tail_follows = false;
            for &e in &shared.exits {
                if exits[e].falls_through {
                    tail_follows = true;
                } else {
                    let instrs = &mut f.block_mut(exits[e].seq).instrs;
                    instrs.last_mut().unwrap().0 = Br { block: inner }.into();
                }
            }
            if !tail_follows && falls_through(f, body) {
                f.block_mut(body)
                    .instrs
                    .push((Br { block: body }.into(), loc));
            }
            let mut instrs = vec![(Block { seq: inner }.into(), loc)];
            instrs.extend(tail);
            if label.kind == Kind::Loop {
                instrs.push((Br { block: body }.into(), loc));
            }
            let old = std::mem::replace(&mut f.block_mut(body).instrs, instrs);
            // An outer label may have the body among its exits.
            if let Some((Instr::Br(b), _)) = old.last()
                && let Some(from) = labels.brs.get_mut(&b.block)
            {
                from.iter_mut().filter(|s| **s == body).for_each(|s| {
                    *s = inner;
                });
            }
            f.block_mut(inner).instrs = old;
            // One deeper by now, but no label that is still to come is
            // inside, and only those are looked up by depth.
            labels.places.insert(inner, labels.places[&body]);
            labels.depth += 1;
        }
        stats.tails += 1;
        stats.sites += shared.exits.len();
        changed = true;
    }
    changed
}

pub fn run(m: &mut Module) -> Stats {
    let mut stats = Stats::default();
    let call_leb = leb_len(m.funcs.iter().count() as u64);
    for (_, s) in crate::util::par_take(m, |m, _, f| {
        let mut stats = Stats::default();
        // Folding one tail can bring two others together. It also leaves
        // blocks without branches to them, `if`s with nothing but a branch in
        // them, and the like; cleaning those up can do the same.
        for _ in 0..6 {
            if !fold(m, f, &mut stats, call_leb) {
                break;
            }
            super::branches::simplify(m, f);
        }
        stats
    }) {
        stats += s;
    }
    stats
}

#[cfg(test)]
mod tests {
    use crate::test_util::{flat, run};

    const PRELUDE: &str = "(memory 1) (tag $e) (type $s (struct))
        (func $g (param i32)) (func $h (param (ref $s)))";
    /// Three ways this code can end up in a function are enough to share it.
    const TAIL: &str = "i32.const 1000  i32.const 2000  i32.store";

    fn check(locals: &str, body: &str, want: &str) {
        let wat = format!("(module {PRELUDE} (func $f (param i32 i32) {locals} {body}))");
        let got = run(&wat, |m| {
            super::run(m);
        });
        assert_eq!(got, flat(&format!("{locals} {want}")));
    }

    #[test]
    fn moves_a_tail_behind_a_block_when_every_exit_has_it() {
        check(
            "",
            &format!(
                "block
                   local.get 0  if  i32.const 1  call $g  {TAIL}  br 1  end
                   i32.const 2  call $g  {TAIL}
                 end
                 i32.const 3  call $g"
            ),
            &format!(
                "local.get 0  if  i32.const 1  call $g  else  i32.const 2  call $g  end
                 {TAIL}
                 i32.const 3  call $g"
            ),
        );
    }

    #[test]
    fn moves_a_tail_with_the_value_of_the_block() {
        check(
            "",
            "local.get 1
             if (result i32)  i32.const 1  call $g  local.get 0  i32.const 1000  i32.add
             else             i32.const 2  call $g  local.get 0  i32.const 1000  i32.add
             end
             call $g",
            "local.get 1
             if  i32.const 1  call $g  else  i32.const 2  call $g  end
             local.get 0  i32.const 1000  i32.add
             call $g",
        );
    }

    #[test]
    fn some_exits_share_an_inner_block() {
        // The `br_if` leaves without the tail.
        check(
            "",
            &format!(
                "block
                   local.get 1  br_if 0
                   local.get 0  if  i32.const 1  call $g  {TAIL}  br 1  end
                   i32.const 2  call $g  {TAIL}
                 end
                 i32.const 3  call $g"
            ),
            &format!(
                "local.get 1  i32.eqz
                 if
                   local.get 0  if  i32.const 1  call $g  else  i32.const 2  call $g  end
                   {TAIL}
                 end
                 i32.const 3  call $g"
            ),
        );
    }

    #[test]
    fn shares_the_code_before_continuing_a_loop() {
        check(
            "",
            &format!(
                "loop
                   local.get 0  if  i32.const 1  call $g  {TAIL}  br 1  end
                   local.get 1  if  i32.const 2  call $g  {TAIL}  br 1  end
                   return
                 end"
            ),
            &format!(
                "loop
                   block
                     local.get 0
                     if  i32.const 1  call $g
                     else
                       local.get 1  if  i32.const 2  call $g  br 2  end
                       return
                     end
                   end
                   {TAIL}
                   br 0
                 end"
            ),
        );
    }

    /// Bodies the pass has no business changing.
    fn unchanged(locals: &str, body: &str) {
        check(locals, body, body);
    }

    #[test]
    fn a_tail_does_not_leave_a_try() {
        // What the calls throw is caught on one path only.
        unchanged(
            "",
            // `(;@2;)` is how the text names the label.
            "block
               block
                 local.get 0
                 if
                   try_table (catch_all 1 (;@2;))
                     i32.const 1000  call $g  i32.const 2000  call $g  br 3
                   end
                 end
                 i32.const 1000  call $g  i32.const 2000  call $g  br 1
               end
               i32.const 5  call $g
             end
             i32.const 3  call $g",
        );
    }

    #[test]
    fn a_tail_does_not_read_a_non_nullable_local_written_inside() {
        unchanged(
            "(local (ref $s))",
            "local.get 0
             if    struct.new $s  local.set 2  local.get 2  call $h  local.get 2  call $h
             else  struct.new $s  local.set 2  local.get 2  call $h  local.get 2  call $h
             end",
        );
    }

    #[test]
    fn a_tail_does_not_take_values_from_before_it() {
        unchanged(
            "",
            "local.get 0
             if    i32.const 1000  i32.const 1  i32.store
             else  i32.const 2000  i32.const 1  i32.store
             end",
        );
    }

    #[test]
    fn different_nans_stay_apart() {
        unchanged(
            "",
            "local.get 0
             if    i32.const 0  f64.const nan:0x8  f64.store
             else  i32.const 0  f64.const nan:0x9  f64.store
             end",
        );
    }
}
