// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Removing parameters and results that carry nothing (binaryen's
//! `dead-argument-elimination`).
//!
//! When every call of a function is known, its signature can change:
//! - a parameter the function never reads goes, along with its arguments;
//! - so does one that is the same constant at every call, which the function
//!   then uses itself;
//! - a result that every call drops goes as well.
//!
//! LLVM does this within a crate, or within a program when it is built with
//! LTO. Without LTO much of it is left, as is what `merge-similar` and
//! `inline` bring up.

use crate::passes::inline::{branch_targets, children};
use crate::size::sleb_len;
use crate::stack::effect;
use crate::util::{HashMap, HashSet, Key, module_refs, par_map};
use rayon::prelude::*;
use walrus::ir::*;
use walrus::{
    FunctionBuilder, FunctionId, FunctionKind, InstrLocId, LocalFunction, LocalId, Module,
};

#[derive(Default, Debug)]
pub struct Stats {
    pub unused_params: usize,
    pub constant_params: usize,
    pub results: usize,
    pub rounds: usize,
}

type Instrs = Vec<(Instr, InstrLocId)>;

/// Removing a parameter can leave one of the caller's unused.
const MAX_ROUNDS: usize = 10;

#[derive(Clone, Copy)]
enum Arg {
    Const(Value),
    /// The function calls itself with its own parameter in the same place.
    Itself,
    Other,
}

#[derive(Clone, Copy)]
struct Passed {
    arg: Arg,
    /// The index behind the instruction that pushes it.
    end: usize,
    /// How many bytes not passing it saves.
    bytes: i64,
}

struct Call {
    callee: FunctionId,
    seq: InstrSeqId,
    at: usize,
    /// `None` when they could not be told apart.
    args: Option<Vec<Passed>>,
    dropped: bool,
}

/// What one function does with its parameters and with other functions.
struct Facts {
    /// Within a sequence, in order.
    calls: Vec<Call>,
    /// Functions it uses other than by a plain call.
    pinned: Vec<FunctionId>,
    /// `local.get`s of each parameter.
    reads: Vec<usize>,
    written: Vec<bool>,
    /// Its result type cannot change: it leaves in another way than by
    /// falling through, `return` or a plain `br`.
    fixed_results: bool,
}

/// What to remove from a function.
struct Plan {
    /// Each parameter to remove, in order, and the constant it always is.
    params: Vec<(usize, Option<Value>)>,
    result: bool,
}

/// Where each of the `n` arguments of the call at `at` ends.
fn arg_ends(
    m: &Module,
    f: &LocalFunction,
    instrs: &Instrs,
    at: usize,
    n: usize,
) -> Option<Vec<usize>> {
    let mut ends = vec![0; n];
    let mut i = at;
    for end in ends.iter_mut().rev() {
        *end = i;
        let mut need = 1usize;
        while need > 0 {
            i = i.checked_sub(1)?;
            let (pops, pushes) = effect(m, f, &instrs[i].0)?;
            need = need.checked_sub(pushes)? + pops;
        }
    }
    Some(ends)
}

impl Facts {
    fn of(m: &Module, id: FunctionId, f: &LocalFunction) -> Facts {
        let index: HashMap<LocalId, usize> =
            f.args.iter().enumerate().map(|(k, &a)| (a, k)).collect();
        let mut facts = Facts {
            calls: Vec::new(),
            pinned: Vec::new(),
            reads: vec![0; f.args.len()],
            written: vec![false; f.args.len()],
            fixed_results: false,
        };
        let entry = f.entry_block();
        let mut stack = vec![entry];
        while let Some(seq) = stack.pop() {
            let instrs = &f.block(seq).instrs;
            for (at, (i, _)) in instrs.iter().enumerate() {
                match i {
                    Instr::LocalGet(g) => {
                        if let Some(&k) = index.get(&g.local) {
                            facts.reads[k] += 1;
                        }
                    }
                    Instr::LocalSet(LocalSet { local }) | Instr::LocalTee(LocalTee { local }) => {
                        if let Some(&k) = index.get(local) {
                            facts.written[k] = true;
                        }
                    }
                    Instr::RefFunc(r) => facts.pinned.push(r.func),
                    Instr::ReturnCall(c) => {
                        facts.pinned.push(c.func);
                        facts.fixed_results = true;
                    }
                    Instr::ReturnCallIndirect(_) | Instr::ReturnCallRef(_) => {
                        facts.fixed_results = true;
                    }
                    Instr::Br(_) => {}
                    Instr::Call(c) => {
                        let params = m.types.get(m.funcs.get(c.func).ty()).params().len();
                        let passed = |(k, end): (usize, usize)| {
                            let arg = match &instrs[end - 1].0 {
                                Instr::Const(c) => Arg::Const(c.value),
                                Instr::LocalGet(g) if c.func == id && g.local == f.args[k] => {
                                    Arg::Itself
                                }
                                _ => Arg::Other,
                            };
                            let (start, drops) = unneeded(instrs, end);
                            let bytes = (instrs[start..end].iter())
                                .map(|(i, _)| own_bytes(i))
                                .sum::<i64>()
                                - drops as i64;
                            Passed { arg, end, bytes }
                        };
                        let next = instrs.get(at + 1).map(|(i, _)| i);
                        facts.calls.push(Call {
                            callee: c.func,
                            seq,
                            at,
                            args: arg_ends(m, f, instrs, at, params)
                                .map(|ends| ends.into_iter().enumerate().map(passed).collect()),
                            dropped: matches!(next, Some(Instr::Drop(_))),
                        });
                    }
                    _ => {
                        facts.fixed_results |= branch_targets(i).contains(&entry);
                        stack.extend(children(i));
                    }
                }
            }
        }
        facts
    }
}

fn const_bytes(v: Value) -> i64 {
    1 + match v {
        Value::I32(v) => sleb_len(v.into()) as i64,
        Value::I64(v) => sleb_len(v) as i64,
        Value::F32(_) => 4,
        Value::F64(_) => 8,
        Value::V128(_) => 17,
    }
}

/// The size of an instruction that [`unneeded`] removes, about.
fn own_bytes(i: &Instr) -> i64 {
    match i {
        Instr::Const(c) => const_bytes(c.value),
        Instr::Unop(_) | Instr::Binop(_) => 1,
        _ => 2,
    }
}

/// The constant that `args`, one parameter's at every call, all are.
fn constant(args: &[Arg], written: bool) -> Option<Value> {
    let mut out: Option<Value> = None;
    for a in args {
        match (*a, out) {
            // Still the constant, unless the function changes it.
            (Arg::Itself, _) if !written => {}
            (Arg::Const(v), None) => out = Some(v),
            (Arg::Const(v), Some(w)) if key(v) == key(w) => {}
            _ => return None,
        }
    }
    out
}

fn key(value: Value) -> Key {
    Key::of(&Const { value }.into())
}

/// What to remove from `id`, given its calls, if that makes the module
/// smaller.
fn plan(m: &Module, id: FunctionId, facts: &Facts, calls: &[&Call]) -> Option<Plan> {
    let ty = m.types.get(m.funcs.get(id).ty());
    let mut gain = 0;
    let mut params = Vec::new();
    let known: Option<Vec<_>> = calls.iter().map(|c| c.args.as_ref()).collect();
    for k in 0..if known.is_some() {
        ty.params().len()
    } else {
        0
    } {
        let args: Vec<Arg> = known.iter().flatten().map(|a| a[k].arg).collect();
        let to_itself = args.iter().filter(|a| matches!(a, Arg::Itself)).count();
        let reads = facts.reads[k] - to_itself;
        let value = constant(&args, facts.written[k]);
        let cost = match value {
            _ if reads == 0 => 0,
            // Set it at the start, or repeat it. `const-hoist` does the
            // former later if that is shorter.
            Some(v) if facts.written[k] => const_bytes(v) + 2,
            Some(v) => (reads as i64 * (const_bytes(v) - 2)).min(const_bytes(v) + 2),
            None => continue,
        };
        let saved: i64 = known.iter().flatten().map(|a| a[k].bytes).sum();
        if saved > cost {
            gain += saved - cost;
            params.push((k, value.filter(|_| reads > 0)));
        }
    }
    let result = ty.results().len() == 1 && !facts.fixed_results && calls.iter().all(|c| c.dropped);
    if result {
        // The drops, less one in the function.
        gain += calls.len() as i64 - 1;
    }
    if params.is_empty() && !result {
        return None;
    }
    // It may need a type of its own.
    let kept: Vec<_> = (ty.params().iter().enumerate())
        .filter(|(k, _)| params.iter().all(|p| p.0 != *k))
        .map(|(_, &t)| t)
        .collect();
    let results = if result { &[][..] } else { ty.results() };
    if m.types.find(&kept, results).is_none() {
        gain -= (3 + kept.len() + results.len()) as i64;
    }
    (gain >= 0).then_some(Plan { params, result })
}

/// The instructions before `at` that need not run when the value on top of the
/// stack there is dropped: where they start, and how many values the code
/// before them leaves to drop.
fn unneeded(instrs: &Instrs, at: usize) -> (usize, usize) {
    let mut start = at;
    let mut values = 1;
    while values > 0 && start > 0 {
        values += match &instrs[start - 1].0 {
            Instr::LocalGet(_)
            | Instr::GlobalGet(_)
            | Instr::Const(_)
            | Instr::RefNull(_)
            | Instr::RefFunc(_) => 0,
            Instr::Unop(u) if !unop_traps(u.op) => 1,
            Instr::Binop(b) if !binop_traps(b.op) => 2,
            _ => break,
        };
        values -= 1;
        start -= 1;
    }
    (start, values)
}

/// Drop the value that is on top of the stack at `at`, if possible by not
/// computing it.
fn drop_value(instrs: &mut Instrs, at: usize) {
    let (start, values) = unneeded(instrs, at);
    let drops = (0..values).map(|_| (Drop {}.into(), InstrLocId::default()));
    instrs.splice(start..at, drops);
}

fn unop_traps(op: UnaryOp) -> bool {
    use UnaryOp::*;
    matches!(
        op,
        I32TruncSF32
            | I32TruncUF32
            | I32TruncSF64
            | I32TruncUF64
            | I64TruncSF32
            | I64TruncUF32
            | I64TruncSF64
            | I64TruncUF64
    )
}

fn binop_traps(op: BinaryOp) -> bool {
    use BinaryOp::*;
    matches!(
        op,
        I32DivS | I32DivU | I32RemS | I32RemU | I64DivS | I64DivU | I64RemS | I64RemU
    )
}

/// Every sequence of the function.
fn sequences(f: &LocalFunction) -> Vec<InstrSeqId> {
    let mut out = vec![f.entry_block()];
    let mut next = 0;
    while next < out.len() {
        let kids: Vec<_> = (f.block(out[next]).instrs.iter())
            .flat_map(|(i, _)| children(i))
            .collect();
        out.extend(kids);
        next += 1;
    }
    out
}

/// Take what `plans` remove out of the calls that `f` makes.
fn edit_calls(f: &mut LocalFunction, calls: &[Call], plans: &HashMap<FunctionId, Plan>) {
    enum Edit {
        DropValue,
        RemoveDrop,
    }
    let mut edits: HashMap<InstrSeqId, Vec<(usize, Edit)>> = HashMap::default();
    for c in calls {
        let Some(plan) = plans.get(&c.callee) else {
            continue;
        };
        let edits = edits.entry(c.seq).or_default();
        if plan.result {
            edits.push((c.at + 1, Edit::RemoveDrop));
        }
        for &(k, _) in &plan.params {
            // `plan` only picks parameters when it knows the arguments.
            edits.push((c.args.as_ref().unwrap()[k].end, Edit::DropValue));
        }
    }
    for (seq, mut edits) in edits {
        // Last to first, so that the other positions stay right. Not call by
        // call: a call can be among the arguments of another, behind an
        // argument that goes.
        edits.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
        let instrs = &mut f.block_mut(seq).instrs;
        for (at, edit) in edits {
            match edit {
                Edit::DropValue => drop_value(instrs, at),
                Edit::RemoveDrop => {
                    instrs.remove(at);
                }
            }
        }
    }
}

/// Make the body of `f` fit its new signature.
fn edit_body(f: &mut LocalFunction, facts: &Facts, plan: &Plan) {
    let entry = f.entry_block();
    let seqs = sequences(f);
    let mut repeat: HashMap<LocalId, Value> = HashMap::default();
    let mut set: Instrs = Vec::new();
    for &(k, value) in &plan.params {
        let local = f.args[k];
        match value {
            Some(value) if facts.written[k] => {
                set.push((Const { value }.into(), InstrLocId::default()));
                set.push((LocalSet { local }.into(), InstrLocId::default()));
            }
            Some(value) => {
                repeat.insert(local, value);
            }
            None => {}
        }
    }
    for seq in seqs {
        let instrs = &mut f.block_mut(seq).instrs;
        for (i, _) in instrs.iter_mut() {
            if let Instr::LocalGet(g) = i
                && let Some(&value) = repeat.get(&g.local)
            {
                *i = Const { value }.into();
            }
        }
        if plan.result {
            let leaves = |i: &Instr| match i {
                Instr::Return(_) => true,
                Instr::Br(b) => b.block == entry,
                _ => false,
            };
            if seq == entry
                && !instrs
                    .last()
                    .is_some_and(|(i, _)| crate::passes::tails::terminates(i))
            {
                let end = instrs.len();
                drop_value(instrs, end);
            }
            // `drop_value` moves none of the earlier ones.
            let exits: Vec<usize> = (instrs.iter().enumerate())
                .filter(|(_, (i, _))| leaves(i))
                .map(|(at, _)| at)
                .collect();
            for at in exits.into_iter().rev() {
                drop_value(instrs, at);
            }
        }
    }
    f.block_mut(entry).instrs.splice(0..0, set);
}

/// Replace the ids of the sequences that `i` contains or branches to.
fn remap(i: &mut Instr, ids: &HashMap<InstrSeqId, InstrSeqId>) {
    let new = |s: &mut InstrSeqId| *s = ids[s];
    match i {
        Instr::Block(x) => new(&mut x.seq),
        Instr::Loop(x) => new(&mut x.seq),
        Instr::IfElse(x) => {
            new(&mut x.consequent);
            new(&mut x.alternative);
        }
        Instr::TryTable(x) => {
            new(&mut x.seq);
            for c in &mut x.catches {
                match c {
                    TryTableCatch::Catch { label, .. }
                    | TryTableCatch::CatchRef { label, .. }
                    | TryTableCatch::CatchAll { label }
                    | TryTableCatch::CatchAllRef { label } => new(label),
                }
            }
        }
        Instr::Try(x) => {
            new(&mut x.seq);
            for c in &mut x.catches {
                match c {
                    LegacyCatch::Catch { handler, .. } | LegacyCatch::CatchAll { handler } => {
                        new(handler);
                    }
                    // By depth, which stays.
                    LegacyCatch::Delegate { .. } => {}
                }
            }
        }
        Instr::Br(x) => new(&mut x.block),
        Instr::BrIf(x) => new(&mut x.block),
        Instr::BrTable(x) => {
            x.blocks.iter_mut().for_each(new);
            new(&mut x.default);
        }
        Instr::BrOnNull(x) => new(&mut x.block),
        Instr::BrOnNonNull(x) => new(&mut x.block),
        Instr::BrOnCast(x) => new(&mut x.block),
        Instr::BrOnCastFail(x) => new(&mut x.block),
        _ => {}
    }
}

/// Move the body of `id` into a function with the signature `plan` leaves.
fn retype(m: &mut Module, id: FunctionId, plan: &Plan) {
    let ty = m.types.get(m.funcs.get(id).ty());
    let removed: HashSet<usize> = plan.params.iter().map(|p| p.0).collect();
    let kept = |k: &usize| !removed.contains(k);
    let params: Vec<_> = (0..ty.params().len())
        .filter(kept)
        .map(|k| ty.params()[k])
        .collect();
    let results = if plan.result {
        vec![]
    } else {
        ty.results().to_vec()
    };
    let mut b = FunctionBuilder::new(&mut m.types, &params, &results);
    let f = m.funcs.get_mut(id).kind.unwrap_local_mut();
    let args = (0..f.args.len()).filter(kept).map(|k| f.args[k]).collect();

    let seqs = sequences(f);
    let entry = f.entry_block();
    let mut ids: HashMap<InstrSeqId, InstrSeqId> = HashMap::default();
    for &s in &seqs {
        let new = if s == entry {
            b.func_body_id()
        } else {
            b.dangling_instr_seq(f.block(s).ty).id()
        };
        ids.insert(s, new);
    }
    for s in seqs {
        let mut instrs = std::mem::take(&mut f.block_mut(s).instrs);
        for (i, _) in &mut instrs {
            remap(i, &ids);
        }
        *b.instr_seq(ids[&s]).instrs_mut() = instrs;
    }
    m.funcs.get_mut(id).kind = FunctionKind::Local(b.local_func(args));
}

pub fn run(m: &mut Module) -> Stats {
    let mut stats = Stats::default();
    let refs = module_refs(m);
    let mut facts: HashMap<FunctionId, Facts> = HashMap::default();
    // The functions the last round edited, whose facts are out of date.
    let mut edited: Option<HashSet<FunctionId>> = None;
    while stats.rounds < MAX_ROUNDS {
        stats.rounds += 1;
        let new = par_map(m, |id, f| {
            let stale = edited.as_ref().is_none_or(|e| e.contains(&id));
            stale.then(|| Facts::of(m, id, f))
        });
        facts.extend(new.into_iter().filter_map(|(id, f)| Some((id, f?))));
        let mut pinned = refs.clone();
        let mut calls: HashMap<FunctionId, Vec<&Call>> = HashMap::default();
        for f in facts.values() {
            pinned.extend(&f.pinned);
            for c in &f.calls {
                calls.entry(c.callee).or_default().push(c);
            }
        }
        let plans: HashMap<FunctionId, Plan> = par_map(m, |id, _| {
            if pinned.contains(&id) {
                return None;
            }
            plan(m, id, &facts[&id], calls.get(&id)?)
        })
        .into_iter()
        .filter_map(|(id, p)| Some((id, p?)))
        .collect();
        if plans.is_empty() {
            break;
        }
        for p in plans.values() {
            stats.results += usize::from(p.result);
            for (_, value) in &p.params {
                match value {
                    Some(_) => stats.constant_params += 1,
                    None => stats.unused_params += 1,
                }
            }
        }
        m.funcs.par_iter_local_mut().for_each(|(id, f)| {
            edit_calls(f, &facts[&id].calls, &plans);
            if let Some(plan) = plans.get(&id) {
                edit_body(f, &facts[&id], plan);
            }
        });
        edited = Some(
            (facts.iter())
                .filter(|(id, f)| {
                    plans.contains_key(id) || f.calls.iter().any(|c| plans.contains_key(&c.callee))
                })
                .map(|(&id, _)| id)
                .collect(),
        );
        // In function order, so that new types get the same ids every time.
        for id in crate::util::local_ids(m) {
            if let Some(plan) = plans.get(&id) {
                retype(m, id, plan);
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use crate::test_util::{emit, flat, function_text};
    use walrus::Module;

    /// The functions named `names` after the pass.
    fn run(wat: &str, names: &[&str]) -> Vec<String> {
        let wasm = wat::parse_str(wat).expect("the test module parses");
        let mut m = Module::from_buffer(&wasm).expect("walrus reads the test module");
        super::run(&mut m);
        let out = emit(&mut m);
        names.iter().map(|n| function_text(&out, n)).collect()
    }

    #[test]
    fn unused_parameter() {
        let out = run(
            r#"(module
              (import "e" "g" (func $g (result i32)))
              (func $h (param i32 i32 i32) (result i32) local.get 0 local.get 2 i32.sub)
              (func $f (export "f") (param i32) (result i32)
                (call $h (local.get 0) (i32.add (local.get 0) (i32.const 1000000)) (i32.const 1))
                (call $h (local.get 0) (call $g) (local.get 0))
                i32.add))"#,
            &["h", "f"],
        );
        assert_eq!(out[0], flat("local.get 0 local.get 1 i32.sub"));
        assert_eq!(
            out[1],
            flat(
                "local.get 0 i32.const 1 call $h
                 local.get 0 call $g drop local.get 0 call $h i32.add"
            )
        );
    }

    #[test]
    fn constant_parameter() {
        let out = run(
            r#"(module
              (func $h (param i32 i32) (result i32) local.get 0 local.get 1 i32.sub)
              (func $w (param i32 i32) (result i32)
                (local.set 1 (i32.add (local.get 1) (local.get 0))) local.get 1)
              (func $f (export "f") (param i32) (result i32)
                (call $h (local.get 0) (i32.const 1000))
                (call $h (i32.const 5) (i32.const 1000))
                (call $w (local.get 0) (i32.const 1000))
                (call $w (i32.const 5) (i32.const 1000))
                (call $w (i32.const 6) (i32.const 1000))
                i32.add i32.add i32.add i32.add))"#,
            &["h", "w"],
        );
        assert_eq!(out[0], flat("local.get 0 i32.const 1000 i32.sub"));
        assert!(
            out[1].contains("(local i32) i32.const 1000 local.set 1"),
            "{}",
            out[1]
        );
    }

    #[test]
    fn parameter_only_passed_on_to_itself() {
        let out = run(
            r#"(module
              (func $h (param i32 i32) (result i32)
                (if (result i32) (local.get 0)
                  (then (call $h (i32.sub (local.get 0) (i32.const 1)) (local.get 1)))
                  (else (i32.const 3))))
              (func $f (export "f") (param i32) (result i32)
                (call $h (local.get 0) (local.get 0))))"#,
            &["h", "f"],
        );
        assert!(!out[0].contains("local.get 1"), "{}", out[0]);
        assert_eq!(out[1], flat("local.get 0 call $h"));
    }

    #[test]
    fn dropped_result() {
        let out = run(
            r#"(module
              (import "e" "g" (func $g (result i32)))
              (func $h (param i32) (result i32)
                (if (local.get 0) (then (return (i32.const 7))))
                (block (br_if 0 (local.get 0)) (br 1 (call $g)))
                i32.const 1)
              (func $f (export "f") (param i32)
                (drop (call $h (local.get 0)))
                (drop (call $h (i32.const 2)))))"#,
            &["h", "f"],
        );
        assert!(out[0].contains("call $g drop br 1"), "{}", out[0]);
        assert!(!out[0].contains("i32.const"), "{}", out[0]);
        assert_eq!(out[1], flat("local.get 0 call $h i32.const 2 call $h"));
    }

    /// Consecutive exits, the first with its value right before it.
    #[test]
    fn dropped_result_of_repeated_returns() {
        let out = run(
            r#"(module
              (func $h (result i32) i32.const 1 return i32.const 2 return)
              (func $f (export "f") (drop (call $h)) (drop (call $h))))"#,
            &["f"],
        );
        assert_eq!(out[0], flat("call $h call $h"));
    }

    /// The outer calls' unused argument comes before the inner calls.
    #[test]
    fn calls_among_the_arguments() {
        let out = run(
            r#"(module
              (func $h (param i32 i32 i32) (result i32) local.get 1 local.get 2 i32.sub)
              (func $f (export "f") (param i32 i32) (result i32)
                (call $h (local.get 0)
                  (call $h (local.get 0) (i32.const 1) (i32.const 2))
                  (call $h (local.get 1)
                    (i32.const 3)
                    (call $h (local.get 0) (i32.const 4) (i32.const 5))))))"#,
            &["f"],
        );
        assert_eq!(
            out[0],
            flat(
                "i32.const 1 i32.const 2 call $h
                 i32.const 3 i32.const 4 i32.const 5 call $h call $h call $h"
            )
        );
    }

    /// Exported, in a table, and called in another way than directly.
    #[test]
    fn signature_others_rely_on() {
        let wat = r#"(module
              (table 1 funcref) (elem (i32.const 0) $t)
              (func $e (export "e") (param i32) (result i32) i32.const 1)
              (func $t (param i32) (result i32) i32.const 1)
              (func $r (param i32) (result i32) i32.const 1)
              (func $f (export "f") (param i32) (result i32)
                (drop (call $e (i32.const 1)))
                (drop (call $t (i32.const 1)))
                (drop (call $r (i32.const 1)))
                (return_call $r (local.get 0))))"#;
        let out = run(wat, &["f"]);
        assert_eq!(
            out[0],
            flat(
                "i32.const 1 call $e drop i32.const 1 call $t drop
                 i32.const 1 call $r drop local.get 0 return_call $r"
            )
        );
    }

    /// Computing the argument can trap.
    #[test]
    fn argument_with_effect() {
        let out = run(
            r#"(module
              (func $h (param i32) (result i32) i32.const 1)
              (func $f (export "f") (param i32) (result i32)
                (call $h (i32.div_u (i32.const 1) (local.get 0)))
                (call $h (i32.const 1000))
                (call $h (i32.const 1000))
                i32.add i32.add))"#,
            &["f"],
        );
        assert!(
            out[0].contains("i32.div_u drop call $h call $h"),
            "{}",
            out[0]
        );
    }
}
