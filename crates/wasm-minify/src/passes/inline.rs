// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Size-driven inlining.
//!
//! A function is inlined into all of its call sites, and then deleted:
//! - if it has one call site (the common case), whatever the byte estimate below
//!   says. The estimate is of the code as it is copied, and for these it is
//!   mostly too low: the passes after this one share locals, forward arguments
//!   and fold what the callee does with them. The exception is a caller that
//!   would end up with more locals than have a one-byte index, where each
//!   further one makes many instructions longer; then the estimate decides;
//! - otherwise when the estimate says that the module gets smaller, as it does
//!   for tiny functions whose body is about the size of the `call` to them.
//!
//! This is the size part of binaryen's `inlining-optimizing` at -Os/-Oz, without
//! the re-optimization binaryen runs on the result.
//!
//! The estimate counts only bytes that ship: the name section is assumed to be
//! stripped or split off, so a removed function's name is not a gain. The
//! same code therefore comes out whether or not the input has names.
//!
//! The callee body is copied into the caller:
//!
//! ```text
//! local.set $argN-1 .. local.set $arg0     ;; pop the call's operands
//! (zero the callee's other locals if needed)
//! block (result ..) <body> end             ;; `return` becomes `br` to it
//! ```
//!
//! The block is dropped when nothing branches to it.
//!
//! Wasm zeroes locals on function entry, and callee code may rely on that. The
//! fresh caller locals are zero the first time the site runs, so they only need
//! explicit zeroing when the site is inside a loop, and then only for locals the
//! callee might read before writing.

use crate::util::{HashMap, HashSet, leb_len, local_ids, module_refs, par_map};
use rayon::prelude::*;
use walrus::ir::*;
use walrus::{FunctionId, LocalFunction, LocalId, Module, ValType};

#[derive(Default, Debug)]
pub struct Stats {
    pub inlined_functions: usize,
    pub inlined_sites: usize,
    pub rounds: usize,
}

/// Local indices below this are one byte long.
const SHORT_LOCALS: usize = 128;

/// An owned copy of a callee body.
pub(crate) struct Snapshot {
    pub entry: InstrSeqId,
    pub seqs: HashMap<InstrSeqId, (InstrSeqType, Vec<Instr>)>,
    pub args: Vec<LocalId>,
    pub facts: Facts,
}

/// What inlining needs to know about a callee body.
#[derive(Default)]
pub(crate) struct Facts {
    /// Non-argument locals, in first-use order.
    pub locals: Vec<LocalId>,
    /// Non-argument locals that may be read before they are written.
    maybe_uninit: HashSet<LocalId>,
    /// Some instruction branches to (or returns from) the entry block.
    branches_to_entry: bool,
    /// Locals the body writes (`local.set`/`local.tee`).
    written: HashSet<LocalId>,
}

pub(crate) fn children(instr: &Instr) -> Vec<InstrSeqId> {
    match instr {
        Instr::Block(b) => vec![b.seq],
        Instr::Loop(l) => vec![l.seq],
        Instr::IfElse(i) => vec![i.consequent, i.alternative],
        Instr::TryTable(t) => vec![t.seq],
        Instr::Try(t) => {
            let mut v = vec![t.seq];
            for c in &t.catches {
                match c {
                    LegacyCatch::Catch { handler, .. } | LegacyCatch::CatchAll { handler } => {
                        v.push(*handler)
                    }
                    LegacyCatch::Delegate { .. } => {}
                }
            }
            v
        }
        _ => vec![],
    }
}

pub(crate) fn branch_targets(instr: &Instr) -> Vec<InstrSeqId> {
    match instr {
        Instr::Br(b) => vec![b.block],
        Instr::BrIf(b) => vec![b.block],
        Instr::BrTable(b) => b.blocks.iter().copied().chain([b.default]).collect(),
        Instr::BrOnNull(b) => vec![b.block],
        Instr::BrOnNonNull(b) => vec![b.block],
        Instr::BrOnCast(b) => vec![b.block],
        Instr::BrOnCastFail(b) => vec![b.block],
        Instr::TryTable(t) => t
            .catches
            .iter()
            .map(|c| match c {
                TryTableCatch::Catch { label, .. }
                | TryTableCatch::CatchRef { label, .. }
                | TryTableCatch::CatchAll { label }
                | TryTableCatch::CatchAllRef { label } => *label,
            })
            .collect(),
        _ => vec![],
    }
}

pub(crate) fn local_of(instr: &Instr) -> Option<LocalId> {
    match instr {
        Instr::LocalGet(g) => Some(g.local),
        Instr::LocalSet(s) => Some(s.local),
        Instr::LocalTee(t) => Some(t.local),
        _ => None,
    }
}

/// Reasons a function body is never inlined.
pub(crate) fn inlinable(f: &LocalFunction) -> bool {
    let mut stack = vec![(f.entry_block(), 0)];
    while let Some((s, depth)) = stack.pop() {
        // [`Facts::of`] and [`copy_seq`] recurse once per level.
        if depth > crate::util::MAX_NESTING {
            return false;
        }
        for (i, _) in &f.block(s).instrs {
            if matches!(
                i,
                Instr::ReturnCall(_) | Instr::ReturnCallIndirect(_) | Instr::ReturnCallRef(_)
            ) {
                return false;
            }
            stack.extend(children(i).into_iter().map(|c| (c, depth + 1)));
        }
    }
    true
}

impl Snapshot {
    pub(crate) fn take(f: &LocalFunction, facts: Facts) -> Snapshot {
        let entry = f.entry_block();
        let mut seqs = HashMap::default();
        let mut stack = vec![entry];
        while let Some(s) = stack.pop() {
            let seq = f.block(s);
            let instrs: Vec<Instr> = seq.instrs.iter().map(|(i, _)| i.clone()).collect();
            stack.extend(instrs.iter().flat_map(children));
            seqs.insert(s, (seq.ty, instrs));
        }
        Snapshot {
            entry,
            seqs,
            args: f.args.clone(),
            facts,
        }
    }
}

impl Facts {
    pub(crate) fn of(f: &LocalFunction) -> Facts {
        struct Walk<'a> {
            f: &'a LocalFunction,
            args: HashSet<LocalId>,
            seen: HashSet<LocalId>,
            /// Locals written so far in the entry block's top level, so on
            /// every path to what follows.
            assigned: HashSet<LocalId>,
            facts: Facts,
        }
        impl Walk<'_> {
            fn seq(&mut self, s: InstrSeqId) {
                let entry = self.f.entry_block();
                for (i, _) in &self.f.block(s).instrs {
                    if let Some(l) = local_of(i) {
                        let write = !matches!(i, Instr::LocalGet(_));
                        if write {
                            self.facts.written.insert(l);
                        }
                        if !self.args.contains(&l) {
                            if self.seen.insert(l) {
                                self.facts.locals.push(l);
                            }
                            if write && s == entry {
                                self.assigned.insert(l);
                            } else if !self.assigned.contains(&l) {
                                self.facts.maybe_uninit.insert(l);
                            }
                        }
                    }
                    self.facts.branches_to_entry |=
                        matches!(i, Instr::Return(_)) || branch_targets(i).contains(&entry);
                    for c in children(i) {
                        self.seq(c);
                    }
                }
            }
        }
        let mut walk = Walk {
            f,
            args: f.args.iter().copied().collect(),
            seen: HashSet::default(),
            assigned: HashSet::default(),
            facts: Facts::default(),
        };
        walk.seq(f.entry_block());
        walk.facts
    }
}

fn zero_bytes(ty: ValType) -> Option<usize> {
    Some(match ty {
        ValType::I32 | ValType::I64 => 2,
        ValType::F32 => 5,
        ValType::F64 => 9,
        ValType::V128 => 18,
        ValType::Ref(r) if r.nullable => 2,
        ValType::Ref(_) => return None,
    })
}

fn zero_value(ty: ValType) -> Instr {
    match ty {
        ValType::I32 => Const {
            value: Value::I32(0),
        }
        .into(),
        ValType::I64 => Const {
            value: Value::I64(0),
        }
        .into(),
        ValType::F32 => Const {
            value: Value::F32(0.0),
        }
        .into(),
        ValType::F64 => Const {
            value: Value::F64(0.0),
        }
        .into(),
        ValType::V128 => Const {
            value: Value::V128(0),
        }
        .into(),
        ValType::Ref(r) => RefNull { ty: r }.into(),
    }
}

/// Estimated size change (bytes) of inlining `g` everywhere and deleting it.
///
/// `sites` is the number of calls, `in_loop_sites` how many of them are inside
/// a loop. `size` is (instruction bytes, body bytes) from
/// [`crate::size::function`].
/// `arg_sets` is the number of `local.set`s that pop arguments, over all
/// sites (arguments [`forwarded`] in place need none). `new_groups` is the
/// number of local declaration groups the callers gain: one per caller and
/// local type that only the callee has.
/// A callee's `return` becomes a `br` that is a byte longer. That is not
/// counted: `branches` removes most of them, and counting them made the
/// default pipeline's output larger.
/// Without `facts` this is an upper bound: it assumes no wrapper block and no
/// zeroing of locals, which can only lower the gain. It is used to skip a
/// closer look at functions that could never pay.
#[allow(clippy::too_many_arguments)]
fn gain(
    m: &Module,
    arg_sets: usize,
    new_groups: usize,
    facts: Option<&Facts>,
    sites: usize,
    (instr_bytes, body_len): (usize, usize),
    call_leb: usize,
    in_loop_sites: usize,
) -> Option<i64> {
    let call = 1 + call_leb as i64;
    let n = sites as i64;
    // Per site: the body and a block around it.
    let mut site = instr_bytes as i64;
    let mut zero = 0i64;
    if let Some(facts) = facts {
        if facts.branches_to_entry {
            site += 3;
        }
        for l in &facts.maybe_uninit {
            zero += zero_bytes(m.locals.get(*l).ty())? as i64 + 2;
        }
    }
    // Function-section entry, code-section length prefix, the body.
    let removed = 1 + leb_len(body_len as u64) as i64 + body_len as i64;
    let sets = 2 * (arg_sets + new_groups) as i64;
    Some(removed + n * call - n * site - sets - in_loop_sites as i64 * zero)
}

/// The types of the function's own (non-parameter) locals, and how many
/// locals it has with its parameters.
fn locals_of(m: &Module, f: &LocalFunction) -> (HashSet<ValType>, usize) {
    let mut own: HashSet<LocalId> = HashSet::default();
    let mut stack = vec![f.entry_block()];
    while let Some(s) = stack.pop() {
        for (i, _) in &f.block(s).instrs {
            own.extend(local_of(i));
            stack.extend(children(i));
        }
    }
    for a in &f.args {
        own.remove(a);
    }
    let types = own.iter().map(|l| m.locals.get(*l).ty()).collect();
    (types, own.len() + f.args.len())
}

/// How many of the call's last arguments are a plain `local.get` the inlined
/// body can read in place (see [`inline_site`]). `written` is the callee's
/// written locals; without it every `local.get` counts, an upper bound.
fn forwarded(
    caller_seq: &[(Instr, InstrLocId)],
    idx: usize,
    args: &[LocalId],
    written: Option<&HashSet<LocalId>>,
) -> usize {
    let mut n = 0;
    while n < args.len() && n < idx {
        let p = args[args.len() - 1 - n];
        match &caller_seq[idx - 1 - n].0 {
            Instr::LocalGet(_) if written.is_none_or(|w| !w.contains(&p)) => n += 1,
            _ => break,
        }
    }
    n
}

/// A direct call site: (caller, sequence, index, inside a loop).
type Site = (FunctionId, InstrSeqId, usize, bool);

/// The functions one function refers to.
struct Refs {
    /// Direct calls: the callee and where it is called.
    calls: Vec<(FunctionId, Site)>,
    /// Functions referred to in any other way.
    pinned: Vec<FunctionId>,
}

impl Refs {
    fn of(caller: FunctionId, f: &LocalFunction) -> Refs {
        let mut refs = Refs {
            calls: Vec::new(),
            pinned: Vec::new(),
        };
        let mut stack = vec![(f.entry_block(), false)];
        while let Some((s, in_loop)) = stack.pop() {
            for (k, (i, _)) in f.block(s).instrs.iter().enumerate() {
                match i {
                    Instr::Call(c) => refs.calls.push((c.func, (caller, s, k, in_loop))),
                    Instr::ReturnCall(c) => refs.pinned.push(c.func),
                    Instr::RefFunc(r) => refs.pinned.push(r.func),
                    _ => {}
                }
                let in_loop = in_loop || matches!(i, Instr::Loop(_));
                stack.extend(children(i).into_iter().map(|c| (c, in_loop)));
            }
        }
        refs
    }
}

pub(crate) fn copy_seq(
    snap: &Snapshot,
    src: InstrSeqId,
    dst: InstrSeqId,
    b: &mut walrus::FunctionBuilder,
    seq_map: &mut HashMap<InstrSeqId, InstrSeqId>,
    locals: &HashMap<LocalId, LocalId>,
    wrapper: InstrSeqId,
) {
    let mut out = Vec::with_capacity(snap.seqs[&src].1.len());
    for instr in &snap.seqs[&src].1 {
        let mut i = instr.clone();
        let fresh =
            |id: InstrSeqId, b: &mut walrus::FunctionBuilder, seq_map: &mut HashMap<_, _>| {
                let n = b.dangling_instr_seq(snap.seqs[&id].0).id();
                seq_map.insert(id, n);
                n
            };
        // Allocate nested sequences first so branches inside them can resolve.
        match &mut i {
            Instr::Block(x) => x.seq = fresh(x.seq, b, seq_map),
            Instr::Loop(x) => x.seq = fresh(x.seq, b, seq_map),
            Instr::IfElse(x) => {
                x.consequent = fresh(x.consequent, b, seq_map);
                x.alternative = fresh(x.alternative, b, seq_map);
            }
            Instr::TryTable(x) => {
                x.seq = fresh(x.seq, b, seq_map);
                for c in &mut x.catches {
                    match c {
                        TryTableCatch::Catch { label, .. }
                        | TryTableCatch::CatchRef { label, .. }
                        | TryTableCatch::CatchAll { label }
                        | TryTableCatch::CatchAllRef { label } => *label = seq_map[label],
                    }
                }
            }
            Instr::Try(x) => {
                x.seq = fresh(x.seq, b, seq_map);
                for c in &mut x.catches {
                    match c {
                        LegacyCatch::Catch { handler, .. } | LegacyCatch::CatchAll { handler } => {
                            *handler = fresh(*handler, b, seq_map)
                        }
                        LegacyCatch::Delegate { .. } => {}
                    }
                }
            }
            Instr::Br(x) => x.block = seq_map[&x.block],
            Instr::BrIf(x) => x.block = seq_map[&x.block],
            Instr::BrTable(x) => {
                x.blocks = x.blocks.iter().map(|s| seq_map[s]).collect();
                x.default = seq_map[&x.default];
            }
            Instr::BrOnNull(x) => x.block = seq_map[&x.block],
            Instr::BrOnNonNull(x) => x.block = seq_map[&x.block],
            Instr::BrOnCast(x) => x.block = seq_map[&x.block],
            Instr::BrOnCastFail(x) => x.block = seq_map[&x.block],
            Instr::Return(_) => i = Br { block: wrapper }.into(),
            Instr::LocalGet(x) => x.local = locals[&x.local],
            Instr::LocalSet(x) => x.local = locals[&x.local],
            Instr::LocalTee(x) => x.local = locals[&x.local],
            _ => {}
        }
        // Fill nested sequences (their ids are now in `seq_map`).
        for (old, new) in children(instr).into_iter().zip(children(&i)) {
            copy_seq(snap, old, new, b, seq_map, locals, wrapper);
        }
        out.push(i);
    }
    b.instr_seq(dst)
        .instrs_mut()
        .extend(out.into_iter().map(|i| (i, InstrLocId::default())));
}

/// Inline `snap` at the call at `seq[idx]` in `caller`.
fn inline_site(
    m: &mut Module,
    caller: FunctionId,
    seq: InstrSeqId,
    idx: usize,
    in_loop: bool,
    snap: &Snapshot,
) {
    {
        // Arguments passed as a plain `local.get $x` to a parameter the callee
        // never writes need no copy: the body reads `$x` directly. (Nothing in the
        // inlined body can write `$x`; it only touches its own fresh locals.)
        let caller_seq = &m.funcs.get(caller).kind.unwrap_local().block(seq).instrs;
        let nf = forwarded(caller_seq, idx, &snap.args, Some(&snap.facts.written));
        let first_arg = idx - nf;
        let forwarded: HashMap<LocalId, LocalId> = (0..nf)
            .map(|j| {
                let Instr::LocalGet(g) = &caller_seq[first_arg + j].0 else {
                    unreachable!()
                };
                (snap.args[snap.args.len() - nf + j], g.local)
            })
            .collect();
        let mut locals = HashMap::default();
        for &l in snap.args.iter().chain(&snap.facts.locals) {
            let mapped = match forwarded.get(&l) {
                Some(&x) => x,
                None => m.locals.add(m.locals.get(l).ty()),
            };
            locals.insert(l, mapped);
        }
        let zero: Vec<(LocalId, ValType)> = if in_loop {
            snap.facts
                .locals
                .iter()
                .filter(|l| snap.facts.maybe_uninit.contains(l))
                .map(|&l| (locals[&l], m.locals.get(l).ty()))
                .collect()
        } else {
            Vec::new()
        };
        // A function's entry type is internal to walrus and never emitted, so a
        // multi-value block needs a regular type.
        let entry_ty = match snap.seqs[&snap.entry].0 {
            InstrSeqType::MultiValue(t) => {
                let results = m.types.get(t).results().to_vec();
                InstrSeqType::new(&mut m.types, &[], &results)
            }
            simple => simple,
        };
        let f = m.funcs.get_mut(caller).kind.unwrap_local_mut();
        let b = f.builder_mut();
        let wrapper = b.dangling_instr_seq(entry_ty).id();
        let mut seq_map = HashMap::default();
        seq_map.insert(snap.entry, wrapper);
        copy_seq(snap, snap.entry, wrapper, b, &mut seq_map, &locals, wrapper);

        let mut repl: Vec<Instr> = Vec::new();
        for a in snap
            .args
            .iter()
            .rev()
            .filter(|a| !forwarded.contains_key(a))
        {
            repl.push(LocalSet { local: locals[a] }.into());
        }
        for (l, ty) in zero {
            repl.push(zero_value(ty));
            repl.push(LocalSet { local: l }.into());
        }
        if snap.facts.branches_to_entry {
            repl.push(Block { seq: wrapper }.into());
        } else {
            let body = std::mem::take(b.instr_seq(wrapper).instrs_mut());
            repl.extend(body.into_iter().map(|(i, _)| i));
        }
        f.block_mut(seq).instrs.splice(
            first_arg..idx + 1,
            repl.into_iter().map(|i| (i, InstrLocId::default())),
        );
    }
}

/// Candidates in callee-first order, so that a function is inlined only after
/// its own inlinable callees have been inlined into it. Functions on a call
/// cycle among the candidates are dropped: a callee-first order does not exist
/// for them.
fn callee_first(
    cands: &[FunctionId],
    site_map: &HashMap<FunctionId, Vec<Site>>,
) -> Vec<FunctionId> {
    let set: HashSet<FunctionId> = cands.iter().copied().collect();
    // caller -> candidate callees, in a fixed order.
    let mut callees: HashMap<FunctionId, Vec<FunctionId>> = HashMap::default();
    for &g in cands {
        for site in &site_map[&g] {
            if set.contains(&site.0) {
                let v = callees.entry(site.0).or_default();
                if !v.contains(&g) {
                    v.push(g);
                }
            }
        }
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Mark {
        New,
        Open,
        Done,
    }
    let mut mark: HashMap<FunctionId, Mark> = cands.iter().map(|&g| (g, Mark::New)).collect();
    let mut cyclic: HashSet<FunctionId> = HashSet::default();
    let mut order = Vec::new();
    for &root in cands {
        if mark[&root] != Mark::New {
            continue;
        }
        // Iterative DFS: (node, next callee index).
        let mut stack: Vec<(FunctionId, usize)> = vec![(root, 0)];
        mark.insert(root, Mark::Open);
        while let Some(&mut (g, ref mut k)) = stack.last_mut() {
            let next = callees.get(&g).and_then(|v| v.get(*k)).copied();
            *k += 1;
            match next {
                Some(h) => match mark[&h] {
                    Mark::New => {
                        mark.insert(h, Mark::Open);
                        stack.push((h, 0));
                    }
                    Mark::Open => {
                        // Back edge: everything on the stack from `h` up is on a cycle.
                        let from = stack.iter().position(|e| e.0 == h).unwrap();
                        cyclic.extend(stack[from..].iter().map(|e| e.0));
                    }
                    Mark::Done => {}
                },
                None => {
                    mark.insert(g, Mark::Done);
                    order.push(g);
                    stack.pop();
                }
            }
        }
    }
    order.retain(|g| !cyclic.contains(g));
    order
}

pub fn run(m: &mut Module, max_rounds: usize) -> Stats {
    let mut stats = Stats::default();
    // [`locals_of`] each caller, kept up to date as callees are inlined into it.
    let mut caller_locals: HashMap<FunctionId, (HashSet<ValType>, usize)> = HashMap::default();
    let mut refs: HashMap<FunctionId, Refs> = HashMap::default();
    let module_refs = module_refs(m);
    // The functions the last round inlined something into; none for the first
    // round, which looks at every function.
    let mut changed: Option<HashSet<FunctionId>> = None;
    let mut call_leb = 0;
    for _ in 0..max_rounds {
        stats.rounds += 1;
        // The estimate for every call depends on this.
        let leb = leb_len(m.funcs.iter().count() as u64);
        let all = std::mem::replace(&mut call_leb, leb) != leb;
        let ids = local_ids(m);
        let is_changed = |g: &FunctionId| changed.as_ref().is_none_or(|c| c.contains(g));
        refs.par_extend(
            ids.par_iter()
                .filter(|g| is_changed(g))
                .map(|&g| (g, Refs::of(g, m.funcs.get(g).kind.unwrap_local()))),
        );
        // In function order, so that every round sees the same thing.
        let mut site_map: HashMap<FunctionId, Vec<Site>> = HashMap::default();
        let mut pinned = module_refs.clone();
        for g in &ids {
            for &(callee, site) in &refs[g].calls {
                site_map.entry(callee).or_default().push(site);
            }
            pinned.extend(&refs[g].pinned);
        }
        // Candidates, by the snapshot-free upper bound on the gain.
        let cands: Vec<FunctionId> = par_map(m, |g, f| {
            let sites = site_map.get(&g)?;
            // The answer can only differ from last round's if the function or
            // one of its callers has changed since.
            if !(all || is_changed(&g) || sites.iter().any(|s| is_changed(&s.0))) {
                return None;
            }
            if pinned.contains(&g) || sites.iter().any(|s| s.0 == g) || !inlinable(f) {
                return None;
            }
            let loops = sites.iter().filter(|s| s.3).count();
            let size = crate::size::function(m, f, call_leb);
            let arg_sets: usize = sites
                .iter()
                .map(|&(caller, seq, k, _)| {
                    let instrs = &m.funcs.get(caller).kind.unwrap_local().block(seq).instrs;
                    f.args.len() - forwarded(instrs, k, &f.args, None)
                })
                .sum();
            let most = gain(m, arg_sets, 0, None, sites.len(), size, call_leb, loops)?;
            (sites.len() == 1 || most > 0).then_some(())
        })
        .into_iter()
        .filter_map(|(g, ok)| ok.map(|_| g))
        .collect();
        let mut inlined = 0;
        let mut touched: HashSet<FunctionId> = HashSet::default();
        // A callee turned down only for the local groups it would add gets a
        // second look at the end of the round: by then another callee may
        // have brought the same types to its callers.
        let mut queue = callee_first(&cands, &site_map);
        let mut waiting: Vec<FunctionId> = Vec::new();
        let mut gone: HashSet<FunctionId> = HashSet::default();
        for second in [false, true] {
            for g in std::mem::take(&mut queue) {
                let f = m.funcs.get(g).kind.unwrap_local();
                // The body may have grown since the candidates were chosen.
                let sites = &site_map[&g];
                // A caller inlined in the meantime took its calls along, to
                // functions the list of sites does not have.
                if second && sites.iter().any(|s| gone.contains(&s.0)) {
                    continue;
                }
                let loops = sites.iter().filter(|s| s.3).count();
                let size = crate::size::function(m, f, call_leb);
                let facts = Facts::of(f);
                // Find the calls again: inlining other functions into the same
                // caller has moved them within their sequence (sequences stay).
                let mut groups: Vec<(FunctionId, InstrSeqId, bool, Vec<usize>)> = Vec::new();
                let mut grouped: HashSet<(FunctionId, InstrSeqId)> = HashSet::default();
                for &(caller, seq, _, in_loop) in sites {
                    if !grouped.insert((caller, seq)) {
                        continue;
                    }
                    let at: Vec<usize> = m
                        .funcs
                        .get(caller)
                        .kind
                        .unwrap_local()
                        .block(seq)
                        .instrs
                        .iter()
                        .enumerate()
                        .filter(|(_, (i, _))| matches!(i, Instr::Call(c) if c.func == g))
                        .map(|(k, _)| k)
                        .collect();
                    groups.push((caller, seq, in_loop, at));
                }
                if groups.iter().map(|x| x.3.len()).sum::<usize>() != sites.len() {
                    continue; // should not happen; never delete a function still called
                }
                // The locals each caller gets: the callee's own, and one for
                // every argument that is not forwarded.
                let ty = |l: &LocalId| m.locals.get(*l).ty();
                let mut arg_sets = 0;
                let mut added: HashMap<FunctionId, (HashSet<ValType>, usize)> = HashMap::default();
                for (caller, seq, _, at) in &groups {
                    let instrs = &m.funcs.get(*caller).kind.unwrap_local().block(*seq).instrs;
                    let (types, count) = added
                        .entry(*caller)
                        .or_insert_with(|| (facts.locals.iter().map(ty).collect(), 0));
                    for &k in at {
                        let copied =
                            f.args.len() - forwarded(instrs, k, &f.args, Some(&facts.written));
                        arg_sets += copied;
                        types.extend(f.args[..copied].iter().map(ty));
                        *count += copied + facts.locals.len();
                    }
                }
                let mut new_groups = 0;
                let mut fits = true;
                for (caller, (types, count)) in &added {
                    let have = caller_locals
                        .entry(*caller)
                        .or_insert_with(|| locals_of(m, m.funcs.get(*caller).kind.unwrap_local()));
                    new_groups += types.difference(&have.0).count();
                    fits &= have.1 + count <= crate::util::MAX_LOCALS;
                }
                let pays = gain(
                    m,
                    arg_sets,
                    new_groups,
                    Some(&facts),
                    sites.len(),
                    size,
                    call_leb,
                    loops,
                );
                let always = sites.len() == 1
                    && (added.iter())
                        .all(|(c, (_, count))| caller_locals[c].1 + count <= SHORT_LOCALS);
                match pays {
                    Some(_) if always => {}
                    Some(x) if fits && x > 0 => {}
                    Some(x) if fits && !second && x + 2 * new_groups as i64 > 0 => {
                        waiting.push(g);
                        continue;
                    }
                    _ => continue,
                }
                for (caller, (types, count)) in added {
                    let have = caller_locals.get_mut(&caller).unwrap();
                    have.0.extend(types);
                    have.1 += count;
                }
                let snap = Snapshot::take(f, facts);
                for (caller, seq, in_loop, at) in groups {
                    touched.insert(caller);
                    for &k in at.iter().rev() {
                        inline_site(m, caller, seq, k, in_loop, &snap);
                        stats.inlined_sites += 1;
                    }
                }
                m.funcs.delete(g);
                refs.remove(&g);
                touched.remove(&g);
                gone.insert(g);
                stats.inlined_functions += 1;
                inlined += 1;
            }
            queue = std::mem::take(&mut waiting);
        }
        if inlined == 0 {
            break;
        }
        changed = Some(touched);
    }
    stats
}

#[cfg(test)]
mod tests {
    use crate::test_util::run;

    /// `$f` calls `$h`, its only caller, with `args` arguments that need a
    /// local each, and the byte estimate says that this does not pay.
    fn one_caller(args: usize) -> String {
        let n = |s: &str| s.repeat(args);
        let wat = format!(
            r#"(module
              (import "e" "g" (func $g (param i32)))
              (func $h (param {}) {})
              (func $f (export "f") (param i32) {} call $h))"#,
            n("i32 "),
            (0..args)
                .map(|i| format!("(call $g (local.get {i}))"))
                .collect::<String>(),
            n("(i32.add (local.get 0) (i32.const 1)) "),
        );
        run(&wat, |m| {
            super::run(m, 10);
        })
    }

    #[test]
    fn one_caller_is_inlined_while_local_indices_are_short() {
        assert!(!one_caller(100).contains("call $h"));
        assert!(one_caller(140).contains("call $h"));
    }
}
