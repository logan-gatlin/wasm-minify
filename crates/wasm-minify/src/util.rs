// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Helpers shared by the passes: function-reference rewriting, use counting,
//! the encoded bytes of each function body, and the GC that runs around them.

use rayon::prelude::*;
use rustc_hash::FxBuildHasher;
use std::borrow::Cow;
use walrus::ir::{Instr, Value, VisitorMut, dfs_pre_order_mut};
use walrus::{
    ConstExpr, ConstOp, CustomSection, ElementItems, ElementKind, ExportItem, FunctionId,
    GlobalKind, IdsToIndices, ImportKind, LocalFunction, LocalId, Module,
};

/// Maps and sets with a fast hash, the same in every run. It can be made to
/// collide, which a build tool does not have to defend against.
pub type HashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
pub type HashSet<K> = std::collections::HashSet<K, FxBuildHasher>;

/// Local function ids, in the module's own order.
pub fn local_ids(m: &Module) -> Vec<FunctionId> {
    m.funcs.iter_local().map(|(id, _)| id).collect()
}

/// Run `f` on every local function in parallel. Results come back in
/// [`local_ids`] order, so a caller that then changes the module in that order
/// (allocating locals, say) gets the same result as a sequential loop.
pub fn par_map<T: Send>(
    m: &Module,
    f: impl Fn(FunctionId, &LocalFunction) -> T + Sync,
) -> Vec<(FunctionId, T)> {
    local_ids(m)
        .into_par_iter()
        .map(|id| (id, f(id, m.funcs.get(id).kind.unwrap_local())))
        .collect()
}

/// Edit every local function in parallel while `f` reads the rest of the
/// module. Each function is taken out and replaced by a placeholder with the
/// same signature, so calls to it still see its type. `f` must not rely on
/// any other function's body. Results come back in [`local_ids`] order.
pub fn par_take<T: Send>(
    m: &mut Module,
    f: impl Fn(&Module, FunctionId, &mut LocalFunction) -> T + Sync,
) -> Vec<(FunctionId, T)> {
    let mut taken: Vec<(FunctionId, LocalFunction)> = local_ids(m)
        .into_iter()
        .map(|id| {
            let ph = placeholder(m, id);
            (
                id,
                std::mem::replace(m.funcs.get_mut(id).kind.unwrap_local_mut(), ph),
            )
        })
        .collect();
    let out = {
        let m: &Module = m;
        taken
            .par_iter_mut()
            .map(|(id, lf)| (*id, f(m, *id, lf)))
            .collect()
    };
    for (id, lf) in taken {
        *m.funcs.get_mut(id).kind.unwrap_local_mut() = lf;
    }
    out
}

/// An empty function with the same signature as `id`.
pub fn placeholder(m: &mut Module, id: FunctionId) -> LocalFunction {
    let ty = m.types.get(m.funcs.get(id).ty());
    let (p, r) = (ty.params().to_vec(), ty.results().to_vec());
    walrus::FunctionBuilder::new(&mut m.types, &p, &r).local_func(vec![])
}

/// `impl AddAssign` for a stats struct whose fields are all counters, so
/// per-function stats from a parallel pass can be summed.
#[macro_export]
macro_rules! sum_stats {
    ($t:ty: $($f:ident),* $(,)?) => {
        impl std::ops::AddAssign for $t {
            fn add_assign(&mut self, o: Self) {
                $(self.$f += o.$f;)*
            }
        }
    };
}

/// Point every reference to a key of `map` at its value: calls, `ref.func`,
/// tables, exports, globals and the start function.
pub fn replace_functions(m: &mut Module, map: &HashMap<FunctionId, FunctionId>) {
    if map.is_empty() {
        return;
    }
    let resolve = |f: &mut FunctionId| {
        while let Some(&g) = map.get(f) {
            *f = g;
        }
    };
    struct Rewrite<'a, F: Fn(&mut FunctionId)>(&'a F);
    impl<F: Fn(&mut FunctionId)> VisitorMut for Rewrite<'_, F> {
        fn visit_function_id_mut(&mut self, f: &mut FunctionId) {
            (self.0)(f);
        }
    }
    m.funcs.par_iter_local_mut().for_each(|(_, f)| {
        let entry = f.entry_block();
        dfs_pre_order_mut(&mut Rewrite(&resolve), f, entry);
    });
    let expr = |e: &mut ConstExpr| match e {
        ConstExpr::RefFunc(f) => resolve(f),
        ConstExpr::Extended(ops) => {
            for op in ops {
                if let ConstOp::RefFunc(f) = op {
                    resolve(f);
                }
            }
        }
        _ => {}
    };
    m.tables
        .iter_mut()
        .filter_map(|t| t.init.as_mut())
        .for_each(expr);
    for el in m.elements.iter_mut() {
        match &mut el.items {
            ElementItems::Functions(fs) => fs.iter_mut().for_each(resolve),
            ElementItems::Expressions(_, es) => es.iter_mut().for_each(expr),
        }
    }
    for ex in m.exports.iter_mut() {
        if let ExportItem::Function(f) = &mut ex.item {
            resolve(f);
        }
    }
    let globals: Vec<_> = m.globals.iter().map(|g| g.id()).collect();
    for g in globals {
        if let GlobalKind::Local(e) = &mut m.globals.get_mut(g).kind {
            expr(e);
        }
    }
    if let Some(s) = &mut m.start {
        resolve(s);
    }
}

/// [`walrus::passes::gc`], keeping what instantiation can fail on.
///
/// walrus drops an unused table together with its active element segments. A
/// segment that does not fit in its table traps at instantiation, so such a
/// table stays.
pub fn gc(m: &mut Module) {
    let fits = |el: &walrus::Element, table: &walrus::Table| {
        let ElementKind::Active { offset, .. } = &el.kind else {
            return true;
        };
        let offset = match offset {
            ConstExpr::Value(Value::I32(n)) => *n as u32 as u64,
            ConstExpr::Value(Value::I64(n)) => *n as u64,
            _ => return false,
        };
        let len = match &el.items {
            ElementItems::Functions(fs) => fs.len(),
            ElementItems::Expressions(_, es) => es.len(),
        };
        offset
            .checked_add(len as u64)
            .is_some_and(|end| end <= table.initial)
    };
    let keep: Vec<_> = m
        .tables
        .iter()
        .filter(|t| !t.elem_segments.iter().all(|&e| fits(m.elements.get(e), t)))
        .map(|t| t.id())
        .collect();
    // An export is the only root walrus lets a caller add.
    let roots: Vec<_> = keep.into_iter().map(|t| m.exports.add("", t)).collect();
    walrus::passes::gc::run(m);
    for root in roots {
        m.exports.delete(root);
    }
}

/// The functions a constant expression refers to.
pub fn expr_refs(expr: &ConstExpr) -> Vec<FunctionId> {
    match expr {
        ConstExpr::RefFunc(f) => vec![*f],
        ConstExpr::Extended(ops) => ops
            .iter()
            .filter_map(|op| match op {
                ConstOp::RefFunc(f) => Some(*f),
                _ => None,
            })
            .collect(),
        _ => vec![],
    }
}

/// Every function the module refers to outside of function bodies: from
/// tables, exports, globals and the start function.
pub fn module_refs(m: &Module) -> HashSet<FunctionId> {
    let mut out: HashSet<FunctionId> = m.start.into_iter().collect();
    for t in m.tables.iter() {
        out.extend(t.init.iter().flat_map(expr_refs));
    }
    for el in m.elements.iter() {
        match &el.items {
            ElementItems::Functions(fs) => out.extend(fs),
            ElementItems::Expressions(_, es) => out.extend(es.iter().flat_map(expr_refs)),
        }
    }
    for ex in m.exports.iter() {
        if let ExportItem::Function(f) = ex.item {
            out.insert(f);
        }
    }
    for g in m.globals.iter() {
        if let GlobalKind::Local(e) = &g.kind {
            out.extend(expr_refs(e));
        }
    }
    out
}

/// The encoded form of every local function, as walrus would emit it now.
pub struct Encoded {
    /// Type index and body bytes (locals + instructions + `end`).
    pub bodies: HashMap<FunctionId, (u32, Vec<u8>)>,
    /// Function index in the emitted module.
    pub index: HashMap<FunctionId, u32>,
}

/// A custom section holding the emitted index of each of its functions, as
/// little-endian `u32`s. The walrus API tells only custom sections which
/// indices an emit has assigned.
#[derive(Debug)]
struct FunctionIndices(Vec<FunctionId>);

impl FunctionIndices {
    const NAME: &str = "wasm-minify.function-indices";
}

impl CustomSection for FunctionIndices {
    fn name(&self) -> &str {
        Self::NAME
    }
    fn data(&self, indices: &IdsToIndices) -> Cow<'_, [u8]> {
        self.0
            .iter()
            .flat_map(|&id| indices.get_func_index(id).to_le_bytes())
            .collect()
    }
}

/// Emit the module once and read each function body back.
pub fn encode_functions(m: &mut Module) -> Encoded {
    let imported = m.imports.iter().filter_map(|i| match i.kind {
        ImportKind::Function(id) => Some(id),
        _ => None,
    });
    let mut ids: Vec<FunctionId> = imported.collect();
    let imported = ids.len();
    ids.extend(local_ids(m));
    // Emitting changes the module: it takes the custom sections, and adds an
    // element segment declaring the functions `ref.func` refers to, which
    // would keep them alive after their last reference is gone. Undo both.
    let customs = std::mem::take(&mut m.customs);
    m.customs.add(FunctionIndices(ids.clone()));
    let elements: HashSet<_> = m.elements.iter().map(|e| e.id()).collect();
    let wasm = m.emit_wasm();
    m.customs = customs;
    let declared: Vec<_> = m
        .elements
        .iter()
        .map(|e| e.id())
        .filter(|e| !elements.contains(e))
        .collect();
    for e in declared {
        m.elements.delete(e);
    }

    let mut types = Vec::new();
    let mut bodies = Vec::new();
    let mut indices = Vec::new();
    for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
        match payload.expect("walrus emitted an invalid module") {
            wasmparser::Payload::FunctionSection(s) => {
                types.extend(s.into_iter().map(|t| t.unwrap()))
            }
            wasmparser::Payload::CodeSectionEntry(b) => bodies.push(wasm[b.range()].to_vec()),
            wasmparser::Payload::CustomSection(c) if c.name() == FunctionIndices::NAME => {
                let (words, _) = c.data().as_chunks();
                indices.extend(words.iter().map(|&w| u32::from_le_bytes(w)));
            }
            _ => {}
        }
    }
    assert_eq!(indices.len(), ids.len(), "walrus emitted the indices once");
    let mut out = Encoded {
        bodies: HashMap::default(),
        index: HashMap::default(),
    };
    for (id, index) in ids.into_iter().zip(indices) {
        out.index.insert(id, index);
        // Imported functions come first in the index space.
        if let Some(k) = (index as usize).checked_sub(imported) {
            out.bodies
                .insert(id, (types[k], std::mem::take(&mut bodies[k])));
        }
    }
    out
}

/// The most locals, parameters included, that validators accept in one
/// function. A pass that adds locals must stay within it.
pub const MAX_LOCALS: usize = 50_000;

/// How many of `want` new locals the function can take. It is emitted with
/// its parameters and every other local its body mentions.
pub fn locals_that_fit(f: &LocalFunction, want: usize) -> usize {
    let mut locals = f.args.clone();
    let mut stack = vec![f.entry_block()];
    while let Some(s) = stack.pop() {
        for (i, _) in &f.block(s).instrs {
            locals.extend(crate::passes::inline::local_of(i));
            stack.extend(crate::passes::inline::children(i));
        }
    }
    // Nearly always the mentions alone are few enough.
    if locals.len() + want > MAX_LOCALS {
        locals.sort_unstable();
        locals.dedup();
    }
    want.min(MAX_LOCALS.saturating_sub(locals.len()))
}

/// The deepest nesting of blocks that the walkers that recurse once per level
/// follow, so that they do not run out of stack. Compiled code stays far
/// below it; a pass with such a walker leaves deeper functions alone.
pub const MAX_NESTING: usize = 500;

/// Whether the function nests blocks deeper than [`MAX_NESTING`].
pub fn too_deep(f: &LocalFunction) -> bool {
    let mut stack = vec![(f.entry_block(), 0)];
    while let Some((s, depth)) = stack.pop() {
        if depth > MAX_NESTING {
            return true;
        }
        for (i, _) in &f.block(s).instrs {
            stack.extend(
                crate::passes::inline::children(i)
                    .into_iter()
                    .map(|c| (c, depth + 1)),
            );
        }
    }
    false
}

/// A stand-in for an instruction that is equal for equal instructions, which
/// walrus's own type cannot be compared for. Not for instructions that hold
/// others.
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Key {
    LocalGet(LocalId),
    LocalSet(LocalId),
    LocalTee(LocalId),
    Call(FunctionId),
    /// The type and the bits: floats that are equal may differ, and NaNs that
    /// print alike may too.
    Const(u8, u128),
    /// The debug output, where ids are unique within the module.
    Other(String),
}

impl Key {
    pub fn of(i: &Instr) -> Key {
        match i {
            Instr::LocalGet(x) => Key::LocalGet(x.local),
            Instr::LocalSet(x) => Key::LocalSet(x.local),
            Instr::LocalTee(x) => Key::LocalTee(x.local),
            Instr::Call(c) => Key::Call(c.func),
            Instr::Const(c) => match c.value {
                Value::I32(v) => Key::Const(0, v as u32 as u128),
                Value::I64(v) => Key::Const(1, v as u64 as u128),
                Value::F32(v) => Key::Const(2, v.to_bits() as u128),
                Value::F64(v) => Key::Const(3, v.to_bits() as u128),
                Value::V128(v) => Key::Const(4, v),
            },
            other => Key::Other(format!("{other:?}")),
        }
    }
}

/// Unsigned LEB128 length of `v`.
pub fn leb_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}
