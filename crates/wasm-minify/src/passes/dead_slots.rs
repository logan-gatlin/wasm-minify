// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Removing functions that nothing can call through the table they are in (a
//! part of binaryen's `remove-unused-module-elements`).
//!
//! A function in a table counts as used, whether or not anything calls it from
//! there. wasm-bindgen output has many that nothing does: glue for closures,
//! say, that only the generic code for taking a closure's address mentions.
//!
//! A `call_indirect` can only reach functions of the type it names; on any
//! other it traps. So when the only way to read a table is `call_indirect`,
//! a function in it is reachable only if some reachable function has a
//! `call_indirect` of its type. The slots of all others are pointed at one
//! small function of a type that nothing calls either, so a call that trapped
//! before still does.

use crate::passes::branches::children;
use crate::util::{HashMap, HashSet, expr_refs, par_map};
use walrus::ir::*;
use walrus::{
    ElementItems, ElementKind, ExportItem, FunctionBuilder, FunctionId, FunctionKind, GlobalKind,
    LocalFunction, Module, TableId, TypeId, ValType,
};

#[derive(Default, Debug)]
pub struct Stats {
    pub functions: usize,
}

/// The type of a function as far as it matters here. A `call_indirect` accepts
/// subtypes of the type it names. Those can only differ in reference types,
/// which are all the same (`None`) in this.
type Signature = (Vec<Option<ValType>>, Vec<Option<ValType>>);

fn signature(m: &Module, ty: TypeId) -> Signature {
    let coarse = |tys: &[ValType]| {
        tys.iter()
            .map(|&t| (!matches!(t, ValType::Ref(_))).then_some(t))
            .collect()
    };
    let ty = m.types.get(ty);
    (coarse(ty.params()), coarse(ty.results()))
}

/// The functions and tables one function uses.
#[derive(Default)]
struct Refs {
    functions: Vec<FunctionId>,
    /// Table and type of each `call_indirect`.
    indirect: Vec<(TableId, TypeId)>,
    /// Tables used in any other way.
    open: Vec<TableId>,
}

impl Refs {
    fn of(f: &LocalFunction) -> Refs {
        let mut refs = Refs::default();
        let mut stack = vec![f.entry_block()];
        while let Some(s) = stack.pop() {
            for (i, _) in &f.block(s).instrs {
                match i {
                    Instr::Call(c) => refs.functions.push(c.func),
                    Instr::ReturnCall(c) => refs.functions.push(c.func),
                    Instr::RefFunc(r) => refs.functions.push(r.func),
                    Instr::CallIndirect(c) => refs.indirect.push((c.table, c.ty)),
                    Instr::ReturnCallIndirect(c) => refs.indirect.push((c.table, c.ty)),
                    Instr::TableGet(t) => refs.open.push(t.table),
                    Instr::TableSet(t) => refs.open.push(t.table),
                    Instr::TableGrow(t) => refs.open.push(t.table),
                    Instr::TableFill(t) => refs.open.push(t.table),
                    Instr::TableInit(t) => refs.open.push(t.table),
                    Instr::TableCopy(t) => refs.open.extend([t.src, t.dst]),
                    _ => stack.extend(children(i)),
                }
            }
        }
        refs
    }
}

pub fn run(m: &mut Module) -> Stats {
    let refs: HashMap<FunctionId, Refs> = par_map(m, |_, f| Refs::of(f)).into_iter().collect();
    // Tables that something other than a `call_indirect` may read, and
    // functions that something other than a function may use.
    let mut open: HashSet<TableId> = refs.values().flat_map(|r| &r.open).copied().collect();
    let mut reached: Vec<FunctionId> = Vec::new();
    for t in m.tables.iter() {
        if t.import.is_some() || t.init.is_some() {
            open.insert(t.id());
        }
        reached.extend(t.init.iter().flat_map(expr_refs));
    }
    for e in m.exports.iter() {
        match e.item {
            ExportItem::Function(f) => reached.push(f),
            ExportItem::Table(t) => {
                open.insert(t);
            }
            _ => {}
        }
    }
    for g in m.globals.iter() {
        if let GlobalKind::Local(e) = &g.kind {
            reached.extend(expr_refs(e));
        }
    }
    reached.extend(m.start);

    // The functions in the remaining tables, by type. Items of any other
    // segment may end up anywhere.
    let mut slots: HashMap<(TableId, Signature), Vec<FunctionId>> = HashMap::default();
    for el in m.elements.iter() {
        match (&el.items, &el.kind) {
            (ElementItems::Functions(fs), ElementKind::Active { table, .. })
                if !open.contains(table) =>
            {
                for &f in fs {
                    let ty = signature(m, m.funcs.get(f).ty());
                    slots.entry((*table, ty)).or_default().push(f);
                }
            }
            (_, ElementKind::Declared) => {}
            (ElementItems::Functions(fs), _) => reached.extend(fs),
            (ElementItems::Expressions(_, es), _) => reached.extend(es.iter().flat_map(expr_refs)),
        }
    }

    let mut used: HashSet<FunctionId> = HashSet::default();
    while let Some(f) = reached.pop() {
        if !used.insert(f) {
            continue;
        }
        let Some(refs) = refs.get(&f) else {
            continue; // imported
        };
        reached.extend(&refs.functions);
        for &(table, ty) in &refs.indirect {
            // Once a type is called, all of its functions are used.
            reached.extend(
                slots
                    .remove(&(table, signature(m, ty)))
                    .into_iter()
                    .flatten(),
            );
        }
    }
    // What is left in `slots` has a type that nothing calls, but may be used
    // in another way.
    let dead: HashSet<FunctionId> = slots
        .values()
        .flatten()
        .copied()
        .filter(|f| !used.contains(f))
        .collect();
    // The function put in their place has a body of three bytes, and one more
    // each for its length and its type.
    let size = |f: &FunctionId| match &m.funcs.get(*f).kind {
        FunctionKind::Local(f) => crate::size::function(m, f, 1).1 + 2,
        _ => 5,
    };
    if dead.iter().map(size).sum::<usize>() <= 5 {
        return Stats::default();
    }
    let ty = |f: &FunctionId| m.types.get(m.funcs.get(*f).ty());
    let like = dead
        .iter()
        .min_by_key(|f| (ty(f).params().len(), **f))
        .unwrap();
    let (params, results) = (ty(like).params().to_vec(), ty(like).results().to_vec());
    let args = params.iter().map(|&t| m.locals.add(t)).collect();
    let mut b = FunctionBuilder::new(&mut m.types, &params, &results);
    b.func_body().unreachable();
    let stub = b.finish(args, &mut m.funcs);
    for el in m.elements.iter_mut() {
        if let (ElementItems::Functions(fs), ElementKind::Active { .. }) = (&mut el.items, &el.kind)
        {
            for f in fs.iter_mut().filter(|f| dead.contains(f)) {
                *f = stub;
            }
        }
    }
    // Now, so that no pass counts one of them as a caller.
    let before: Vec<FunctionId> = m.funcs.iter().map(|f| f.id()).collect();
    crate::gc(m);
    let after: HashSet<FunctionId> = m.funcs.iter().map(|f| f.id()).collect();
    let gone = before.iter().filter(|f| **f != stub && !after.contains(f));
    Stats {
        functions: gone.count(),
    }
}

#[cfg(test)]
mod tests {
    use crate::test_util::emit;
    use walrus::Module;

    /// How many functions of `(module …)` go.
    fn removed(body: &str) -> usize {
        let wasm = wat::parse_str(format!("(module {body})")).unwrap();
        let mut m = Module::from_buffer(&wasm).unwrap();
        let stats = super::run(&mut m);
        emit(&mut m);
        stats.functions
    }

    /// `$a` and `$b` are only in the table, and `$b` calls `$c`.
    const FUNCTIONS: &str = "
        (type $i (func (param i32) (result i32)))
        (type $l (func (param i64) (result i64)))
        (func $a (type $i) local.get 0  i32.const 1  i32.add)
        (func $b (type $l) local.get 0  call $c)
        (func $c (type $l) local.get 0  i64.const 1  i64.add)";

    #[test]
    fn removes_functions_of_a_type_that_nothing_calls() {
        let calls = |ty: &str, value: &str| {
            format!(
                "{FUNCTIONS} (table 2 funcref) (elem (i32.const 0) $a $b)
                 (func (export \"f\") {value}  i32.const 0  call_indirect (type ${ty})  drop)"
            )
        };
        assert_eq!(removed(&calls("i", "i32.const 0")), 2); // $b and $c
        assert_eq!(removed(&calls("l", "i64.const 0")), 1); // $a
    }

    #[test]
    fn a_call_from_an_unused_function_does_not_count() {
        let body = format!(
            "{FUNCTIONS} (table 3 funcref) (elem (i32.const 0) $a $b $d)
             (func $d (param f32)  i64.const 0  i32.const 1  call_indirect (type $l)  drop)
             (func (export \"f\")  i32.const 0  i32.const 0  call_indirect (type $i)  drop)"
        );
        assert_eq!(removed(&body), 3); // $b, $c and $d
    }

    #[test]
    fn keeps_what_the_table_shows_to_others() {
        for table in [
            "(table (export \"t\") 2 funcref) (elem (i32.const 0) $a $b)",
            "(import \"env\" \"t\" (table 2 funcref)) (elem (i32.const 0) $a $b)",
            "(table 2 funcref) (elem (i32.const 0) $a $b)
             (func (export \"f\") (result funcref)  i32.const 0  table.get 0)",
            "(table 2 funcref) (table $u (export \"u\") 2 funcref) (elem (i32.const 0) $a $b)
             (func (export \"f\")
               i32.const 0  i32.const 0  i32.const 2  table.copy $u 0)",
        ] {
            // Imports have to come first.
            assert_eq!(removed(&format!("{table} {FUNCTIONS}")), 0, "{table}");
        }
    }

    #[test]
    fn keeps_functions_used_in_another_way() {
        for other in [
            "(export \"b\" (func $b))",
            "(global (export \"g\") funcref (ref.func $b))",
            "(table (export \"u\") 1 funcref (ref.func $b))",
            "(table $u (export \"u\") 1 funcref) (elem (table $u) (i32.const 0) func $b)",
            "(func (export \"g\") (result funcref)  ref.func $b)",
        ] {
            let body = format!(
                "{FUNCTIONS} (table $t 2 funcref) (elem (table $t) (i32.const 0) func $a $b)
                 {other}"
            );
            assert_eq!(removed(&body), 1, "{other}"); // only $a
        }
    }

    #[test]
    fn a_call_reaches_functions_of_a_subtype() {
        let body = "
            (type $any (sub (func (result anyref))))
            (type $i31 (sub $any (func (result i31ref))))
            (func $a (type $i31)  i32.const 1  ref.i31)
            (table 1 funcref) (elem (i32.const 0) $a)
            (func (export \"f\") (result anyref)  i32.const 0  call_indirect (type $any))";
        assert_eq!(removed(body), 0);
    }
}
