// Copyright (c) 2026 Cloudflare, Inc.
// Portions of this file are derived from Binaryen
// (https://github.com/WebAssembly/binaryen), Copyright WebAssembly Community
// Group participants, and have been modified.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Duplicate function elimination.
//!
//! Two functions with the same type and byte-identical encoded bodies behave
//! the same, so every reference to one can point at the other. Bodies are
//! compared in walrus's own encoding (locals become indices, labels become
//! depths), so no hand-written structural hash can drift from the IR.
//!
//! The bytes include call targets, so whether two functions are the same can
//! depend on whether their callees are. The pass starts by assuming the best:
//! functions whose bodies are equal apart from the functions they refer to are
//! put in one class. Then it splits every class whose members refer to
//! functions of different classes, until no class changes. What is left are the
//! largest classes in which all members do the same, given that the members of
//! every other class do. That includes functions that call themselves or each
//! other, which never look equal when merging starts from the callees.
//!
//! This is the job of binaryen's `duplicate-function-elimination`.

use crate::util::{HashMap, encode_functions, replace_functions};
use rayon::prelude::*;
use std::collections::hash_map::Entry;
use walrus::{FunctionId, Module};
use wasmparser::{BinaryReader, FunctionBody, Operator};

#[derive(Default, Debug)]
pub struct Stats {
    pub removed: usize,
    pub rounds: usize,
}

/// A body with its function references cut out, and those references in order.
struct Cut {
    ty: u32,
    bytes: Vec<u8>,
    refs: Vec<FunctionId>,
}

fn cut(ty: u32, body: &[u8], by_index: &HashMap<u32, FunctionId>) -> Option<Cut> {
    let fb = FunctionBody::new(BinaryReader::new(body, 0));
    let mut ops = fb.get_operators_reader().ok()?;
    let start = ops.original_position();
    let mut bytes = body[..start].to_vec();
    let mut refs = Vec::new();
    while !ops.eof() {
        let (op, at) = ops.read_with_offset().ok()?;
        let end = ops.original_position();
        match op {
            Operator::Call { function_index }
            | Operator::ReturnCall { function_index }
            | Operator::RefFunc { function_index } => {
                bytes.push(body[at]); // the one-byte opcode
                refs.push(*by_index.get(&function_index)?);
            }
            _ => bytes.extend_from_slice(&body[at..end]),
        }
    }
    Some(Cut { ty, bytes, refs })
}

/// The class of each function: equal for functions that do the same.
fn classes(cuts: &[(FunctionId, Cut)], rounds: &mut usize) -> Vec<usize> {
    let position: HashMap<FunctionId, usize> = cuts
        .iter()
        .enumerate()
        .map(|(n, (id, _))| (*id, n))
        .collect();
    // A class is named after its first member's position.
    let mut first: HashMap<(u32, &[u8]), usize> = HashMap::default();
    let mut class: Vec<usize> = cuts
        .iter()
        .enumerate()
        .map(|(n, (_, c))| *first.entry((c.ty, &c.bytes)).or_insert(n))
        .collect();
    loop {
        *rounds += 1;
        let mut size = vec![0usize; cuts.len()];
        for &c in &class {
            size[c] += 1;
        }
        // Splitting only makes new classes out of ones with several members.
        let shared: Vec<usize> = (0..cuts.len()).filter(|&n| size[class[n]] > 1).collect();
        // Functions without a class, such as imports, are only the same as
        // themselves.
        let refs = |n: usize| -> Vec<Result<usize, FunctionId>> {
            let class_of = |f| position.get(f).map(|&p| class[p]).ok_or(*f);
            cuts[n].1.refs.iter().map(class_of).collect()
        };
        let mut first: HashMap<(usize, Vec<Result<usize, FunctionId>>), usize> = HashMap::default();
        let split: Vec<(usize, usize)> = shared
            .iter()
            .map(|&n| (n, *first.entry((class[n], refs(n))).or_insert(n)))
            .filter(|&(n, new)| class[n] != new)
            .collect();
        if split.is_empty() {
            return class;
        }
        for (n, new) in split {
            class[n] = new;
        }
    }
}

pub fn run(m: &mut Module) -> Stats {
    let mut stats = Stats::default();
    let enc = encode_functions(m);
    let by_index: HashMap<u32, FunctionId> = enc.index.iter().map(|(&id, &i)| (i, id)).collect();
    // Keep the function that sorts first so the result is deterministic.
    let mut ids: Vec<FunctionId> = enc.bodies.keys().copied().collect();
    ids.sort();
    // A body that cannot be cut is never merged.
    let cuts: Vec<(FunctionId, Cut)> = ids
        .into_par_iter()
        .map(|id| {
            let (ty, body) = &enc.bodies[&id];
            (id, cut(*ty, body, &by_index))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .filter_map(|(id, c)| Some((id, c?)))
        .collect();

    let class = classes(&cuts, &mut stats.rounds);
    // Duplicate -> the function to keep, the first one of the class.
    let mut kept: HashMap<usize, FunctionId> = HashMap::default();
    let mut map: HashMap<FunctionId, FunctionId> = HashMap::default();
    for ((id, _), class) in cuts.iter().zip(class) {
        match kept.entry(class) {
            Entry::Occupied(keep) => {
                map.insert(*id, *keep.get());
            }
            Entry::Vacant(new) => {
                new.insert(*id);
            }
        }
    }
    stats.removed = map.len();
    replace_functions(m, &map);
    for &dup in map.keys() {
        m.funcs.delete(dup);
    }
    stats
}

#[cfg(test)]
mod tests {
    use crate::test_util::emit;
    use walrus::Module;

    /// How many functions `wat` loses.
    fn removed(wat: &str) -> usize {
        let wasm = wat::parse_str(wat).unwrap();
        let mut m = Module::from_buffer(&wasm).unwrap();
        let before = m.funcs.iter().count();
        let stats = super::run(&mut m);
        assert_eq!(before - m.funcs.iter().count(), stats.removed);
        emit(&mut m);
        stats.removed
    }

    #[test]
    fn callers_of_duplicates_are_duplicates() {
        let wat = "(module
            (func $a (result i32) i32.const 7)
            (func $b (result i32) i32.const 7)
            (func (export \"a\") (result i32) call $a  i32.const 1  i32.add)
            (func (export \"b\") (result i32) call $b  i32.const 1  i32.add))";
        assert_eq!(removed(wat), 2);
    }

    #[test]
    fn functions_that_call_themselves() {
        let f = |name: &str, step: i32| {
            format!(
                "(func ${name} (export \"{name}\") (param i32) (result i32)
                   local.get 0  i32.eqz  if  i32.const 0  return  end
                   local.get 0  i32.const {step}  i32.sub  call ${name})"
            )
        };
        let wat = format!("(module {} {} {})", f("a", 1), f("b", 1), f("c", 2));
        assert_eq!(removed(&wat), 1);
    }

    #[test]
    fn functions_that_call_each_other() {
        let pair = |a: &str, b: &str, end: i32| {
            format!(
                "(func ${a} (export \"{a}\") (param i32) (result i32)
                   local.get 0  i32.eqz  if  i32.const {end}  return  end
                   local.get 0  i32.const 1  i32.sub  call ${b})
                 (func ${b} (export \"{b}\") (param i32) (result i32)
                   local.get 0  i32.const 3  i32.div_u  call ${a})"
            )
        };
        let twins = format!("(module {} {})", pair("a", "b", 0), pair("c", "d", 0));
        assert_eq!(removed(&twins), 2);
        // `$b` and `$d` only differ in what the functions they call do.
        let different = format!("(module {} {})", pair("a", "b", 0), pair("c", "d", 1));
        assert_eq!(removed(&different), 0);
    }

    #[test]
    fn callers_of_different_imports_stay_apart() {
        let wat = "(module
            (import \"env\" \"a\" (func $a))
            (import \"env\" \"b\" (func $b))
            (func (export \"a\") call $a)
            (func (export \"b\") call $b))";
        assert_eq!(removed(wat), 0);
    }
}
