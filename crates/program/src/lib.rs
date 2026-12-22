// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! wasm-minify as a WebAssembly module, for `crates/fuzz/tests/program.rs`.
//!
//! The fuzzer's modules are random and small. This one is what the optimizer
//! is for: a megabyte or two of Rust compiled by LLVM, with the loops, merged
//! exits and phis that random modules rarely have.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

/// Memory for the host to write `run`'s input to.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr()
}

/// Work on the module at `ptr`. Returns the address and length of the output,
/// as the high and low halves of an `i64`.
///
/// # Safety
/// `ptr` must come from [`alloc`]`(len)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn run(ptr: *mut u8, len: usize) -> u64 {
    let wasm = unsafe { Vec::from_raw_parts(ptr, len, len) };
    let mut out = Vec::new();
    out.extend(numbers(&wasm).into_bytes());
    out.extend(words(&wasm).into_bytes());
    let small = wasm_minify::shrink(&wasm).expect("the input parses");
    // To text and back exercises a formatter, a lexer and a parser.
    let text = wasmprinter::print_bytes(&small).expect("the output prints");
    let again = wat::parse_str(&text).expect("the text parses");
    out.extend(&small);
    out.extend(text.into_bytes());
    out.extend(again);
    let out = Box::leak(out.into_boxed_slice());
    (out.as_ptr() as u64) << 32 | out.len() as u64
}

/// Arithmetic of every width, float formatting and parsing, and sorting, over
/// numbers read from `bytes`.
fn numbers(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut floats = Vec::new();
    let (mut sum, mut product) = (0i64, 1u128);
    for chunk in bytes.as_chunks().0.iter().step_by(97).take(4000) {
        let n = i64::from_le_bytes(*chunk);
        let d = (n >> 32) as i32 | 1;
        sum = sum
            .wrapping_add(n / i64::from(d))
            .rotate_left(n as u32 & 63)
            ^ (n % i64::from(d));
        product = product.wrapping_mul(n as u128 | 1) ^ (product >> 61);
        let x = f64::from_bits(n as u64);
        if x.is_finite() {
            floats.push(x);
            floats.push(f64::from((n as i32) >> 7) / f64::from(d));
        }
    }
    floats.sort_by(f64::total_cmp);
    for x in floats.iter().step_by(3) {
        let text = format!("{x:?}");
        let back: f64 = text.parse().unwrap();
        writeln!(
            out,
            "{text} {:.3e} {} {}",
            x,
            back == *x,
            (x.abs().sqrt().floor() as u64).leading_zeros()
        )
        .unwrap();
    }
    writeln!(out, "{sum} {product} {}", (sum as f32).to_bits()).unwrap();
    out
}

/// String and map work over the printable runs in `bytes`.
fn words(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(&bytes[bytes.len() / 2..]);
    let mut count: HashMap<String, usize> = HashMap::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.chars().count() > 2 {
            *count.entry(word.to_uppercase()).or_default() += 1;
        }
    }
    let mut by_count: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (word, n) in count {
        by_count.entry(n).or_default().push(word);
    }
    let mut out = String::new();
    for (n, mut words) in by_count.into_iter().rev().take(200) {
        words.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| b.cmp(a)));
        words.truncate(20);
        writeln!(out, "{n:>6}: {}", words.join(", ")).unwrap();
    }
    out
}
