// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! wasm-minify: the size-reducing parts of `wasm-opt -Oz`, as walrus passes.
//!
//! Usage: wasm-minify IN.wasm -o OUT.wasm [--passes a,b,c] [--translate-to-exnref] [--no-reorder] [--quiet]
//! (`--help` lists every option and pass.)
//!
//! With no `--passes`, the default pipeline runs. `--passes none` only
//! round-trips the module through walrus (the baseline for measurements).
//! The module is emitted with its most-used functions first (see
//! [`wasm_minify::most_used_first`]); `--no-reorder` keeps walrus's order.
//! `--translate-to-exnref` first rewrites legacy exception handling as
//! `try_table`/`throw_ref` (see [`wasm_minify::passes::exnref`]).
//!
//! It can stand in for `wasm-opt`: it reads and writes the same files (stdin
//! and stdout included) and ignores the options it doesn't have.

mod wasm_opt;

use anyhow::{Context, Result};
use clap::builder::PossibleValuesParser;
use clap::{CommandFactory, Parser};
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use wasm_minify::Pass;

/// The passes allocate many small vectors on every thread, which this does
/// faster than the system allocator (about 1.25× over a whole run).
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// The size-reducing parts of `wasm-opt -Oz`, as walrus passes.
///
/// Can be used in place of `wasm-opt`: options it doesn't have are ignored.
#[derive(Parser)]
#[command(version, args_override_self = true)]
struct Args {
    /// Module to shrink; `-` is stdin.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Where to write the result; `-` is stdout. Without it, nothing is
    /// written.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Passes to run, in order, instead of the default pipeline. `none` only
    /// round-trips the module through walrus.
    #[arg(long, value_delimiter = ',', value_parser = pass_names())]
    passes: Option<Vec<String>>,
    /// Rewrite legacy exception handling (`try`, `delegate`, `rethrow`) as
    /// `try_table` and `throw_ref` before the other passes.
    // The aliases are wasm-opt's other names for it.
    #[arg(long, aliases = ["translate-to-new-eh", "emit-exnref", "experimental-new-eh"])]
    translate_to_exnref: bool,
    /// Keep walrus's function order (largest first).
    #[arg(long)]
    no_reorder: bool,
    /// Do not print per-pass timings and stats.
    #[arg(short, long)]
    quiet: bool,
}

/// Every pass name, plus `none`.
fn pass_names() -> PossibleValuesParser {
    let mut names: Vec<&str> = Pass::ALL.iter().map(|p| p.name()).collect();
    names.sort_unstable();
    names.push("none");
    PossibleValuesParser::new(names)
}

fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    if path == Path::new("-") {
        let mut wasm = Vec::new();
        std::io::stdin().read_to_end(&mut wasm)?;
        Ok(wasm)
    } else {
        std::fs::read(path)
    }
}

fn write(path: &Path, wasm: &[u8]) -> std::io::Result<()> {
    if path == Path::new("-") {
        let mut stdout = std::io::stdout();
        stdout.write_all(wasm)?;
        stdout.flush()
    } else {
        std::fs::write(path, wasm)
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os();
    let program = args.next().unwrap_or_else(|| "wasm-minify".into());
    let (known, ignored) = wasm_opt::split_args(&mut Args::command(), args);
    let Args {
        input,
        output,
        passes: list,
        translate_to_exnref,
        no_reorder,
        quiet,
    } = Args::parse_from(std::iter::once(program).chain(known));
    if !quiet && !ignored.is_empty() {
        let ignored = ignored.join(&OsString::from(" "));
        eprintln!("ignored options: {}", ignored.display());
    }
    let wasm = read(&input).with_context(|| format!("reading {}", input.display()))?;
    let mut config = walrus::ModuleConfig::new();
    let reorder = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    if !no_reorder {
        let record = reorder.clone();
        config.function_order(move |m, functions| {
            let t = Instant::now();
            let saved = wasm_minify::most_used_first(m, functions);
            record[0].store(saved, Ordering::Relaxed);
            record[1].store(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        });
    }
    let mut m = config.parse(&wasm).context("parsing module")?;

    let mut passes: Vec<Pass> = match list {
        None => Pass::DEFAULT.to_vec(),
        Some(l) => l
            .iter()
            .filter(|p| *p != "none")
            .map(|p| p.parse())
            .collect::<Result<_, _>>()?,
    };
    if translate_to_exnref {
        passes.insert(0, Pass::TranslateToExnref);
    }
    wasm_minify::gc(&mut m);
    for pass in passes {
        let t = Instant::now();
        let stats = pass.run(&mut m);
        if !quiet {
            eprintln!(
                "{:16} {:>7.1} ms  {stats}",
                pass.name(),
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }
    wasm_minify::gc(&mut m);
    let out = m.emit_wasm();
    if !no_reorder && !quiet {
        eprintln!(
            "{:16} {:>7.1} ms  saved {} bytes of function indices",
            "reorder",
            reorder[1].load(Ordering::Relaxed) as f64 / 1e6,
            reorder[0].load(Ordering::Relaxed),
        );
    }
    if !quiet {
        eprintln!(
            "{} -> {} bytes ({:+.2}%)",
            wasm.len(),
            out.len(),
            (out.len() as f64 / wasm.len() as f64 - 1.0) * 100.0
        );
    }
    match output {
        Some(output) => {
            write(&output, &out).with_context(|| format!("writing {}", output.display()))?;
        }
        None => eprintln!("warning: no output file specified, not emitting output"),
    }
    Ok(())
}
