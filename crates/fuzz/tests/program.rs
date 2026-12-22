// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Optimize a real program and check that it still does the same thing.
//!
//! Random modules miss bugs that only show in the shapes LLVM produces: a
//! pass that lost a write on a path out of a loop once passed thousands of
//! fuzz cases and broke most real programs. The program here is wasm-minify
//! itself (`crates/program`), and its input is its own module.

use std::path::{Path, PathBuf};
use std::process::Command;
use wasm_minify::Pass;
use wasmtime::{Config, Engine, Instance, Module, Store};

const TARGET: &str = "wasm32-unknown-unknown";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Whether the standard library for [`TARGET`] is installed. CI installs it,
/// so there a missing one is an error.
fn target_installed() -> bool {
    let out = Command::new(Path::new(env!("CARGO")).with_file_name("rustc"))
        .args(["--print", "target-libdir", "--target", TARGET])
        .output();
    let found =
        out.is_ok_and(|o| Path::new(String::from_utf8_lossy(&o.stdout).trim_end()).is_dir());
    assert!(
        found || std::env::var_os("CI").is_none(),
        "{TARGET} is not installed"
    );
    found
}

/// The program, compiled at `opt_level`.
fn build(opt_level: &str) -> Vec<u8> {
    // A target directory of its own, so that this does not wait for the
    // cargo that is running the test.
    let target = root().join(format!("target/program-{opt_level}"));
    let status = Command::new(env!("CARGO"))
        .args([
            "build",
            "--release",
            "--locked",
            "-p",
            "wasm-minify-program",
        ])
        .args(["--target", TARGET, "--target-dir"])
        .arg(&target)
        .env("CARGO_PROFILE_RELEASE_OPT_LEVEL", opt_level)
        // Flags for the host (a sanitizer, say) are not for this build.
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .current_dir(root())
        .status()
        .expect("cargo runs");
    assert!(status.success(), "building the program failed");
    std::fs::read(target.join(TARGET).join("release/wasm_minify_program.wasm")).unwrap()
}

/// What the program `wasm` makes of `input`, and the fuel that took. A broken
/// program may never finish, so it only gets `fuel`.
fn run(wasm: &[u8], input: &[u8], fuel: u64) -> wasmtime::Result<(Vec<u8>, u64)> {
    let engine = Engine::new(Config::new().consume_fuel(true))?;
    let mut store = Store::new(&engine, ());
    store.set_fuel(fuel)?;
    let module = Module::new(&engine, wasm)?;
    let instance = Instance::new(&mut store, &module, &[])?;
    let memory = instance.get_memory(&mut store, "memory").unwrap();
    let alloc = instance.get_typed_func::<u32, u32>(&mut store, "alloc")?;
    let main = instance.get_typed_func::<(u32, u32), u64>(&mut store, "run")?;
    let len = input.len() as u32;
    let at = alloc.call(&mut store, len)?;
    memory.write(&mut store, at as usize, input)?;
    let out = main.call(&mut store, (at, len))?;
    let (at, len) = ((out >> 32) as usize, out as u32 as usize);
    let out = memory.data(&store).get(at..at + len).unwrap_or_default();
    Ok((out.to_vec(), fuel - store.get_fuel()?))
}

fn check(opt_level: &str) {
    if !target_installed() {
        eprintln!("{TARGET} is not installed: skipping the real program");
        return;
    }
    let wasm = build(opt_level);
    // Without its names, the program is less text for itself to work through.
    let input = walrus::ModuleConfig::new()
        .generate_name_section(false)
        .parse(&wasm)
        .unwrap()
        .emit_wasm();
    let (expected, fuel) = run(&wasm, &input, u64::MAX).expect("the program runs");
    let same = |wasm: &[u8]| run(wasm, &input, 2 * fuel).is_ok_and(|(out, _)| out == expected);
    if same(&wasm_minify::shrink(&wasm).unwrap()) {
        return;
    }
    // Look for the pass after which it no longer works.
    let works_after = |passes: usize| {
        let mut m = walrus::Module::from_buffer(&wasm).unwrap();
        wasm_minify::gc(&mut m);
        for pass in &Pass::DEFAULT[..passes] {
            pass.run(&mut m);
        }
        wasm_minify::gc(&mut m);
        same(&m.emit_wasm())
    };
    let (mut good, mut bad) = (0, Pass::DEFAULT.len() + 1);
    while bad - good > 1 {
        let mid = (good + bad) / 2;
        *(if works_after(mid) {
            &mut good
        } else {
            &mut bad
        }) = mid;
    }
    match Pass::DEFAULT.get(good) {
        Some(pass) => panic!("{pass} (pass {bad} of the pipeline) broke the program"),
        None => panic!("function reordering broke the program"),
    }
}

#[test]
fn optimized_for_speed() {
    check("3");
}

#[test]
fn optimized_for_size() {
    check("z");
}
