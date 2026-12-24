// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! The CLI accepts `wasm-opt` command lines.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

/// `(module (func (export "f") (result i32) i32.const 7))`, plus an unused
/// function that the pipeline removes.
const MODULE: &[u8] = b"\0asm\x01\0\0\0\
    \x01\x05\x01\x60\0\x01\x7f\
    \x03\x03\x02\0\0\
    \x07\x05\x01\x01f\0\0\
    \x0a\x0b\x02\x04\0\x41\x07\x0b\x04\0\x41\x08\x0b";

/// An empty directory with the module as `in.wasm`.
fn dir(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("in.wasm"), MODULE).unwrap();
    dir
}

/// Run the CLI in `dir` with the module on stdin.
fn run(dir: &PathBuf, args: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_wasm-minify"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Fails when the child exits without reading it.
    let _ = child.stdin.take().unwrap().write_all(MODULE);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{args:?}: {out:?}");
    out
}

/// What the default pipeline makes of the module.
fn expected(dir: &PathBuf) -> Vec<u8> {
    run(dir, &["in.wasm", "-o", "expected.wasm"]);
    let wasm = std::fs::read(dir.join("expected.wasm")).unwrap();
    assert!(wasm.starts_with(b"\0asm") && wasm != MODULE);
    wasm
}

#[test]
fn wasm_opt_options_change_nothing() {
    let dir = dir("options");
    let expected = expected(&dir);
    for args in [
        // What worker-build runs.
        "in.wasm -o out.wasm -O --debuginfo --enable-mutable-globals --enable-sign-ext \
         --enable-nontrapping-float-to-int --enable-bulk-memory --enable-multivalue \
         --enable-reference-types --enable-exception-handling",
        "in.wasm -o out.wasm --all-features -O3",
        "-Oz -g -all -c in.wasm --output=out.wasm",
        "in.wasm -o=out.wasm -q -q",
        // Options whose value is the next argument.
        "--pass-arg a@b -pa c@d -ol 3 -s 2 -sp vacuum -osm out.map -osu url in.wasm -o out.wasm",
        "--optimize-level=3 --shrink-level 1 -ocimfs 10 in.wasm --output out.wasm",
        // Passes, with and without an argument, and an unknown option.
        "in.wasm --coalesce-locals --inlining --extract-function=f --no-such-option -o out.wasm",
        "in.wasm --translate-to-exnref --translate-to-exnref --emit-exnref -o out.wasm",
        // Attached values, which only clap reads.
        "in.wasm -oout.wasm",
        "in.wasm -qo out.wasm",
        // stdin.
        "-O3 -o out.wasm",
        "- -o out.wasm",
    ] {
        run(&dir, &args.split_whitespace().collect::<Vec<_>>());
        let out = std::fs::read(dir.join("out.wasm")).unwrap_or_else(|e| panic!("{args}: {e}"));
        assert_eq!(out, expected, "{args}");
        std::fs::remove_file(dir.join("out.wasm")).unwrap();
    }
}

#[test]
fn output_elsewhere() {
    let dir = dir("output");
    let expected = expected(&dir);
    assert_eq!(run(&dir, &["in.wasm", "-O", "-o", "-"]).stdout, expected);

    // A value is a value, even when it looks like an option.
    run(&dir, &["in.wasm", "-o", "-odd.wasm"]);
    assert_eq!(std::fs::read(dir.join("-odd.wasm")).unwrap(), expected);

    // Without `-o`, `wasm-opt` writes nothing and succeeds.
    let out = run(&dir, &["in.wasm", "-O"]);
    assert!(out.stdout.is_empty());
    assert_eq!(std::fs::read(dir.join("in.wasm")).unwrap(), MODULE);

    run(&dir, &["in.wasm", "-O", "-o", "in.wasm"]);
    assert_eq!(std::fs::read(dir.join("in.wasm")).unwrap(), expected);
}

#[test]
fn ignored_options_are_listed() {
    let dir = dir("listed");
    let args = ["in.wasm", "-O3", "-ol", "2", "-o", "out.wasm"];
    let stderr = |args: &[&str]| String::from_utf8(run(&dir, args).stderr).unwrap();
    assert!(stderr(&args).contains("ignored options: -O3 -ol=2\n"));
    assert_eq!(stderr(&[&args[..], &["--quiet"]].concat()), "");
}
