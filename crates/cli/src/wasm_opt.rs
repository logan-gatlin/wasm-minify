// Copyright (c) 2026 Cloudflare, Inc.
// Licensed under the Apache 2.0 license found in the LICENSE file or at:
//     https://opensource.org/licenses/Apache-2.0

//! Accepts `wasm-opt` command lines, so that wasm-minify can take its place
//! (for example as worker-build's `WASM_OPT_BIN`).

use std::ffi::OsString;

/// The `wasm-opt` options (as of version 133) whose value may be the next
/// argument, without `--output`. Their values must not be mistaken for the
/// input file. All other options, passes included, only take one after a `=`.
const WITH_VALUE: &[&str] = &[
    "--fuzz-exec-second",
    "--extra-fuzz-command",
    "-efc",
    "--initial-fuzz",
    "-if",
    "--fuzz-import",
    "--emit-spec-wrapper",
    "--emit-wasm2c-wrapper",
    "-esw",
    "--input-source-map",
    "-ism",
    "--output-source-map",
    "-osm",
    "--output-source-map-url",
    "-osu",
    "--optimize-level",
    "-ol",
    "--shrink-level",
    "-s",
    "--always-inline-max-function-size",
    "-aimfs",
    "--flexible-inline-max-function-size",
    "-fimfs",
    "--one-caller-inline-max-function-size",
    "-ocimfs",
    "--inline-max-combined-binary-size",
    "-imcbs",
    "--partial-inlining-ifs",
    "-pii",
    "--skip-pass",
    "-sp",
    "--pass-arg",
    "-pa",
];

/// Split a command line (without the program name) into the arguments `cmd`
/// knows and the options it doesn't, which are to be ignored.
pub fn split_args(
    cmd: &mut clap::Command,
    args: impl IntoIterator<Item = OsString>,
) -> (Vec<OsString>, Vec<OsString>) {
    // Adds `--help` and `--version`.
    cmd.build();
    let (mut known, mut ignored) = (Vec::new(), Vec::new());
    let mut args = args.into_iter();
    while let Some(mut arg) = args.next() {
        let text = arg.to_string_lossy().into_owned();
        if text == "--" {
            known.push(arg);
            known.extend(args);
            break;
        }
        // `-` is stdin.
        if text == "-" || !text.starts_with('-') {
            known.push(arg);
            continue;
        }
        let (name, has_value) = match text.split_once('=') {
            Some((name, _)) => (name, true),
            None => (text.as_str(), false),
        };
        let ours = cmd.get_arguments().find(|a| is_named(a, name));
        let takes_next = !has_value
            && match ours {
                Some(a) => a.get_action().takes_values(),
                None => WITH_VALUE.contains(&name),
            };
        if takes_next && let Some(value) = args.next() {
            // Joined, because clap would take a value like `-x` for an option.
            arg.push("=");
            arg.push(value);
        }
        // clap also reads `-oFILE` and `-qo FILE`.
        let attached =
            (name.starts_with("-o") || name.starts_with("-qo")) && !WITH_VALUE.contains(&name);
        if ours.is_some() || attached {
            known.push(arg);
        } else {
            ignored.push(arg);
        }
    }
    (known, ignored)
}

/// Whether `name`, with its dashes, is one of `arg`'s names.
fn is_named(arg: &clap::Arg, name: &str) -> bool {
    if let Some(long) = name.strip_prefix("--") {
        arg.get_long() == Some(long)
            || arg
                .get_all_aliases()
                .is_some_and(|aliases| aliases.contains(&long))
    } else {
        arg.get_short()
            .is_some_and(|short| name.strip_prefix('-') == Some(short.to_string().as_str()))
    }
}
