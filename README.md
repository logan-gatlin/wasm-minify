# wasm-minify

A small, fast replacement for `wasm-opt`'s size optimizations, built on [walrus](https://github.com/wasm-bindgen/walrus) and aimed at Rust/wasm-bindgen output (Cloudflare Workers built with `worker-build`).

![Output size: wasm-minify vs wasm-opt](assets/size.svg)
![Run time: wasm-minify vs wasm-opt](assets/speed.svg)

Over 46 Rust Worker projects, wasm-minify's output is smaller than wasm-opt's on every one, in both profiles, and wasm-minify runs 5.8–9.5× faster:

| profile | size: wasm-opt | size: wasm-minify | wasm-minify ≤ wasm-opt | time: wasm-opt | time: wasm-minify |
|---|---|---|---|---|---|
| small (opt-level `z`, vs `wasm-opt -Oz`) | −9.01% | **−11.72%** | 46/46 | 60 s | **10.5 s** (5.8× faster) |
| fast (opt-level 3, vs `wasm-opt -O3`) | −9.23% | **−13.17%** | 46/46 | 118 s | **12.5 s** (9.5× faster) |

Sizes are the median change in module size against the unoptimized build, not counting the name section. The name section and debug info ship separately from the module, so no pass is tuned for them. Names are still kept and stay correct for the output, as `wasm-opt --debuginfo` keeps them, and the same code comes out whether or not the input has names. Times are for the whole corpus, one file at a time on a 16-core server, with wasm-opt 133; per project, the median run takes 0.22× as long as wasm-opt's on small and 0.16× on fast.

Version 0.1.4 was also run in workerd on an earlier corpus: the shrunk bundles returned the same responses as the originals, and runtime and startup time were unchanged. That has not been repeated for the passes added since (`dead-slots`, `dead-args`, `fold-branches` and `block-results`).

### Reproducing the numbers

[`corpus/sources.json`](corpus/sources.json) lists the projects: public repositories, each pinned to a commit, with the toolchain that builds it. These commands fetch and build them, measure, and redraw the charts:

```
python3 -I scripts/corpus.py build    # needs x86-64 Linux, git, rustup, clang and protoc
cargo build --release
python3 -I scripts/measure.py         # or just one part: size, passes or time
python3 -I scripts/charts.py
```

`corpus.py` runs the projects' build scripts, so use a machine where that is fine. It takes the same steps as `worker-build`, with pinned versions of every downloaded tool and the project's own lockfile (or one from `corpus/locks`), and compares the modules with the sizes and hashes in `corpus/modules.json`. 43 of the 46 projects come out byte-for-byte the same; argon2-sw, redirectionio and sqlsync differ in a few bytes from build to build, but not in size. clang is not pinned; the recorded modules used clang 18.

## Usage

```
cargo build --release
target/release/wasm-minify in.wasm -o out.wasm                       # default pipeline
target/release/wasm-minify in.wasm -o out.wasm --passes dedupe,inline
target/release/wasm-minify --help                                    # every option and pass
```

### In place of wasm-opt

The CLI also accepts `wasm-opt` command lines, so `worker-build` can use it instead:

```
export WASM_OPT_BIN=/path/to/wasm-minify
```

It reads and writes the same files as `wasm-opt` would. Options it doesn't have, such as `-O3` or `--enable-simd`, are ignored and listed on stderr (unless `--quiet` is given), and the default pipeline runs whatever the optimization level. The name section is kept even without `--debuginfo`. Input has to be binary, not text.

As a library:

```rust
// Bytes in, bytes out.
let out = wasm_minify::shrink(&wasm)?;

// Or one pass at a time on a walrus::Module, with stats.
use wasm_minify::Pass;
for pass in [Pass::Dedupe, Pass::Inline, Pass::Stackify] {
    let stats = pass.run(&mut module);
    println!("{pass}: {stats}");
}
```

## Passes

Below are the passes in pipeline order. The number after each pass is how much larger the median module, without its name section, gets when that pass is left out of the pipeline, in percentage points of the unoptimized module (small / fast profile). Leaving out any one pass makes no project smaller, except `inline` and the first `merge-similar` (see below).

### `dead-slots`
A function in a table counts as used even if nothing calls it from there, and wasm-bindgen output has many of those. When a table is only ever read by `call_indirect`, a function in it can only be reached by a `call_indirect` of its own type. This pass empties the slots of functions that no reachable `call_indirect` could call, so those functions and everything only they use disappear. Tables that are exported, imported or read in any other way are left alone. (0 / 0 at the median: it changes 9 of the 46 projects, by up to 0.10 / 0.12)

### `memory-packing`
Memory starts zeroed, so data segments don't need to store zero bytes. This pass trims them from the ends of each segment, and splits a segment wherever a run of zeros costs more than a new segment header. (1.28 / 1.03)

### `thunks`
Finds wrapper functions that only forward their arguments to another function (`local.get …; call $g`) and points their callers straight at `$g`, so the wrappers disappear. Unlike `inline`, it also redirects table slots and exports. (0.02 / 0.003)

### `dedupe`
Merges functions whose bodies are byte-for-byte identical, or become so once the functions they call are merged. That includes copies of functions that call themselves or each other. (2.23 / 2.01)

### `merge-similar`
Monomorphization leaves many copies of a function that differ only in their constants. This pass moves the shared body into one function that takes the constants as extra parameters, and each copy becomes a short call to it. It runs again after `inline`, because functions that call different copies of one function are only similar once those are inlined. (0.27 / 0.18 for the first run, 0.01 / 0.02 for the second; leaving out the first makes 1 small and 2 fast projects smaller)

### `dead-args`
Changes the signature of functions whose every call is known. A parameter that is never read goes, along with its arguments. So does one that gets the same constant at every call, which the function then uses itself, and a result that every caller drops. Like the other passes, it only does this where it makes the module smaller. (0.13 / 0.22)

### `addr-cse`
LLVM recomputes stack-frame addresses (`local.get $fp; i32.const 16; i32.add`) at every use. This pass computes each address once and keeps it in a local. It runs before `inline` and `fold-tails`, because it only sees a base defined at the top level of a function, and both of those passes nest code. (0.77 / 0.53)

### `inline`
Inlines functions that have a single call site, and small functions wherever inlining makes the module smaller. With a single call site it doesn't ask for a gain up front, because the passes after it usually find one, unless the caller would end up with more than 128 locals: from there on, a local's index takes two bytes. The size estimate counts only bytes that ship, so a removed function's name is not counted as a saving. (0.88 / 0.39; leaving it out makes 1 small and 3 fast projects smaller)

### `fold-tails`
Shares identical tails within a function, such as repeated panic or return sequences: one copy stays and the others branch to it. (0.15 / 0.41)

### `branches`
Simplifies control flow. It turns `block … br_if … end` into `if`, `if br end` into `br_if`, and `if … br` into `if … else`. Branches that lead to another branch jump straight to its target. Unused blocks are removed, as is code that can never run. (0.63 / 0.79)

### `fold-branches`
Shares the code that several paths run just before they branch to the same place, such as the arms of a `match` that all store a result or call the same destructor. One copy stays, behind the block they leave. It takes turns with `branches`, because each makes work for the other. (0.42 / 0.55)

### `redundant-sets`
Removes writes of a constant to a local that already holds that constant. (0.19 / 0.23)

### `const-hoist`
A multi-byte constant used many times in a function moves into a local, which is set once at the top of the function. Each use then becomes a two-byte `local.get`. (0.43 / 0.73)

### `block-results`
When every path to the end of a block or `if` writes the same local, the value stays on the stack as the block's result instead, and a single write behind the block replaces them all. `stackify` often removes that one too. (0.29 / 0.31)

### `stackify`
Leaves a value on the stack instead of writing it to a local and reading it straight back (`local.set $x … local.get $x`). It runs before and after `coalesce-locals`. (0.13 / 0.10 for the first run, 0.12 / 0.05 for the second)

### `coalesce-locals`
Lets locals whose live ranges don't overlap share one slot, and removes writes that are never read. (0.51 / 0.52)

### Function reordering
Decides the order walrus emits functions in, through its `function_order` hook, so DWARF stays valid. A function index costs one byte below 128 and two from 128, so the most-referenced functions get the one-byte indices. Turn it off with `--no-reorder` to keep walrus's order (largest first). (0.23 / 0.34)

### `translate-to-exnref` (opt-in)
Rewrites legacy exception handling (`try`, `catch`, `delegate`, `rethrow`) as `try_table` and `throw_ref`, the same job as binaryen's `--translate-to-exnref`. This is for runtimes such as workerd, which reject modules that mix the two encodings. It is not a size pass, and the output is slightly smaller than binaryen's translation. The CLI enables it with `--translate-to-exnref` and runs it before the other passes. It changes nothing in a module without legacy instructions.
