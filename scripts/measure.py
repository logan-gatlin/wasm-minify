# Copyright (c) 2026 Cloudflare, Inc.
# Licensed under the Apache 2.0 license found in the LICENSE file or at:
#     https://opensource.org/licenses/Apache-2.0

"""Measure wasm-minify against wasm-opt over the corpus.

usage: python3 -I scripts/measure.py [size|passes|time ...] [--profile small|fast]

Needs `cargo build --release` and the modules scripts/corpus.py builds. Each
part prints a table and stores its numbers in corpus/results.json, which
scripts/charts.py draws the README's charts from:

    size     size without the name section, which ships separately, against the
             unoptimized module and wasm-opt's; also after gzip
    passes   how much larger modules get when one pass is left out
    time     run time of both tools, one file at a time (median of 3 runs)

With no part named, all three run. Every output is validated with wasm-tools.
"""
import argparse, gzip, json, os, statistics as st, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus import BUILD, CORPUS, HERE, PROFILES, WASM_OPT, WASM_OPT_FLAGS, WASM_TOOLS_BIN

BIN = f"{HERE}/target/release/wasm-minify"
RESULTS = f"{CORPUS}/results.json"
# Pass::DEFAULT, in order.
PIPELINE = ["dead-slots", "memory-packing", "thunks", "dedupe", "merge-similar", "addr-cse", "inline", "fold-tails",
            "branches", "fold-branches", "redundant-sets", "const-hoist", "block-results", "stackify",
            "coalesce-locals", "stackify"]
RUNS = 3


def shipped(path):
    """[size, gzipped size] of the module without its name section."""
    with tempfile.NamedTemporaryFile(suffix=".wasm") as t:
        subprocess.run([WASM_TOOLS_BIN, "strip", "-d", "^name$", path, "-o", t.name], check=True)
        data = open(t.name, "rb").read()
    return [len(data), len(gzip.compress(data, 9, mtime=0))]


def minify(src, args):
    with tempfile.NamedTemporaryFile(suffix=".wasm") as t:
        subprocess.run([BIN, src, "-o", t.name, "-q", *args], check=True)
        subprocess.run([WASM_TOOLS_BIN, "validate", "--features", "all", t.name], check=True)
        return shipped(t.name)


def without():
    """The command line that leaves each pass out."""
    out = {}
    for i, name in enumerate(PIPELINE):
        rest = PIPELINE[:i] + PIPELINE[i + 1:]
        label = f"{name} ({PIPELINE[:i].count(name) + 1})" if PIPELINE.count(name) > 1 else name
        out[label] = ["--passes", ",".join(rest)]
    out["reorder"] = ["--no-reorder"]
    return out


def measure(modules, configs):
    jobs = [(m, c) for m in modules for c in configs]

    def one(job):
        (profile, name), c = job
        folder = f"{BUILD}/{profile}/{name}"
        if c in ("none", "opt"):
            return shipped(f"{folder}/{c}.wasm")
        return minify(f"{folder}/none.wasm", configs[c])

    res = {}
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        for ((profile, name), c), r in zip(jobs, ex.map(one, jobs)):
            res.setdefault(profile, {}).setdefault(name, {})[c] = r
    return res


def pct(a, b):
    return (b / a - 1) * 100


def size(modules):
    res = measure(modules, {"none": None, "opt": None, "all": []})
    for profile, rows in res.items():
        rows = list(rows.values())
        wins = sum(r["all"][0] <= r["opt"][0] for r in rows)
        print(f"\n== {profile}: size, {len(rows)} projects; median change against the unoptimized module")
        for label, c in (("wasm-opt", "opt"), ("wasm-minify", "all")):
            raw, gz = (st.median(pct(r["none"][i], r[c][i]) for r in rows) for i in (0, 1))
            total = pct(sum(r["none"][0] for r in rows), sum(r[c][0] for r in rows))
            print(f"{label:12s} {raw:7.2f}%   all modules together {total:7.2f}%   gzipped {gz:+6.2f}%")
        print(f"wasm-minify's output is no larger on {wins}/{len(rows)}, "
              f"after gzip on {sum(r['all'][1] <= r['opt'][1] for r in rows)}/{len(rows)}")
        for name, r in res[profile].items():
            if r["all"][0] > r["opt"][0]:
                print(f"  larger on {name} by {r['all'][0] - r['opt'][0]} bytes")
    return res


def passes(modules):
    configs = without()
    res = measure(modules, {"none": None, "all": [], **configs})
    for profile, rows in res.items():
        rows = list(rows.values())
        print(f"\n== {profile}: growth when a pass is left out; median, in percentage points of the unoptimized module")
        for c in configs:
            raw, gz = (st.median((r[c][i] - r["all"][i]) / r["none"][i] * 100 for r in rows) for i in (0, 1))
            smaller = sum(r[c][0] < r["all"][0] for r in rows)
            changed = sum(r[c][0] != r["all"][0] for r in rows)
            print(f"{c:18s} {raw:+7.3f}   gzipped {gz:+7.3f}   changes {changed:2d}, smaller without it: {smaller}")
    return res


def timing(modules):
    res = {}
    for profile, name in modules:
        src = f"{BUILD}/{profile}/{name}/none.wasm"
        with tempfile.NamedTemporaryFile(suffix=".wasm") as t:
            cmds = {"opt": [WASM_OPT, src, "-o", t.name, PROFILES[profile][1], *WASM_OPT_FLAGS],
                    "all": [BIN, src, "-o", t.name, "-q"]}
            took = {c: [] for c in cmds}
            for _ in range(RUNS):
                for c, cmd in cmds.items():
                    start = time.perf_counter()
                    subprocess.run(cmd, check=True)
                    took[c].append(time.perf_counter() - start)
        res.setdefault(profile, {})[name] = {c: st.median(v) for c, v in took.items()}
    for profile, rows in res.items():
        opt, ours = (sum(r[c] for r in rows.values()) for c in ("opt", "all"))
        ratio = st.median(r["all"] / r["opt"] for r in rows.values())
        print(f"\n== {profile}: time, {len(rows)} projects, one at a time on {os.cpu_count()} cores")
        print(f"wasm-opt {opt:.1f} s, wasm-minify {ours:.1f} s: {opt / ours:.1f}x faster; "
              f"the median project takes {ratio:.2f}x as long")
    return res


def main():
    parts = {"size": size, "passes": passes, "time": timing}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", help="size, passes or time")
    ap.add_argument("--profile", choices=PROFILES)
    a = ap.parse_args()
    if unknown := set(a.parts) - set(parts):
        ap.error(f"unknown part {', '.join(unknown)}")
    projects = [p["id"] for p in json.load(open(f"{CORPUS}/sources.json"))["projects"]]
    modules = [(f, p) for f in PROFILES if a.profile in (None, f) for p in projects]
    results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    for part in a.parts or parts:
        results.setdefault(part, {}).update(parts[part](modules))
        json.dump(results, open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    main()
