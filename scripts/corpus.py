# Copyright (c) 2026 Cloudflare, Inc.
# Licensed under the Apache 2.0 license found in the LICENSE file or at:
#     https://opensource.org/licenses/Apache-2.0

"""Build the benchmark corpus from corpus/sources.json.

usage: python3 -I scripts/corpus.py [build|lock] [--only id,id] [--jobs N] [--record]

Each project is fetched from GitHub at a pinned commit and built twice, with
opt-level 3 (the `fast` profile) and `z` (`small`); the project's other release
settings stay as they are. The steps and flags are worker-build's: cargo, the
wasm-bindgen CLI matching the project's lockfile, then wasm-opt. The results are

    corpus/build/<profile>/<id>/none.wasm   before wasm-opt
    corpus/build/<profile>/<id>/opt.wasm    after `wasm-opt -O3` or `-Oz`

A project without its own Cargo.lock uses corpus/locks/<id>.lock, which `lock`
creates. corpus/modules.json has the size and sha256 of every none.wasm; `build`
reports the ones that differ, and `--record` rewrites it. argon2-sw, redirectionio
and sqlsync get different bytes, but the same size, on every build.

Building runs the projects' build scripts, so treat it like running their code.
Needs an x86-64 Linux host with git, rustup, clang (for C dependencies) and
protoc. Everything else is downloaded to corpus/tools.
"""
import argparse, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = f"{HERE}/corpus"
TOOLS = f"{CORPUS}/tools"
BUILD = f"{CORPUS}/build"
# Outside the repository, so that cargo doesn't take its workspace or config for
# the projects' own. The path is the same on every machine because some crates
# hash the path of their source, or of cargo's home, into the module.
WORK = "/var/tmp/wasm-minify-corpus"
CARGO_HOME = f"{WORK}/cargo"
TARGET = "wasm32-unknown-unknown"
PROFILES = {"fast": ("3", "-O3"), "small": ("z", "-Oz")}
BINARYEN = "133"
BINARYEN_SHA256 = "2dc9c7813f5375db93d96ead4b78222fcc3e2677bbb832297af4797782a37489"
WASM_TOOLS = "1.264.0"
WASM_TOOLS_SHA256 = "cd8f0476b2cf39b5ea938b1617cfd26b288323049ba623db111b49da718fd4a1"
WASM_OPT = f"{TOOLS}/binaryen-version_{BINARYEN}/bin/wasm-opt"
WASM_TOOLS_BIN = f"{TOOLS}/wasm-tools-{WASM_TOOLS}-x86_64-linux/wasm-tools"
# The features worker-build enables.
WASM_OPT_FLAGS = ["--debuginfo"] + [f"--enable-{f}" for f in (
    "mutable-globals", "sign-ext", "nontrapping-float-to-int", "bulk-memory",
    "multivalue", "reference-types", "exception-handling")]
download_lock = Lock()


# Submodules may use SSH URLs, which need a GitHub account.
os.environ.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf",
                  GIT_CONFIG_VALUE_0="git@github.com:", GIT_TERMINAL_PROMPT="0")


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:4])}: exit {r.returncode}\n{r.stdout[-3000:]}")
    return r.stdout


def download(url, folder, sha256=None):
    """Unpack the .tar.gz at `url`, whose top level is `folder`, into corpus/tools."""
    with download_lock:
        if os.path.isdir(f"{TOOLS}/{folder}"):
            return
        os.makedirs(TOOLS, exist_ok=True)
        data = urllib.request.urlopen(url, timeout=300).read()
        if sha256 and hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{url} has the wrong sha256")
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            t.extractall(TOOLS, filter="data")


def tools():
    base = "https://github.com"
    download(f"{base}/WebAssembly/binaryen/releases/download/version_{BINARYEN}/binaryen-version_{BINARYEN}-x86_64-linux.tar.gz",
             f"binaryen-version_{BINARYEN}", BINARYEN_SHA256)
    download(f"{base}/bytecodealliance/wasm-tools/releases/download/v{WASM_TOOLS}/wasm-tools-{WASM_TOOLS}-x86_64-linux.tar.gz",
             f"wasm-tools-{WASM_TOOLS}-x86_64-linux", WASM_TOOLS_SHA256)


def wasm_bindgen(version):
    name = f"wasm-bindgen-{version}-x86_64-unknown-linux-musl"
    download(f"https://github.com/wasm-bindgen/wasm-bindgen/releases/download/{version}/{name}.tar.gz", name)
    return f"{TOOLS}/{name}/wasm-bindgen"


def render(folder, values):
    """Fill in a cargo-generate template, with every option off."""
    for d, _, files in os.walk(folder):
        for f in files:
            path = f"{d}/{f}"
            try:
                text = open(path, encoding="utf-8").read()
            except UnicodeDecodeError:
                continue
            text = re.sub(r"{%\s*if.*?%}.*?{%\s*endif\s*%}", "", text, flags=re.S)
            for k, v in values.items():
                text = re.sub(r"{{\s*" + re.escape(k) + r"\s*}}", v, text)
            open(path, "w", encoding="utf-8").write(text)
            if f.endswith(".liquid"):
                os.rename(path, path.removesuffix(".liquid"))


def fetch(p):
    """Check the project out at its commit; returns the crate's folder."""
    src = f"{WORK}/src/{p['id']}"
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    run(["git", "init", "-q"], cwd=src)
    run(["git", "fetch", "-q", "--depth", "1", p["repo"], p["rev"]], cwd=src)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=src)
    if os.path.exists(f"{src}/.gitmodules"):
        run(["git", "submodule", "update", "-q", "--init", "--recursive", "--depth", "1"], cwd=src)
    crate = os.path.normpath(f"{src}/{p['path']}")
    if "template" in p:
        # Out of the repository, whose workspace doesn't include its templates.
        out = f"{WORK}/src/{p['id']}-app"
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(crate, out)
        render(out, p["template"])
        crate = out
    for old, new in p.get("patch", {}).items():
        path = f"{crate}/Cargo.toml"
        text = open(path).read()
        if old not in text:
            raise RuntimeError(f"Cargo.toml has no {old!r} to patch")
        open(path, "w").write(text.replace(old, new))
    return crate


def llvm_ar(toolchain):
    sysroot = run(["rustc", f"+{toolchain}", "--print", "sysroot"]).strip()
    return f"{sysroot}/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-ar"


def environment(p, toolchain):
    env = dict(os.environ, RUSTUP_TOOLCHAIN=toolchain, CARGO_TERM_COLOR="never", WASM_BINDGEN_USE_JS_SYS="1",
               CC_wasm32_unknown_unknown="clang", AR_wasm32_unknown_unknown=llvm_ar(toolchain), SOURCE_DATE_EPOCH="0")
    env["CARGO_HOME"] = CARGO_HOME
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(p.get("rustflags", []))
    env.pop("RUSTFLAGS", None)
    for k, v in p.get("env", {}).items():
        env.pop(k, None) if v is None else env.update({k: v})
    return env


def metadata(crate, env, *args):
    out = subprocess.run(["cargo", "metadata", "--format-version", "1", *args], cwd=crate, env=env, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr[-3000:])
    return json.loads(out.stdout)


def locked(p, crate, env):
    """Put the project's Cargo.lock in place; returns the workspace root."""
    root = metadata(crate, env, "--no-deps")["workspace_root"]
    ours = f"{CORPUS}/locks/{p['id']}.lock"
    if os.path.exists(ours):
        shutil.copy(ours, f"{root}/Cargo.lock")
    if not os.path.exists(f"{root}/Cargo.lock"):
        raise RuntimeError("no Cargo.lock; run `corpus.py lock` first")
    return root


def lock(p, toolchain):
    crate = fetch(p)
    env = environment(p, toolchain)
    root = metadata(crate, env, "--no-deps")["workspace_root"]
    if os.path.exists(f"{root}/Cargo.lock") and not p.get("own_lock"):
        return "has its own"
    # The default toolchain's cargo knows how to pick dependencies that an older
    # rustc can still build.
    rustc = run(["rustup", "which", "--toolchain", toolchain, "rustc"]).strip()
    default = json.load(open(f"{CORPUS}/sources.json"))["toolchain"]
    run(["cargo", "generate-lockfile"], cwd=crate, env=dict(
        env, RUSTUP_TOOLCHAIN=default, RUSTC=rustc, CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS="fallback"))
    shutil.copy(f"{root}/Cargo.lock", f"{CORPUS}/locks/{p['id']}.lock")
    return "locked"


def build(p, toolchain):
    crate = fetch(p)
    env = environment(p, toolchain)
    root = locked(p, crate, env)
    meta = metadata(crate, env, "--locked", "--filter-platform", TARGET)
    manifest = f"{crate}/Cargo.toml"
    package = next(x for x in meta["packages"] if os.path.samefile(x["manifest_path"], manifest))
    lib = next(t["name"] for t in package["targets"] if "cdylib" in t["crate_types"])
    version = next(x["version"] for x in meta["packages"] if x["name"] == "wasm-bindgen")
    bindgen = wasm_bindgen(version)
    minor = int(version.split(".")[2])
    # What worker-build passes for a wasm-bindgen of this age.
    glue = ["--target", "bundler"]
    if minor >= 106:
        glue = ["--target", "module", "--experimental-reset-state-function"]
    if minor >= 126:
        glue += ["--force-enable-abort-handler"]

    import tomllib
    release = tomllib.load(open(f"{root}/Cargo.toml", "rb")).get("profile", {}).get("release", {})
    for profile, (level, opt_flag) in PROFILES.items():
        value = level if level.isdigit() else f'"{level}"'
        config = [f"profile.release.opt-level={value}", "profile.release.strip=false", "profile.release.debug=0"]
        for name in release.get("package", {}):
            config.append(f'profile.release.package."{name}".opt-level={value}')
        target = f"{WORK}/target/{p['id']}/{profile}"
        shutil.rmtree(target, ignore_errors=True)
        cmd = ["cargo", "build", "--release", "--lib", "--locked", "--target", TARGET, "--target-dir", target]
        for c in config:
            cmd += ["--config", c]
        if p.get("features"):
            cmd += ["--features", p["features"]]
        if not p.get("default_features", True):
            cmd += ["--no-default-features"]
        run(cmd, cwd=crate, env=env)
        out = f"{BUILD}/{profile}/{p['id']}"
        os.makedirs(out, exist_ok=True)
        pkg = f"{target}/bindgen"
        run([bindgen, f"{target}/{TARGET}/release/{lib.replace('-', '_')}.wasm", "--out-dir", pkg,
             "--out-name", "index", "--no-typescript", *glue])
        shutil.copy(f"{pkg}/index_bg.wasm", f"{out}/none.wasm")
        run([WASM_OPT, f"{out}/none.wasm", "-o", f"{out}/opt.wasm", opt_flag, *WASM_OPT_FLAGS])
        shutil.rmtree(target)
    return f"wasm-bindgen {version}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["build", "lock"], default="build")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4, help="projects to build at the same time")
    ap.add_argument("--record", action="store_true", help="write corpus/modules.json")
    a = ap.parse_args()
    sources = json.load(open(f"{CORPUS}/sources.json"))
    projects = [p for p in sources["projects"] if not a.only or p["id"] in a.only.split(",")]
    chain = lambda p: p.get("toolchain", sources["toolchain"])
    for t in sorted({sources["toolchain"], *map(chain, projects)}):
        run(["rustup", "toolchain", "install", t, "--profile", "minimal", "--target", TARGET, "--component", "llvm-tools"])
    tools()
    step = {"build": build, "lock": lock}[a.command]
    failed = []

    def one(p):
        try:
            print(f"{p['id']:16s} {step(p, chain(p))}", flush=True)
        except Exception as e:
            failed.append(p["id"])
            print(f"{p['id']:16s} FAILED {e}", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, projects))
    if a.command == "build":
        path = f"{CORPUS}/modules.json"
        known = json.load(open(path)) if os.path.exists(path) else {}
        built = {}
        for profile in PROFILES:
            for p in projects:
                if p["id"] not in failed:
                    data = open(f"{BUILD}/{profile}/{p['id']}/none.wasm", "rb").read()
                    built[f"{profile}/{p['id']}"] = [len(data), hashlib.sha256(data).hexdigest()]
        if a.record:
            json.dump(dict(sorted((known | built).items())), open(path, "w"), indent=1)
        else:
            same = [k for k, v in built.items() if known.get(k) == v]
            size = [k for k, v in built.items() if k not in same and known.get(k, [None])[0] == v[0]]
            other = [k for k in built if k not in same and k not in size]
            print(f"{len(same)}/{len(built)} modules match corpus/modules.json")
            if size:
                print("same size, other bytes:", ", ".join(size))
            if other:
                print("DIFFERENT:", ", ".join(other))
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
