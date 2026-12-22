# Copyright (c) 2026 Cloudflare, Inc.
# Licensed under the Apache 2.0 license found in the LICENSE file or at:
#     https://opensource.org/licenses/Apache-2.0

"""Draw assets/size.svg and assets/speed.svg from corpus/results.json.

usage: python3 -I scripts/charts.py   (after scripts/measure.py size time)
"""
import json, os, statistics as st

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = """<style>
.card{fill:#f6f8fa;stroke:#d1d9e0}.t{fill:#1f2328}.s{fill:#59636e}.ax{stroke:#d1d9e0}
.opt{fill:#a8afb8}.min{fill:#f47230}
@media (prefers-color-scheme:dark){.card{fill:#151b23;stroke:#3d444d}.t{fill:#f0f6fc}.s{fill:#9198a1}
.ax{stroke:#3d444d}.opt{fill:#59616b}.min{fill:#f47230}}
</style>"""
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
LEFT, WIDEST = 146, 390


def chart(headline, unit, note, groups):
    """`groups` is [(wasm-opt's label, its value, wasm-minify's value, format)]."""
    top = max(v for _, a, b, _ in groups for v in (a, b))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="680" height="282" viewBox="0 0 680 282" font-family="{FONT}" '
           f'role="img" aria-label="{headline} {unit}. {note}">', STYLE,
           '<rect class="card" x="0.5" y="0.5" width="679" height="281" rx="12"/>',
           f'<text class="t" x="28" y="66" font-size="44" font-weight="700" letter-spacing="-1">{headline}'
           f'<tspan font-size="22" font-weight="600" letter-spacing="0" dx="10">{unit}</tspan></text>']
    for g, (label, theirs, ours, fmt) in enumerate(groups):
        y = 96 + 74 * g
        for row, (name, value, cls, bold) in enumerate(((label, theirs, "opt", ""),
                                                        ("wasm-minify", ours, "min", ' font-weight="600"'))):
            t, w = y + 30 * row, value / top * WIDEST
            out += [f'<text class="t" x="134" y="{t + 18}" font-size="14" text-anchor="end"{bold}>{name}</text>',
                    f'<path class="{cls}" d="M{LEFT},{t}h{w - 5:.1f}a5,5 0 0 1 5,5v16a5,5 0 0 1 -5,5h-{w - 5:.1f}z"/>',
                    f'<text class="t" x="{LEFT + w + 10:.1f}" y="{t + 18}" font-size="14"{bold}>{fmt(value)}</text>']
        out.append(f'<line class="ax" x1="{LEFT}" y1="{y - 4}" x2="{LEFT}" y2="{y + 60}" stroke-width="1"/>')
    out += [f'<text class="s" x="28" y="250" font-size="11.5">{note}</text>', "</svg>", ""]
    return "\n".join(out)


def span(values, digits):
    lo, hi = (f"{v:.{digits}f}" for v in (min(values), max(values)))
    return lo if lo == hi else f"{lo}–{hi}"


def main():
    results = json.load(open(f"{HERE}/corpus/results.json"))
    labels = {"small": "wasm-opt -Oz", "fast": "wasm-opt -O3"}
    sizes, times = [], []
    for profile, label in labels.items():
        rows = results["size"][profile].values()
        saved = [-st.median((r[c][0] / r["none"][0] - 1) * 100 for r in rows) for c in ("opt", "all")]
        sizes.append((label, *saved, lambda v: f"{v:.2f}%"))
        rows = results["time"][profile].values()
        took = [sum(r[c] for r in rows) for c in ("opt", "all")]
        times.append((label, *took, lambda v: f"{v:.0f} s" if v >= 10 else f"{v:.1f} s"))
    count = len(rows)
    more = span([(ours / theirs - 1) * 100 for _, theirs, ours, _ in sizes], 0)
    faster = span([theirs / ours for _, theirs, ours, _ in times], 1)
    for name, svg in (
        ("size", chart(f"{more}%", "more savings",
                       f"Median size reduction over a corpus of {count} Rust Workers, name section excluded.", sizes)),
        ("speed", chart(f"{faster}×", "faster",
                        f"Time to optimize a corpus of {count} Rust Workers, one file at a time on 16 cores.", times))):
        open(f"{HERE}/assets/{name}.svg", "w", encoding="utf-8").write(svg)


if __name__ == "__main__":
    main()
