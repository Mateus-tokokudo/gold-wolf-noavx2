"""Read-only, CPU-only audit of the town and aerial GPU dumps (run 1807).

Run with Python 3.10+ and the viewer root as argument. Times are differences
between profiler markers. A row can include many commands and overlap other
work. Cached PS instructions and recorded PSO variants are evidence of what
can run, not a trace of which instructions ran.
"""
import argparse
import csv
import os
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

MARKER = "f0c91b4d2578f5bf"
MAIN = (43, 37, 37, 37, 83, 37)
OTHER = (43, 37, 37, 37, 37, 37)
CUTOUT = (43, 37, 83)
FOLIAGE = {"adc5c689b0552cc2", "89a622617919c92a"}


@dataclass(frozen=True)
class Row:
    batch: int
    index: int
    kind: str
    pipeline: str
    scope: str
    state: str
    name: str
    count: int
    ia: int
    vs: int
    incoming: int
    out: int
    ps: int
    cs: int
    ns: int

    @property
    def colors(self):
        return tuple(int(s[1:].split("@")[0]) for s in self.scope.split()[2:] if s.startswith("c"))

    @property
    def pair(self):
        return self.name.removeprefix("vs=").split(" ps=")

    @property
    def graphics(self):
        return self.kind in ("mesh", "draw") and self.vs > 0 and self.cs == 0


def frame(stage, number):
    path = stage / f"oldwolf-frame-dump-{number}.tsv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream, delimiter="\t"))
    # Include one anchor in the frame total. It is compute, outside the draw set.
    start, end = [i for i, r in enumerate(data) if r["name"] == MARKER]
    counters = "count ia_vertices vs clip_in clip_out ps cs".split()
    return [
        Row(int(r["batch"]), int(r["index"]), r["kind"], r["pipeline"],
            r["scope"], r["state"], r["name"], *(int(r[k]) for k in counters),
            int((Decimal(r["to_ms"]) - Decimal(r["from_ms"])) * 1_000_000))
        for r in data[start:end]
    ]


def total(rows, field="ns"):
    return sum(getattr(r, field) for r in rows)


def show(label, rows):
    print(f"{label:28} {len(rows):4} {total(rows)/1e6:9.4f} ms",
          *(f"{k}={total(rows,k)}" for k in ("count", "vs", "incoming", "out", "ps")))


def inspect_runs(rows):
    adjacent = [(a, b) for a, b in zip(rows, rows[1:])
                if a.batch == b.batch and b.index == a.index + 1 and a.scope == b.scope]
    print("adjacent same pipeline", sum(a.pipeline == b.pipeline for a, b in adjacent))
    same = [b for a, b in adjacent if a.name == b.name and a.pipeline != b.pipeline]
    print("adjacent same programs, different pipeline", Counter(r.state for r in same))


def compare(town, sky):
    scale = total(town, "out") / total(sky, "out")
    gap = total(town) - scale * total(sky)
    print(f"scale {scale:.6f}  gap {gap/1e6:.6f} ms")
    for threshold in (512, 1000, 2048):
        small = [r for r in town if r.out < threshold]
        above = [r for r in sky if r.out < threshold]
        delta = total(small) - scale * total(above)
        print(f"under {threshold}: {delta/1e6:.6f} ms  {delta/gap:.2%} of gap")
        if threshold == 1000:
            for lo, hi in ((0, 1), (1, 100), (100, 1000), (1000, float("inf"))):
                show(f"town PS [{lo},{hi})", [r for r in small if lo <= r.ps < hi])


def matched(first, second):
    def unique(rows):
        groups = defaultdict(list)
        for r in rows:
            groups[r.index, r.kind, r.pipeline, r.scope, r.state, r.name,
                   r.count, r.ia, r.vs, r.incoming, r.out].append(r)
        return {k: v[0] for k, v in groups.items() if len(v) == 1}

    x, y = unique(first), unique(second)
    pairs = [(x[k], y[k]) for k in x.keys() & y.keys()]
    flips = [(a, b) if a.ps else (b, a) for a, b in pairs if bool(a.ps) != bool(b.ps)]
    print("unique matches", len(pairs), "PS flips", len(flips),
          "slower with PS", sum(a.ns > b.ns for a, b in flips))
    for side in (0, 1):
        show("flip", [p[side] for p in flips])
        show("flip blended", [p[side] for p in flips if " b1 " in p[side].state])
        show("both zero", [p[side] for p in pairs if not (p[0].ps or p[1].ps)])


def inspect_ps(path):
    data = path.read_bytes()
    start = data.index(b"\x03\x02\x23\x07")
    size, = struct.unpack_from("<I", data, start - 4)
    words = struct.unpack_from(f"<{size}I", data, start)
    loc, outputs = {}, set()
    store = discard = depth = False
    i = 5
    while i < size:
        n, op = divmod(words[i], 65536)
        if not n or i + n > size:
            raise ValueError(f"Invalid SPIR-V instruction in {path}")
        store |= op == 99  # OpImageWrite
        discard |= op in (252, 4416, 5380)
        depth |= op == 16 and words[i + 2] == 12  # DepthReplacing
        if op == 71 and words[i + 2] == 30:  # Location
            loc[words[i + 1]] = words[i + 3]
        if op == 59 and words[i + 3] == 3:  # Output
            outputs.add(words[i + 2])
        i += n
    return store, discard, depth, frozenset(loc[v] for v in outputs if v in loc)


def modules(root, native, needed):
    fast = root / "md-reports/neon-fast"
    keys = set((fast / "fast_keys_proven.txt").read_text().split())
    caches = defaultdict(list)
    for folder in (native, fast / "ready-owc"):
        for path in folder.glob("*.owc"):
            if path.name[:16] in needed and (folder == native or path.name[:32] in keys):
                caches[path.name[:16]].append(path)
    # Require agreement when multiple cached versions exist.
    found = {}
    for key, paths in caches.items():
        facts = {inspect_ps(p) for p in paths}
        if len(facts) == 1:
            found[key] = facts.pop()
        else:
            print("ambiguous PS", key)
    return found


def sixth_masks(catalog):
    # RecordedGraphicsPso::encode in direct/graphics/precompile.rs.
    masks = defaultdict(set)
    with catalog.open("rb") as stream:
        while header := stream.read(8):
            magic, size = struct.unpack("<4sI", header)
            if magic != b"OWG1":
                raise ValueError("Expected OWG1")
            body = stream.read(size)
            if not body[32] & 4 or struct.unpack_from("<I", body, 101)[0] != 6:
                continue
            if struct.unpack_from("<7I", body, 105) != (29, 28, 28, 28, 34, 28, 20):
                continue
            # Tail has blend[82], sample mask, raster[11], depth[13].
            blend = struct.unpack_from("<82I", body, -107 * 4)
            slot = 5 if blend[1] else 0
            masks[body[37:45].hex(), body[69:77].hex()].add(blend[2 + 10*slot + 9] & 15)
    return masks


def audit(rows, facts, masks):
    grouped = defaultdict(list)
    exports = defaultdict(list)
    for r in rows:
        vs, ps = r.pair
        info = facts.get(ps)
        grouped[info[:3] if info else "unknown"].append(r)
        if r.colors == MAIN:
            exports[tuple(sorted(masks[vs, ps])), info and 5 in info[3]].append(r)
    print("image store, discard, depth export")
    for key, group in grouped.items():
        show(str(key), group)
        if key != "unknown" and key[0]:
            print("image-store pairs", Counter(r.name for r in group))
    for key, group in exports.items():
        show(f"RT5 masks, output {key}", group)
    return grouped


def fit(train, *, row_term):
    """Two-predictor least squares, optionally centered to fit an intercept."""
    length = len(train)

    def cross(a, b):
        product = sum(getattr(r, a) * getattr(r, b) for r in train)
        if row_term:
            return length * product - total(train, a) * total(train, b)
        return product

    xx, xy, yy = cross("vs", "vs"), cross("vs", "ps"), cross("ps", "ps")
    xt, yt = cross("vs", "ns"), cross("ps", "ns")
    det = xx * yy - xy**2
    if not det:
        raise ValueError("Cannot separate vertex and pixel counts in this sample")
    v, p = (xt * yy - yt * xy) / det, (yt * xx - xt * xy) / det
    intercept = 0
    if row_term:
        intercept = (total(train) - v * total(train, "vs") - p * total(train, "ps")) / length
    return v, p, intercept


def prepass(frames, programs):
    def select(n):
        return [r for r in frames[n] if r.graphics and r.colors == MAIN
                and r.state.startswith("z116 ") and r.name in programs]

    train = [r for n in range(485, 493) for r in select(n)]
    v, p, intercept = fit(train, row_term=True)
    print(f"n={len(train)}  {v:.5f} ns/VS  {p:.5f} ns/PS  {intercept/1000:.3f} us/row")
    for n in (493, 494):
        rows = select(n)
        show(f"main check {n}", rows)
        pixels = p * total(rows, "ps")
        estimate = intercept * len(rows) + v * total(rows, "vs") + pixels
        depth = [r for r in frames[n] if r.graphics and r.kind == "mesh"
                 and r.scope == "1280x720 l1 d130@94070" and r.state.startswith("z116 ")
                 and r.name.endswith("ps=none")]
        show("bare depth proxy", depth)
        cost = total(depth) * total(rows, "vs") / total(depth, "vs")
        print(f"fit {estimate/1e6:.4f} ms, PS term {pixels/1e6:.4f} ms, "
              f"bare repeat {cost/1e6:.4f} ms, required reduction {cost/pixels:.2%}")


def model(frames, colors, names):
    def select(n):
        return [r for r in frames[n] if r.graphics and r.colors == colors
                and r.state.startswith("z116 ") and r.pair[0] in names]

    # No-intercept least squares. Use different captures for the check.
    train = [r for n in range(485, 493) for r in select(n)]
    v, p, _ = fit(train, row_term=False)
    print(f"{sorted(names)}  n={len(train)}  {v:.5f} ns/VS  {p:.5f} ns/PS")
    for n in (493, 494):
        rows = select(n)
        show(f"check {n}", rows)
        pixels = p * total(rows, "ps")
        vertices = v * total(rows, "vs")
        print(f"fit {(pixels+vertices)/1e6:.4f} ms, PS term {pixels/1e6:.4f} ms")
        if names == FOLIAGE:
            shadow = [r for r in frames[n] if r.graphics and not r.colors
                      and r.name.startswith("vs=ff2afa5e9a460ff0 ")]
            show("shadow proxy", shadow)
            rate = total(shadow) / total(shadow, "vs")
            repeat = rate * total(rows, "vs")
            print(f"proxy {rate:.3f} ns/VS, repeat {repeat/1e6:.4f} ms, "
                  f"break-even {pixels/total(rows,'vs'):.3f} ns/VS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    stage = args.root / ".ow-shrink-stage"
    frames = {n: frame(stage, n) for n in range(485, 498)}
    draws = {}
    for n in (493, 494, 496, 497):
        print(n, f"all {total(frames[n])/1e6:.4f} ms")
        draws[n] = [r for r in frames[n] if r.graphics and r.scope.startswith("1280x720 ")
                    and r.colors in (MAIN, OTHER)]
        show("six", draws[n])
        show("main", [r for r in draws[n] if r.colors == MAIN])
        inspect_runs(draws[n])
    compare(draws[493], draws[496])
    compare(draws[494], draws[497])
    matched(draws[493], draws[494])
    model(frames, MAIN, {"0a2ea81ca59d6510"})
    model(frames, MAIN, {"da22b2adfd4f76d3", "d27a28b2a81e6227"})
    model(frames, CUTOUT, FOLIAGE)
    native = args.native or (Path(os.environ["LOCALAPPDATA"]) /
                             "RpfViewer/devtools/ext/core2-target/shader-v4x/native")
    groups = [[r for r in draws[n] if r.colors == MAIN] for n in (493, 496)]
    groups.append([r for r in frames[493] if r.graphics and r.colors == CUTOUT
                   and r.scope.startswith("1280x720 ")])
    facts = modules(args.root, native, {r.pair[1] for g in groups for r in g})
    masks = sixth_masks(stage / "tools/psos_all_1226.bin")
    town, sky, _ = [audit(group, facts, masks) for group in groups]
    scale = total(draws[493], "out") / total(draws[496], "out")
    for key, group in town.items():
        gap = total(group) - scale * total(sky.get(key, []))
        print(f"{key} contribution {gap/1e6:.4f} ms")
        if key in ((False, False, False), (False, True, False)):
            prepass(frames, {r.name for r in group})


if __name__ == "__main__":
    main()
