"""Build the optional TAA2 sidecar offline. Never write the input or a *.fast.owc.

python taa_tile.py PATH_TO_22f497...fast.owc [--dump-spv DIRECTORY]
Only this audited, canonical FAST module is supported. No driver or SDK needed.
"""
import argparse
import hashlib
from pathlib import Path
import struct


SOURCE = "4ccbeb440473b1cee27539cb7a40cc8bd25b581cbadb2f1905bcf57a625e3e12"
FETCH = (328, 556, 743, 916, 1087, 1286, 1463, 1642, 1820)
X = (309, 321, 313)
Y = (305, 301, 317)
# In order of the five planar LDS arrays. The shader consumes %760 as well,
# but that is a square of %759 and belongs *after* the tile.
PORTS = (
    (370, 574, 579, 580, 581),
    (597, 731, 758, 759, 757),
    (776, 928, 936, 937, 938),
    (954, 1106, 1114, 1115, 1116),
    (1132, 1273, 1276, 1274, 1275),
    (1310, 1440, 1472, 1452, 1453),
    (1488, 1619, 1632, 1630, 1631),
    (1666, 1797, 1810, 1808, 1809),
    (1843, 1997, 2026, 2024, 2025),
)
U32, BOOL, F32, XY = 1, 3, 5, 6
ZERO, ONE, TWO, THREE, SEVEN = 112, 290, 175, 165, 323
GLSL = 272
FZERO, HALF, FONE = 260, 205, 448
LDS, PTR = 200, 201


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def decode(words):
    i = 5
    while i < len(words):
        n = words[i] >> 16
        require(n and i + n <= len(words), "bad instruction")
        yield (words[i] & 65535, *words[i + 1:i + n])
        i += n


def encode(inst):
    op, *args = inst
    return [(len(inst) << 16) | op, *args]


def operands(a):
    # Only used inside the audited straight-line expression graph.
    if a[0] == 12:  # ExtInst set, literal number
        return range(5, len(a))
    if a[0] == 81:  # CompositeExtract literal component
        return (3,)
    if a[0] == 95:  # ImageOperands is literal
        return (3, 4, 6)
    return range(3, len(a))


def split(block):
    """Hash-cons expressions, retaining operand order, types and literal bits."""
    intern, expr, owner = {}, {}, {}
    pre, colour, rest = [], [], []
    for a in block:
        op, ty, r = a[:3]
        touched = {owner[k] for k in a[3:] if k in owner}
        if r in FETCH:
            owner[r] = FETCH.index(r)
            expr[r] = -1  # the sole varying input to the colour transform
        elif touched and r != 760:
            require(len(touched) == 1, "mixed neighbours")
            owner[r] = touched.pop()
        if r in owner:
            colour.append(a)
        elif (337 <= r <= 353 or op == 180 and a[3:] == (353, FZERO)
              or r in (402, 437, 476, 520, 534, 569)
              or op in (65, 61, 80) and r + (3 if op == 65 else 2 if op == 61 else 1) in FETCH):
            pre.append(a)
        else:
            rest.append(a)
            continue
        if r not in FETCH:
            key = list(a)
            key[2] = 0
            for i in operands(a):
                key[i] = expr.get(a[i], a[i])
            expr[r] = intern.setdefault(tuple(key), -2 - len(intern))

    ready = {a[2] for a in pre}
    for a in colour:
        for i in operands(a):
            k = a[i]
            require(k not in owner or owner[k] == owner[a[2]], "cross-tap reference")
    for lane, ports in enumerate(PORTS):
        require(all(owner[p] == lane and expr[p] == expr[q]
                    for p, q in zip(ports, PORTS[0])), f"tap {lane} differs")
    require(len(colour) == 1440 + 9, "unexpected graph size")
    require({n for a in rest for n in a[3:] if n in owner} <= set(sum(PORTS, ())),
            "unexpected colour output")
    require({339, 353} <= ready, "missing uniforms")
    return pre, colour, rest, owner


class Builder:
    def __init__(self, bound):
        self.bound = bound
        self.code = []
        self.constants = {}

    def fresh(self):
        self.bound += 1
        return self.bound - 1

    def emit(self, *inst):
        self.code.append(inst)

    def result(self, op, ty, *args):
        r = self.fresh()
        self.emit(op, ty, r, *args)
        return r

    def uint(self, value):
        if value not in self.constants:
            self.constants[value] = self.fresh()
        return self.constants[value]

    def axis(self, start, local, step, size, limit, coords):
        # Clone the source's uint -> float, +0.5, *step, *size, floor.
        # WorkgroupId and the read-only constant buffer are group uniform.
        # In [0,1] scale with <= 16K extents the centres are monotone, with
        # adjacent steps <= 2 including rounding. +/- 1 therefore leaves no holes.
        r = self.result
        def centre(pos):
            v = r(129, F32, HALF, r(112, F32, pos))
            v = r(133, F32, size, r(133, F32, step, v))
            v = r(12, F32, GLSL, 8, v)
            safe = r(12, F32, GLSL, 43, v, 270, 271)
            return r(110, U32, r(169, F32, r(156, BOOL, v), FZERO, safe))

        def clamp(x):
            return r(12, U32, GLSL, 39, r(12, U32, GLSL, 42, x, ZERO), limit)

        first = centre(start)
        last = centre(r(128, U32, start, SEVEN))
        lo = clamp(r(130, U32, first, ONE))
        hi = clamp(r(128, U32, last, ONE))
        # Comparisons are ordered. Bad buffer values, downscaling, overflow
        # or a footprint wider than 8 choose the unmodified nine taps.
        scale = r(133, F32, size, step)
        ok = r(188, BOOL, FZERO, scale)
        for cond in (r(188, BOOL, scale, FONE), r(188, BOOL, FONE, size),
                     r(178, BOOL, limit, self.uint(16383)),
                     r(178, BOOL, start, self.uint(65528)),
                     r(178, BOOL, r(130, U32, hi, lo), SEVEN)):
            ok = r(167, BOOL, ok, cond)
        # Extra lanes at clipped edges replicate the last requested coordinate.
        producer = r(12, U32, GLSL, 38, r(128, U32, lo, local), hi)
        return ok, producer, [r(130, U32, c, lo) for c in coords]

    def ptr(self, index, plane):
        if plane:
            index = self.result(128, U32, index, self.uint(64 * plane))
        return self.result(65, PTR, LDS, index)

    def remap(self, a, mapping):
        b = list(a)
        b[2] = mapping.get(a[2], a[2])
        for i in operands(a):
            b[i] = mapping.get(a[i], a[i])
        self.emit(*b)

    def tile(self, block):
        pre, colour, rest, owner = split(block)
        self.code.extend(pre)
        r = self.result
        ok_x, x, xs = self.axis(167, 109, 258, 267, 296, X)
        ok_y, y, ys = self.axis(170, 111, 261, 263, 276, Y)
        ok = r(167, BOOL, ok_x, ok_y)
        fast, slow, merge = self.fresh(), self.fresh(), self.fresh()
        self.emit(247, merge, 0)
        self.emit(250, ok, fast, slow)
        self.emit(248, fast)

        # Only the coordinate changes. Clone the exact opcode stream of tap 0.
        rename = {327: r(80, XY, x, y)}
        for a in colour:
            if owner[a[2]] == 0:
                rename[a[2]] = self.fresh()
                self.remap(a, rename)
        index = r(128, U32, 109, r(196, U32, 111, THREE))
        for plane, value in enumerate(PORTS[0]):
            self.emit(62, self.ptr(index, plane), rename[value])
        self.emit(224, TWO, TWO, self.uint(0x108))  # AcquireRelease | WorkgroupMemory

        shared = {}
        rows = [r(196, U32, y, THREE) for y in ys]
        for i, ports in enumerate(PORTS):
            index = r(128, U32, xs[i // 3], rows[i % 3])
            for plane, value in enumerate(ports):
                shared[value] = r(61, F32, self.ptr(index, plane))
        self.emit(249, merge)
        self.emit(248, slow)
        original = {value: self.fresh() for value in shared}
        for a in colour:
            self.remap(a, original)
        self.emit(249, merge)
        self.emit(248, merge)
        for value, loaded in shared.items():
            self.emit(245, F32, value, loaded, fast, original[value], slow)
        self.code.extend(rest)


def build(data):
    require(hashlib.sha256(data).hexdigest() == SOURCE, "unrecognised FAST input")
    raw = list(struct.unpack(f"<{len(data)//4}I", data))
    start = raw.index(0x07230203)
    words = raw[start:]
    require(raw[start - 1] == len(words), "bad OWC tail")
    inst = list(decode(words))
    require(inst[12] == (16, 99, 17, 8, 8, 1), "local size")
    for i, tap in enumerate(FETCH):
        fetch = next(a for a in inst if a[0] == 95 and a[2] == tap)
        require((80, XY, fetch[4], X[i // 3], Y[i % 3]) in inst, "tap order")
    gen = Builder(words[3])
    gen.tile(inst[464:2067])
    # %200 in the source is a dead 128-word scratch array. Its sole access
    # stores zero at %203, never loaded. Replace it with five 64-float planes.
    require(inst[363:365] == [(65, 201, 203, 200, 202), (62, 203, ZERO)], "scratch")
    count = gen.uint(320)
    prefix = inst[:94] + [(43, U32, k, v) for v, k in gen.constants.items()]
    prefix += [(28, 198, F32, count), inst[95], inst[96], (32, PTR, 4, F32)]
    result = prefix + inst[98:363] + inst[365:464] + gen.code + inst[2067:]
    out = words[:5] + [w for a in result for w in encode(a)]
    out[3] = gen.bound
    raw[start - 1] = len(out)
    pack = lambda w: struct.pack(f"<{len(w)}I", *w)
    return pack(raw[:start] + out), pack(words), pack(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dump-spv", type=Path)
    args = parser.parse_args()
    require(args.source.name.endswith(".fast.owc"), "expected .fast.owc")
    dest = args.source.with_name(args.source.name[:-9] + ".taa-tile-v1.owc")
    data, live, tile = build(args.source.read_bytes())
    if dest.exists():
        require(dest.read_bytes() == data, "different sidecar exists, refusing to overwrite")
    else:
        with dest.open("xb") as f:
            f.write(data)
    if args.dump_spv:
        args.dump_spv.mkdir(parents=True, exist_ok=True)
        (args.dump_spv / "fast.spv").write_bytes(live)
        (args.dump_spv / "tile.spv").write_bytes(tile)
    print(dest, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
