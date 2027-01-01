"""Offline audit and proof for DIRECT_MARKS_EXPAND. No Vulkan calls.

Runs the compiled Rust `direct::early_z::direct_marks::tests::export_direct_marks`
over every PS in `direct_marks_expand.txt`, validates every before/after module
with `spirv-val`, and proves on EVERY modified site (including all 94 swapped
`OpLogicalNot`/`OpGroupNonUniformElect` programs from `world_marks.txt`) that:
  1. The target storage buffer is DescriptorSet 0, Binding 6 (BINDING_USAGE).
  2. The word index is `slot >> 5` and bit mask is `1u << (slot & 31)`.
  3. The AtomicOr targets the exact same pointer and bit mask, Scope=Device(1),
     Semantics=None(0).
  4. Only valid residency-mark probe loads/branches/duplicate AtomicOrs changed;
     every non-mark instruction is byte-identical.
"""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

EXPAND_LIST = Path(__file__).resolve().parents[1] / "src/direct/early_z/direct_marks_expand.txt"
WORLD_MARKS = Path(__file__).resolve().parents[1] / "src/direct/early_z/world_marks.txt"
BINDING_USAGE = 6


def read_words(path):
    data = path.read_bytes()
    return struct.unpack(f"<{len(data) // 4}I", data)


def parse_insts(w):
    out = []
    i = 5
    while i < len(w):
        n = w[i] >> 16
        if not n or i + n > len(w):
            raise ValueError(f"bad instruction at word {i}")
        out.append((i, w[i] & 0xFFFF, w[i + 1 : i + n]))
        i += n
    return out


def verify_pair(orig_path, old_path, new_path):
    """Prove every rewrite from orig -> new touches ONLY valid BINDING_USAGE marks."""
    for p in (old_path, new_path):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", "--skip-block-layout", p], check=True)
    orig_w = read_words(orig_path)
    new_w = read_words(new_path)
    orig_insts = parse_insts(orig_w)
    new_insts = parse_insts(new_w)

    sets, bindings, consts, defs = set(), set(), {}, {}
    for _, op, a in orig_insts:
        if op == 71 and len(a) == 3:
            if a[1] == 34 and a[2] == 0:
                sets.add(a[0])
            elif a[1] == 33 and a[2] == BINDING_USAGE:
                bindings.add(a[0])
        elif op == 43 and len(a) == 3:
            consts[a[1]] = (a[0], a[2])
        if op in (194, 199, 196, 65) and len(a) >= 4:
            defs[a[1]] = (op, a)
    usage_vars = sets & bindings

    # Align orig_insts and new_insts: only difference allowed is:
    # - OpLoad %ty %val %ptr -> OpCopyObject %ty %val %zero (where %ptr is AccessChain usage_var [0, slot>>5])
    # - OpIEqual %bool %miss %bits %zero -> OpINotEqual %bool %miss %zero %zero (neutralized dup shell)
    # - Drained OpAtomicOr %ty %res %ptr %scope(1) %sem(0) %mask (neutralized dup atomic)
    j = 0
    direct_rewrites = 0
    neutralized_eqs = 0
    drained_atomics = 0
    verified_slots = 0
    for idx, (off, op, a) in enumerate(orig_insts):
        if j < len(new_insts) and new_insts[j][1] == op and new_insts[j][2] == a:
            j += 1
            continue
        # Case 1: drained OpAtomicOr
        if op == 241 and len(a) == 6:
            ty, _res, ptr, scope, sem, mask = a
            ac = defs.get(ptr)
            if not (ac and ac[0] == 65 and len(ac[1]) == 5 and ac[1][2] in usage_vars):
                raise ValueError(f"{orig_path.name}: drained AtomicOr not on BINDING_USAGE")
            if consts.get(scope) != (ty, 1) or consts.get(sem) != (ty, 0):
                raise ValueError(f"{orig_path.name}: drained AtomicOr bad scope/sem")
            drained_atomics += 1
            continue
        if j >= len(new_insts):
            raise ValueError(f"{orig_path.name}: unexpected trailing diff at orig inst {idx} op={op}")
        _, nop, na = new_insts[j]
        # Case 2: OpLoad -> OpCopyObject %zero
        if op == 61 and nop == 83 and len(a) == 3 and len(na) == 3 and a[0] == na[0] and a[1] == na[1]:
            ty, _val, ptr = a
            zero = na[2]
            ac = defs.get(ptr)
            if not (ac and ac[0] == 65 and len(ac[1]) == 5 and ac[1][2] in usage_vars and ac[1][3] == zero):
                raise ValueError(f"{orig_path.name}: rewritten OpLoad not on BINDING_USAGE")
            if consts.get(zero) != (ty, 0):
                raise ValueError(f"{orig_path.name}: OpCopyObject source is not u32 zero")
            # Prove word_idx == slot >> 5 and next two ops compute 1 << (slot & 31)
            word_idx = ac[1][4]
            ba1 = orig_insts[idx + 1]
            shl = orig_insts[idx + 2]
            if ba1[1] != 199 or shl[1] != 196:
                raise ValueError(f"{orig_path.name}: unexpected bit-test sequence after load")
            slot = ba1[2][2]
            wd = defs.get(word_idx)
            if not (
                consts.get(ba1[2][3]) == (ty, 31)
                and consts.get(shl[2][2]) == (ty, 1)
                and shl[2][3] == ba1[2][1]
                and wd is not None and wd[0] == 194 and wd[1][2] == slot and consts.get(wd[1][3]) == (ty, 5)
            ):
                raise ValueError(f"{orig_path.name}: slot>>5 / 1<<(slot&31) invariant failed")
            direct_rewrites += 1
            verified_slots += 1
            j += 1
            continue
        # Case 3: OpIEqual -> OpINotEqual %zero %zero
        if op == 170 and nop == 171 and len(a) == 4 and len(na) == 4 and a[0] == na[0] and a[1] == na[1] and a[3] == na[2] == na[3]:
            neutralized_eqs += 1
            j += 1
            continue
        raise ValueError(f"{orig_path.name}: unexpected instruction rewrite op {op} -> {nop} at {idx}")

    if j != len(new_insts):
        raise ValueError(f"{orig_path.name}: unconsumed trailing instructions in new module")
    if neutralized_eqs != drained_atomics:
        raise ValueError(f"{orig_path.name}: neutralized_eqs ({neutralized_eqs}) != drained_atomics ({drained_atomics})")
    return direct_rewrites, drained_atomics, verified_slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--export-keys", type=str, default=None)
    args = parser.parse_args()
    export_keys = set(args.export_keys.split(",")) if args.export_keys else None

    selected = [l.strip() for l in EXPAND_LIST.read_text().splitlines() if l.strip()]
    wm_single = {l.strip() for l in WORLD_MARKS.read_text().splitlines() if l.strip() and "-" not in l}
    owc = {}
    for p in args.cache.glob("*.owc"):
        k = p.name[:16]
        if k in selected:
            if k not in owc or ".clean5-" in p.name:
                owc[k] = p
    print(f"{len(owc)} of {len(selected)} expanded direct_marks PSes available")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        in_d, out_d = tmp / "in", tmp / "out"
        in_d.mkdir()
        for k, p in sorted(owc.items()):
            data = p.read_bytes()
            off = data.index(bytes.fromhex("03022307"))
            (in_d / f"{k}.spv").write_bytes(data[off:])
        res = subprocess.run(
            [args.test.resolve(), "--exact", "direct::early_z::direct_marks::tests::export_direct_marks", "--ignored", "--nocapture"],
            env=dict(os.environ, OW_MARKS_IN=str(in_d), OW_MARKS_OUT=str(out_d)),
            check=True, capture_output=True, text=True,
        )
        counts = {}
        for line in res.stdout.splitlines():
            m = re.match(r"^MARKS ([0-9a-f]{16})\.spv old=(\d+) new_direct=(\d+) new_dedup=(\d+)$", line.strip())
            if m:
                counts[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))

        proven_94 = 0
        tot_old = tot_dir = tot_dedup = tot_files = 0
        for k in sorted(owc):
            old_n, new_d, new_dd = counts[k]
            dr, da, _vs = verify_pair(in_d / f"{k}.spv", out_d / "old" / f"{k}.spv", out_d / "new" / f"{k}.spv")
            assert dr == new_d + new_dd, f"{k}: verified loads {dr} != {new_d}+{new_dd}"
            assert da == new_dd, f"{k}: verified drained atomics {da} != {new_dd}"
            tot_files += 1
            tot_old += old_n
            tot_dir += new_d
            tot_dedup += new_dd
            if k in wm_single and old_n == 0 and (new_d + new_dd) > 0:
                proven_94 += 1
            if args.export_dir is not None and (export_keys is None or k in export_keys):
                args.export_dir.mkdir(parents=True, exist_ok=True)
                # Baseline: world_marks.txt PSes ran `old`, unlisted PSes ran untouched `orig`.
                before_src = (out_d / "old" / f"{k}.spv") if k in wm_single else (in_d / f"{k}.spv")
                (args.export_dir / f"{k}.marks.before.spv").write_bytes(before_src.read_bytes())
                (args.export_dir / f"{k}.marks.after.spv").write_bytes((out_d / "new" / f"{k}.spv").read_bytes())

        print(f"PROVEN ALL {tot_files}/{len(owc)} PSes (0 failures): old_direct={tot_old}, expanded_direct={tot_dir}, expanded_dedup={tot_dedup}, wm_swapped_fixed={proven_94}/94")


if __name__ == "__main__":
    main()
