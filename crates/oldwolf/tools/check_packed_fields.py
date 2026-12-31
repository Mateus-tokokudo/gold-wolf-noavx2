"""Offline audit of PACKED_FIELDS. No Vulkan calls.

Pass a native shader cache directory, a debug oldwolf Rust *test* binary, and
optionally --export-dir to write `<hash>.before.spv` and `<hash>.after.spv`
pairs for driver ISA inspection. Requires spirv-val on PATH.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

PROGRAMS = Path(__file__).resolve().parents[1] / "src/direct/packed_fields.txt"

OP_EXT_INST = 12
OP_COPY_OBJECT = 83
OP_BIT_FIELD_INSERT = 201
OP_BIT_FIELD_U_EXTRACT = 203
UNPACK_HALF = 62


def words(path):
    data = path.read_bytes()
    return struct.unpack(f"<{len(data) // 4}I", data)


def instructions(module):
    i = 5
    while i < len(module):
        size = module[i] >> 16
        if not size or i + size > len(module):
            raise ValueError(f"bad instruction at word {i}")
        yield module[i] & 65535, module[i + 1:i + size]
        i += size


def check_pair(before_path, after_path):
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", "--skip-block-layout", str(before_path)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", "--skip-block-layout", str(after_path)], check=True)
    old = list(instructions(words(before_path)))
    new = list(instructions(words(after_path)))
    if len(old) != len(new):
        raise ValueError(f"instruction count changed in {before_path.name}: {len(old)} -> {len(new)}")
    stats = Counter()
    for (op1, a1), (op2, a2) in zip(old, new):
        if (op1, a1) == (op2, a2):
            continue
        if op1 == OP_BIT_FIELD_INSERT and op2 == OP_COPY_OBJECT and a1[:2] == a2[:2]:
            stats["bfi_to_copy"] += 1
        elif op1 == OP_BIT_FIELD_U_EXTRACT and op2 == OP_COPY_OBJECT and a1[:2] == a2[:2]:
            stats["bfu_to_copy"] += 1
        elif (
            op1 == OP_EXT_INST and op2 == OP_EXT_INST
            and len(a1) == 5 and len(a2) == 5
            and a1[:4] == a2[:4] and a1[3] == UNPACK_HALF
        ):
            stats["unpack_lo_fwd"] += 1
        else:
            raise ValueError(f"unexpected edit in {before_path.name}: ({op1}, {a1}) -> ({op2}, {a2})")
    if sum(stats.values()) == 0:
        raise ValueError(f"no changes in {before_path.name}")
    return stats


def audit(cache, test, export_dir):
    selected = sorted(re.findall("[0-9a-f]{16}", PROGRAMS.read_text()))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        found = {}
        for item in sorted(cache.glob("*.owc")):
            key = item.name[:16]
            if key in selected and ("clean4" in item.name or "clean5" in item.name):
                data = item.read_bytes()
                offset = data.index(bytes.fromhex("03022307"))
                spv = data[offset:]
                (work / f"{key}.spv").write_bytes(spv)
                found[key] = item.name
        if not found:
            raise ValueError("no matching modules in the supplied cache")
        print(f"{len(found)} of {len(selected)} selected stage hashes available")
        subprocess.run(
            [str(test), "--exact", "direct::packed_fields::tests::export_fields", "--ignored"],
            env=dict(os.environ, OW_FIELDS=str(work)),
            check=True,
        )
        totals = Counter()
        if export_dir:
            export_dir.mkdir(parents=True, exist_ok=True)
        for key in sorted(found):
            before = work / f"{key}.spv"
            after = work / f"{key}.new"
            st = check_pair(before, after)
            totals.update(st)
            totals["files"] += 1
            print(f"  {key}  bfi={st['bfi_to_copy']:3d}  bfu={st['bfu_to_copy']:3d}  unpack_lo={st['unpack_lo_fwd']:4d}")
            if export_dir:
                (export_dir / f"{key}.before.spv").write_bytes(before.read_bytes())
                (export_dir / f"{key}.after.spv").write_bytes(after.read_bytes())
        print("TOTAL:", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--export-dir", type=Path, default=None)
    args = parser.parse_args()
    if not re.fullmatch(r"oldwolf-[0-9a-f]+(?:\.exe)?", args.test.name):
        parser.error("provide the hashed cargo test binary in target/debug/deps")
    audit(args.cache, args.test.resolve(), args.export_dir)
