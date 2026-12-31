"""Offline audit of UNIFORM_TABLES. No Vulkan calls.

Pass a native shader cache directory and a debug oldwolf Rust *test* binary.
The exact ignored test exports both versions of each selected cached module.
Requires spirv-val on PATH. Run under the same build lock as the tests.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

PROGRAMS = Path(__file__).resolve().parents[1] / "src/direct/uniform_tables.txt"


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


def normalized(path, bound):
    """Compare every original instruction and clamp, modulo fresh IDs.

    Only the bounds pass can define IDs from bound upwards. Expand its
    broadcasts back to their inputs and count the removed lane operations.
    """
    # Like early_z/vertex_usage.rs, allow the overlapping vector views in the source.
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", "--skip-block-layout", path], check=True)
    ids, broadcasts = {}, {}
    code, votes = [], []
    ballots = 0
    for op, args in instructions(words(path)):
        if op in (337, 339, 343) and args[1] >= bound:
            ballots += op == 339
            if op == 337:
                broadcasts[args[1]] = args[3]
            continue
        if op == 12 and args[1] >= bound:
            if args[3] != 38:
                raise ValueError("unexpected extended instruction")
            operand = args[4]
            votes.append(operand in broadcasts)
            args = (*args[:4], broadcasts.get(operand, operand), *args[5:])
        # Only clamp results and limit constants get new numbers as votes
        # disappear. Never renumber a literal that happens to equal an ID.
        positions = ()
        if op == 12 and args[1] >= bound:
            positions = (1, 5)
        elif op == 43:  # OpConstant result
            positions = (1,)
        elif op == 71:  # OpDecorate target
            positions = (0,)
        elif op in (65, 66):  # descriptor index
            positions = (3,)
        normalized_args = list(args)
        for i in positions:
            if i < len(args) and args[i] >= bound:
                normalized_args[i] = ids.setdefault(args[i], bound + len(ids))
        code.append((op, tuple(normalized_args)))
    return code, votes, ballots


def audit(folder, cache, test):
    inputs, outputs = folder / "in", folder / "out"
    inputs.mkdir()
    for mode in ("old", "new"):
        (outputs / mode).mkdir(parents=True)
    selected = set(re.findall("[0-9a-f]{16}", PROGRAMS.read_text()))
    found = set()
    for directory in (cache, cache / "pack64"):
        for item in directory.glob("*.owc"):
            key = item.name[:16]
            if key in selected:
                data = item.read_bytes()
                offset = data.index(bytes.fromhex("03022307"))
                (inputs / (item.name + ".spv")).write_bytes(data[offset:])
                found.add(key)
    if not found:
        raise ValueError("no matching modules in the supplied cache")
    print(f"{len(found)} of {len(selected)} selected stage hashes available")
    subprocess.run([test, "--exact", "buffer_views::tests::uniform_tables_of_files", "--ignored"],
                   env=dict(os.environ, OW_BOUND_IN=str(inputs), OW_BOUND_OUT=str(outputs),
                            OLDWOLF_V4_BOUND="1"), check=True)
    compare(inputs, outputs)


def compare(inputs, outputs):
    totals = {"base": Counter(), "pack64": Counter()}
    for source in inputs.glob("*.spv"):
        bound = words(source)[3]
        old, before, a = normalized(outputs / "old" / source.name, bound)
        new, after, b = normalized(outputs / "new" / source.name, bound)
        if old != new or len(before) != len(after) or any(y and not x for x, y in zip(before, after)):
            raise ValueError(f"unexpected change in {source.name}")
        group = "pack64" if ".w64." in source.name else "base"
        totals[group].update(files=1, changed=int(before != after), clamps=len(before),
                             broadcasts=sum(before), removed=sum(before) - sum(after),
                             ballots=a, removed_pairs=a - b)
    for group, counts in totals.items():
        print(group, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"oldwolf-[0-9a-f]+(?:\.exe)?", args.test.name):
        parser.error("provide the hashed cargo test binary in target/debug/deps")
    with tempfile.TemporaryDirectory() as tmp:
        audit(Path(tmp), args.cache, args.test.resolve())
