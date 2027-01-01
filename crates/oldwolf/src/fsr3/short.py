"""Make the *_short.spv modules from the ones next to them.

accumulate*: the history is read with a 4 by 4 Lanczos filter. AMD's source finds the four
weights of a row anew in each of the four rows, from the same position, and the
compiler leaves them, because each stands behind a branch of its own. Here the
later rows take the weights of the first: the same instructions on the same
operands, so the same bits. Nothing else is touched.

shading_change_pyramid: it sorts five lights of this frame and five of the last,
then walks along both with an index of their own a pixel. AMD's driver for the
RX 580 keeps such arrays in memory (scratch), 3584 bytes a pixel: 1.04 ms of the
card, 0.18 ms without (2027-01-01). Here a read is four selects between the five
values. The walk has five steps and moves each index by at most one a step, so
one past the end is read only by the last, and nothing reads what comes of it.

Run with Python 3 and Vulkan SDK SPIRV-Tools, after tile.py. Use --check to verify them.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MODULES = [a + b for a in ("accumulate", "accumulate_packed", "accumulate_sharpen") for b in ("", "_tile")]
# Without anything that is written, sampled or depends on where it stands.
PURE = {"OpFMul", "OpFDiv", "OpExtInst"}


def diamond(lines, i):
    """`if (c) 1 else sin(..)/.. * sin(..)/..` from line i: its key, value, merge label and end."""
    merge = re.fullmatch(r"OpSelectionMerge (%\w+) None", lines[i])
    branch = merge and re.fullmatch(r"OpBranchConditional (%\w+) (%\w+) (%\w+)", lines[i + 1])
    if not branch:
        return None
    after, (condition, one, other) = merge[1], branch.groups()
    if lines[i + 2:i + 5] != [f"{one} = OpLabel", f"OpBranch {after}", f"{other} = OpLabel"]:
        return None
    names, body, at = {}, [], i + 5
    while lines[at] != f"OpBranch {after}":
        made = re.fullmatch(r"(%\w+) = (\w+) (.*)", lines[at])
        if not made or made[2] not in PURE:
            return None
        body.append((made[2], *(names.get(w, w) for w in made[3].split())))
        names[made[1]] = len(names)
        at += 1
    if lines[at + 1] != f"{after} = OpLabel" or not any("Sin" in op for op in body):
        return None
    phi = re.fullmatch(rf"(%\w+) = OpPhi %float (%\w+) {one} (%\w+) {other}", lines[at + 2])
    if not phi or lines[at + 3].find(" = OpPhi ") >= 0:
        return None
    return (condition, phi[2], names[phi[3]], tuple(body)), phi[1], after, at + 3


def short(source):
    lines = [s.strip() for s in source.splitlines()]
    first, same, result, block, i, left_out = {}, {}, [], None, 0, 0
    while i < len(lines):
        found = diamond(lines, i)
        if found:
            key, value, after, end = found
            if key in first:
                # The block goes on where the branch was.
                same[value], same[after] = first[key], block
                left_out += 1
                i = end
                continue
            first[key] = value
            result += lines[i:end]
            block, i = after, end
            continue
        if label := re.fullmatch(r"(%\w+) = OpLabel", lines[i]):
            block = label[1]
            # Only what stands in the same straight run comes before all of the rest.
            first = {}
        result.append(lines[i])
        i += 1
    if left_out != 12:
        raise ValueError(f"{left_out} weights left out instead of 12")
    return "\n".join(re.sub(r"%\w+", lambda m: same.get(m[0], m[0]), line) for line in result) + "\n"


def picks(source):
    lines = [s.strip() for s in source.splitlines()]
    made = {m[1]: (m[2], m[3].split()) for s in lines if (m := re.fullmatch(r"(%\w+) = (\w+) ?(.*)", s))}
    arrays = {v for v, (op, a) in made.items() if op == "OpVariable" and a[1] == "Function"}
    chains = {v: a[1:] for v, (op, a) in made.items() if op == "OpAccessChain" and a[1] in arrays}
    stores = [s.split()[1:3] for s in lines if s.startswith("OpStore ")]
    # Written once, as a whole, and read at a place that is not known before.
    values = {}
    for array in arrays:
        inner = {c: at[0] for c, (of, *at) in chains.items() if of == array}
        whole = [v for p, v in stores if p == array]
        if (len(whole) == 1 and made[whole[0]][0] == "OpCompositeConstruct" and not any(p in inner for p, _ in stores)
                and any(made[at][0] != "OpConstant" for at in inner.values())):
            values[array] = made[whole[0]][1][1:]
    if len(values) != 32:
        raise ValueError(f"{len(values)} arrays instead of 32")

    last = max(int(n) for n in re.findall(r"%(\d+)", source))
    result, read, same = [], {}, {}
    for line in lines:
        words = line.split()
        if words[:1] == ["OpStore"] and words[1] in values or words[0] in values:
            continue
        if words[0] in chains and chains[words[0]][0] in values:
            array, at = chains[words[0]]
            value, *others = values[array]
            if made[at][0] == "OpConstant":
                value = values[array][int(made[at][1][1])]
            else:
                for n, other in enumerate(others, 1):
                    result += [f"%{last + 1} = OpIEqual %bool {at} %int_{n}", f"%{last + 2} = OpSelect %float %{last + 1} {other} {value}"]
                    value = f"%{last + 2}"
                    last += 2
            read[words[0]] = value
            continue
        if words[2:3] == ["OpLoad"] and words[4] in read:
            same[words[0]] = read[words[4]]
            continue
        result.append(line)
    return "\n".join(re.sub(r"%\w+", lambda m: same.get(m[0], m[0]), line) for line in result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    with tempfile.TemporaryDirectory() as tmp:
        for name, change in [(name, short) for name in MODULES] + [("shading_change_pyramid", picks)]:
            asm = subprocess.check_output(["spirv-dis", HERE / (name + ".spv")], text=True)
            code = Path(tmp) / (name + "_short.spv")
            subprocess.run(["spirv-as", "--target-env", "spv1.5", "--preserve-numeric-ids", "-o", code, "-"],
                           input=change(asm), text=True, check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.2", code], check=True)
            output = HERE / code.name
            if check:
                if output.read_bytes() != code.read_bytes():
                    raise ValueError(f"{output} is stale")
            else:
                output.write_bytes(code.read_bytes())
            print(code.name, code.stat().st_size)


if __name__ == "__main__":
    main()
