"""Generate the three FSR accumulation tiles from the checked-in AMD modules.

Run with Python 3 and Vulkan SDK SPIRV-Tools. Use --check to verify them.
The hashes pin the audited control flow, tap order, type and interface IDs.
No game shader, floating point optimization pass or GLSL recompile is involved.
"""
import argparse
import hashlib
from functools import cache
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent

# Source SHA-256, pixel ID, half-pixel constant, ID of the center texel.
# All three versions have the same relative instruction IDs in the filter.
MODULES = {
    "accumulate": ("105ef9adf37999c1e34efb3485d704281411326a91e8d0b2bf1a31048d3e2a22", 2325, 824, 5500),
    "accumulate_packed": ("04fee89401a6da13521ee946ef3acf906ce090cf43c0c46d51378986fed59c03", 2394, 896, 5569),
    "accumulate_sharpen": ("218f120e2b895d6b1bb0ac22ed5d9f937f53cef20a2851ca1316dc6b0b93a30f", 2304, 809, 5476),
}

TYPES = """
%length = OpConstant %uint 64
%acq_rel_shared = OpConstant %uint 264
%pitch = OpConstant %int 8
%seven = OpConstant %int 7
%mask = OpConstantComposite %v2int %seven %seven
%one = OpConstantComposite %v2int %int_1 %int_1
%colors = OpTypeArray %v3float %length
%tilePtr = OpTypePointer Workgroup %colors
%colorPtr = OpTypePointer Workgroup %v3float
%tile = OpVariable %tilePtr Workgroup
"""


def tile(source, pixel, half, center):
    lines = [s.strip() for s in source.splitlines()]

    # Refer to the packed version's IDs throughout, rebased for plain and sharp.
    def ref(n):
        return f"%{n + center - 5569}"

    @cache
    def at(n):
        return next(i for i, s in enumerate(lines) if s.startswith(ref(n) + " = "))

    def flat(name, vector):
        return f"""
%{name}x = OpCompositeExtract %int %{vector} 0
%{name}y = OpCompositeExtract %int %{vector} 1
%{name}row = OpIMul %int %{name}y %pitch
%{name} = OpIAdd %int %{name}x %{name}row
"""

    # Every lane reaches this point, after reprojection reconverges. Mirror
    # floor((pixel + 0.5) * downscale) for the workgroup's top left pixel.
    # One lane per source position, with the original clamping at the edges.
    preload = f"""
%local = OpBitwiseAnd %v2int %{pixel} %mask
%base = OpISub %v2int %{pixel} %local
%fbase = OpConvertSToF %v2float %base
%middle = OpFAdd %v2float %fbase %{half}
%scaled = OpFMul %v2float %middle {ref(5846)}
%floored = OpExtInst %v2float %1 Floor %scaled
%first = OpConvertFToS %v2int %floored
%origin = OpISub %v2int %first %one
{ref(5637)} = OpIAdd %v2int %origin %local
"""
    # Copy the actual clamp, loads, exposure, RGB -> YCoCg, in order.
    preload += "\n".join(lines[at(5637)+1:at(5644)]) + flat("slot", "local")
    preload += f"""
%dst = OpAccessChain %colorPtr %tile %slot
OpStore %dst {ref(5976)}
OpControlBarrier %uint_2 %uint_2 %acq_rel_shared
OpBranch {ref(5674)}
"""

    # The final filter already reconstructs exactly the same *unclamped*
    # coordinates in exactly the same order, even on the reversed axes.
    # Read there instead of materializing nine private float3s per pixel.
    lookup = f"""
%relative = OpISub %v2int {ref(5735)} %origin
{flat("tap", "relative")}
%src = OpAccessChain %colorPtr %tile %tap
{ref(5665)} = OpLoad %v3float %src
"""
    # When the optional per-tap conversion ran, the weighted sum did not.
    # Move that pure expression to the other arm of the sum's original if.
    conversion = "\n".join(lines[at(5665)+1:lines.index(f"OpStore {ref(5664)} {ref(6072)}")])
    result = []
    for i, line in enumerate(lines):
        if line.startswith("OpEntryPoint "):
            line += " %tile"
        if " = OpFunction " in line:
            result.append(TYPES)
        if i == at(5515):  # private color array
            continue
        if at(5605) < i < at(5674):
            if i == at(5605) + 1:
                result.append(preload)
            continue
        if i == at(5741):
            result.append(lookup)
        if line.startswith("OpBranchConditional " + ref(5741) + " "):
            line = f"OpBranchConditional {ref(5741)} {ref(5742)} %convert"
        if i in (at(5749), at(5777), at(5778)):
            continue
        if i == at(5750):
            line = f"{ref(5750)} = OpCopyObject %v3float {ref(5665)}"
        if i == at(5762):
            result.extend(["%convert = OpLabel", conversion, f"OpBranch {ref(5762)}", line,
                           f"{ref(5778)} = OpPhi %v3float {ref(5665)} {ref(5742)} {ref(6072)} %convert"])
            continue
        if i in (at(5762)+1, at(5762)+2):
            line = line.replace(ref(5721), "%convert")
        result.append(line)
    return "\n".join(result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    with tempfile.TemporaryDirectory() as tmp:
        for name, (digest, *ids) in MODULES.items():
            path = HERE / (name + ".spv")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Review the new {path} before regenerating")
            asm = subprocess.check_output(["spirv-dis", path], text=True)
            code = Path(tmp) / (name + "_tile.spv")
            subprocess.run(["spirv-as", "--target-env", "spv1.5", "--preserve-numeric-ids", "-o", code, "-"],
                           input=tile(asm, *ids), text=True, check=True)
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
