"""Build the test-only compute kernel from the *same* SPIR-V used for drawing.

Only the single-function, buffer-only 0a2ea81c variant is supported. Give all
ids in each module a separate namespace and let SPIRV-Tools unify types.
No floating-point optimizations or changes to contraction decorations.
"""
from pathlib import Path
import re
import subprocess
import sys


def run(*args, data=None):
    return subprocess.run(args, input=data, stdout=subprocess.PIPE, check=True).stdout


def read(blob, prefix):
    asm = run("spirv-dis", "--raw-id", "-", data=blob).decode()
    return [re.sub(r"%(\d+)", "%" + prefix + r"\1", line.strip())
            for line in asm.splitlines() if line.strip() and not line.startswith(";")]


def one(lines, pattern):
    matches = [m.groups() for line in lines if (m := re.fullmatch(pattern, line))]
    if len(matches) != 1:
        raise ValueError(f"expected one {pattern}, got {matches}")
    return matches[0]


def splice(vs, cs):
    vertex, = one(vs, r"OpDecorate (%\w+) BuiltIn VertexIndex")
    position, = one(vs, r"OpDecorate (%\w+) BuiltIn Position")
    vec, = one(vs, r"(%\w+) = OpTypeVector " + one(vs, r"(%\w+) = OpTypeFloat 32")[0] + " 4")
    stub, = one(cs, r'OpName (%\w+) "positionOf\(u1;"')
    entry, = one(vs, r'OpEntryPoint Vertex %\w+ "main" (.*)')
    if any(re.search(r"OpAtomic|OpImageWrite|OpConvertUToPtr|OpGroupNonUniform|OpKill|OpDemote", s)
           or s.endswith(" Binding 6") for s in vs):
        raise ValueError("unexpected side effects, addresses or lane dependencies")
    one(vs, r"%\w+ = OpFunction %\w+ None %\w+")
    one(vs, "OpReturn")
    stub_at = next(i for i,s in enumerate(cs) if s.startswith(stub + " = OpFunction "))
    arg, = one(cs[stub_at+1:stub_at+2], r"(%\w+) = OpFunctionParameter %\w+")
    start = next(i for i,s in enumerate(vs) if " = OpFunction " in s)
    outputs = {s.split()[0] for s in vs if " = OpVariable " in s and s.endswith(" Output")}
    locals_ = {s.split()[0] for s in vs if " = OpVariable " in s and s.endswith(" Function")}
    if position not in outputs:
        raise ValueError("unexpected position")
    # Drop the stores to varyings. All other stores must be function-local
    # or position components. Refuse an unknown destination.
    roots = {x:x for x in outputs | locals_}
    body = []
    for s in vs[start+1:]:
        p = s.split()
        if " = OpAccessChain " in s and p[4] in roots:
            roots[p[0]] = roots[p[4]]
        if p[0] == "OpStore":
            root = roots[p[1]]
            if root in outputs and root != position:
                continue
        if s == "OpReturn":
            body.extend([f"%clip_result = OpLoad {vec} {position}", "OpReturnValue %clip_result"])
        else:
            body.append(re.sub(vertex + r"\b", arg, s))
    cs[stub_at+2:cs.index("OpFunctionEnd",stub_at)+1] = body
    extra = [x for x in entry.split() if x != vertex]
    annotations, declarations, capabilities, imports = [], [], [], []
    for s in vs[:start]:
        p = s.split()
        if p[0] in ("OpCapability", "OpExtension"):
            capabilities.append(s)
        elif " = OpExtInstImport " in s:
            imports.append(s)
        elif p[0] in ("OpMemberDecorate","OpDecorate"):
            if p[1] not in outputs | {vertex}:
                annotations.append(s)
        elif " = OpType" in s or " = OpConstant" in s or " = OpVariable" in s or " = OpUndef" in s:
            if p[0] != vertex:
                declarations.append(s.replace(" Output", " Private"))
        elif p[0] not in ("OpEntryPoint","OpMemoryModel","OpName","OpMemberName","OpSource"):
            raise ValueError(s)
    result = capabilities
    for s in cs:
        if s.startswith("OpMemoryModel"):
            result.extend(imports)
            s = "OpMemoryModel PhysicalStorageBuffer64 GLSL450"
        if s.startswith("OpEntryPoint"):
            s += " " + " ".join(extra)
        if " = OpType" in s and declarations:
            result.extend(annotations + declarations)
            declarations.clear()
        result.append(s)
    return "\n".join(result).encode()


def build(source):
    # -o stdout is not portable with glslang. glslc supports a binary pipe.
    kernel = run("glslc", "--target-env=vulkan1.2", "-O0", Path(__file__).with_name("tiny.comp"), "-o", "-")
    asm = splice(read(source, "v"), read(kernel, "c"))
    joined = run("spirv-as", "--target-env", "spv1.5", "-", "-o", "-", data=asm)
    result = run("spirv-opt", "--skip-validation", "--remove-duplicates", "--strip-debug",
                 "--ssa-rewrite", "--eliminate-dead-code-aggressive",
                 "--eliminate-dead-branches", "--eliminate-dead-code-aggressive",
                 "--remove-unused-interface-variables", "-", "-o", "-", data=joined)
    # V2's overlapping vector loads use a 4-byte array stride even for uint2.
    run("spirv-val", "--target-env", "vulkan1.3", "--skip-block-layout", "-", data=result)
    return result


if __name__ == "__main__":
    sys.stdout.buffer.write(build(Path(sys.argv[1]).read_bytes()))
