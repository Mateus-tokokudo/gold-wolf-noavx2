//! The geometry program that completes the console's rectangle lists
//! (pipeline topology type 19, list topology 17), as the legacy layer's
//! `victory_shader::emit::rect_list_gs` does: a rectangle comes as three
//! corners of a screen-aligned rectangle, the draw goes out as a triangle
//! list and this program emits the two triangles.
//!
//! The corner between the other two is the vertex that shares x with one
//! and y with the other; the fourth vertex is `a + b - corner` for the
//! position and every output. Three vertices that differ in w, have no
//! positive w, or are not such corners stay their triangle. Both triangles
//! start with the first vertex, the one flat inputs take (Vulkan's
//! provoking vertex), so flat values need no fourth value of their own.
//!
//! Its inputs and outputs are the vertex program's: float vec4 rows at
//! their locations, and the position.

use super::words::{Module, Type, op};

const INPUT: u32 = 1;
const OUTPUT: u32 = 3;
const LOCATION: u32 = 30;
const BUILT_IN: u32 = 11;
const POSITION: u32 = 0;
const FUNCTION_CONTROL_NONE: u32 = 0;
// Execution model and modes.
const GEOMETRY: u32 = 3;
const TRIANGLES: u32 = 22;
const OUTPUT_VERTICES: u32 = 26;
const OUTPUT_TRIANGLE_STRIP: u32 = 29;
const INVOCATIONS: u32 = 0;
const EMIT_VERTEX: u16 = 218;
const END_PRIMITIVE: u16 = 219;

/// The program for a vertex program whose outputs are at `rows`.
pub fn rect_list_gs(rows: &[u32]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1); // Shader
    m.capability(2); // Geometry
    m.capability(11); // Int64 (the module's constant table declares the type)
    let void = m.ty(Type::Void);
    let f32t = m.f32();
    let bt = m.bool();
    let vec4 = m.vec(f32t, 4);
    let three = m.const_u32(3);
    let arr = m.declare(op::TYPE_ARRAY, &[vec4, three]);
    let in_ptr = m.ty(Type::Pointer(INPUT, arr));
    let in_elem = m.ty(Type::Pointer(INPUT, vec4));
    let out_ptr = m.ty(Type::Pointer(OUTPUT, vec4));
    let fn_ty = m.ty(Type::Function(void));
    // (input, output) per value: the position first, then the rows.
    let mut vars = Vec::with_capacity(rows.len() + 1);
    for k in 0..=rows.len() {
        let (i, o) = (m.variable(in_ptr, INPUT), m.variable(out_ptr, OUTPUT));
        let d: &[u32] = if k == 0 { &[BUILT_IN, POSITION] } else { &[LOCATION, rows[k - 1]] };
        m.decorate(i, d);
        m.decorate(o, d);
        vars.push((i, o));
    }
    let main = m.id();
    let interface: Vec<u32> = vars.iter().flat_map(|&(i, o)| [i, o]).collect();
    m.entry_point(GEOMETRY, main, "main", &interface);
    m.execution_mode(main, &[TRIANGLES]);
    m.execution_mode(main, &[INVOCATIONS, 1]);
    m.execution_mode(main, &[OUTPUT_TRIANGLE_STRIP]);
    m.execution_mode(main, &[OUTPUT_VERTICES, 6]);
    m.emit(op::FUNCTION, &[void, main, FUNCTION_CONTROL_NONE, fn_ty]);
    let entry = m.id();
    m.label(entry);
    let idx: [u32; 3] = [0, 1, 2].map(|k| m.const_u32(k));
    // [value][vertex]
    let corners: Vec<[u32; 3]> = vars
        .iter()
        .map(|&(i, _)| {
            idx.map(|k| {
                let p = m.value(op::ACCESS_CHAIN, in_elem, &[i, k]);
                m.value(op::LOAD, vec4, &[p])
            })
        })
        .collect();
    let comp = |m: &mut Module, v: u32, c: u32| m.value(op::COMPOSITE_EXTRACT, f32t, &[v, c]);
    let pos = corners[0];
    let x = pos.map(|v| comp(&mut m, v, 0));
    let y = pos.map(|v| comp(&mut m, v, 1));
    let w = pos.map(|v| comp(&mut m, v, 3));
    let same = |m: &mut Module, a: u32, b: u32| m.value(op::F_ORD_EQUAL, bt, &[a, b]);
    let and = |m: &mut Module, a: u32, b: u32| m.value(op::LOGICAL_AND, bt, &[a, b]);
    // One positive w, and no two vertices in one place.
    let zero = m.const_f32(0.0);
    let mut plain = m.value(op::F_ORD_GREATER_THAN, bt, &[w[0], zero]);
    for &other in &w[1..] {
        let s = same(&mut m, other, w[0]);
        plain = and(&mut m, plain, s);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (sx, sy) = (same(&mut m, x[i], x[j]), same(&mut m, y[i], y[j]));
        let together = and(&mut m, sx, sy);
        let apart = m.value(op::LOGICAL_NOT, bt, &[together]);
        plain = and(&mut m, plain, apart);
    }
    // corner[i]: vertex i is the corner between the other two (the first
    // that is).
    let mut corner: Vec<u32> = Vec::new();
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let (xa, yc) = (same(&mut m, x[i], x[a]), same(&mut m, y[i], y[c]));
        let (xc, ya) = (same(&mut m, x[i], x[c]), same(&mut m, y[i], y[a]));
        let (one, other) = (and(&mut m, xa, yc), and(&mut m, xc, ya));
        let shares = m.value(op::LOGICAL_OR, bt, &[one, other]);
        let mut here = and(&mut m, shares, plain);
        for &found in &corner {
            let earlier = m.value(op::LOGICAL_NOT, bt, &[found]);
            here = and(&mut m, here, earlier);
        }
        corner.push(here);
    }
    // The six vertices of each value.
    let sel = |m: &mut Module, c: u32, a: u32, b: u32| m.value(op::SELECT, vec4, &[c, a, b]);
    let emitted: Vec<[u32; 6]> = corners
        .iter()
        .map(|&[p0, p1, p2]| {
            let mut fourth = p0;
            for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)].into_iter().enumerate() {
                let sum = m.value(op::F_ADD, vec4, &[a, c]);
                let opposite = m.value(op::F_SUB, vec4, &[sum, at]);
                fourth = sel(&mut m, corner[k], opposite, fourth);
            }
            // Corner first: (v0, v1, v3), (v0, v3, v2). Second: (v0, v1,
            // v2), (v0, v2, v3). Third: (v0, v1, v2), (v0, v3, v1).
            let third = sel(&mut m, corner[0], fourth, p2);
            let fifth = sel(&mut m, corner[1], p2, fourth);
            let sixth = sel(&mut m, corner[0], p2, p1);
            let sixth = sel(&mut m, corner[1], fourth, sixth);
            [p0, p1, third, p0, fifth, sixth]
        })
        .collect();
    for vertex in 0..6 {
        for (k, &(_, o)) in vars.iter().enumerate() {
            m.emit(op::STORE, &[o, emitted[k][vertex]]);
        }
        m.emit(EMIT_VERTEX, &[]);
        if vertex == 2 || vertex == 5 {
            m.emit(END_PRIMITIVE, &[]);
        }
    }
    m.emit(op::RETURN, &[]);
    m.emit(op::FUNCTION_END, &[]);
    // Logical addressing, GLSL450 memory model.
    m.finish(0, 1)
}
