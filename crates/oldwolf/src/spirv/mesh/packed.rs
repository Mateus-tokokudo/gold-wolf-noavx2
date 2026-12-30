use victory_shader::gfx10::{Fields, Instruction, Operand};

// owstamp:skip-begin
#[path = "../../spirv_mesh/window.rs"]
pub(super) mod window;
// owstamp:skip-end
const EXEC: Operand = Operand::Scalar {
    code: 126,
    dwords: 2,
};
const V0: Operand = Operand::Vector { reg: 0, dwords: 1 };

/// Recognize the packed-index load and arithmetic inside the lane guard.
/// This establishes the input format and corner order. The original count
/// calculation, export mask and vertex outputs must be qualified separately.
pub(super) fn sources(insts: &[Instruction]) -> impl Iterator<Item = usize> + '_ {
    let mut semantic = Vec::new();
    for inst in insts {
        if !matches!(inst.name(), Some("s_nop" | "s_waitcnt" | "s_waitcnt_vscnt")) {
            semantic.push(inst);
        }
    }
    let starts: Vec<_> = semantic
        .windows(13)
        .filter(|win| packed_load(win).is_some())
        .map(|win| win[0].offset)
        .collect();
    starts.into_iter()
}

/// Count exports that preserve the packed corner order and set the cull bit
/// when any of the three local indices is outside the vertex range.
pub(super) fn bounds_exports(insts: &[Instruction]) -> usize {
    insts
        .windows(10)
        .filter(|win| bounds_export(win).is_some())
        .count()
}

fn bounds_export(win: &[Instruction]) -> Option<()> {
    let [
        extract1,
        extract2,
        extract0,
        cmp1,
        cmp2,
        cmp0,
        or1,
        or2,
        select,
        export,
    ] = win
    else {
        return None;
    };
    let (corner1, [word, bit1, width1]) = valu(extract1, "v_bfe_u32")?;
    let (corner2, [word2, bit2, width2]) = valu(extract2, "v_bfe_u32")?;
    if word != word2
        || number(bit1) != Some(10)
        || number(bit2) != Some(20)
        || number(width1) != Some(10)
        || number(width2) != Some(10)
        || corner1 == corner2
        || corner1 == word
        || corner2 == word
    {
        return None;
    }
    let corner0 = and(extract0, word, 1023)?;
    if [word, corner1, corner2].contains(&corner0) {
        return None;
    }
    let mut masks = Vec::with_capacity(5);
    let mut vertices = None;
    for (index, (cmp, corner)) in [(cmp1, corner1), (cmp2, corner2), (cmp0, corner0)]
        .into_iter()
        .enumerate()
    {
        let (dst, [count, value]) = valu(cmp, "v_cmp_le_u32")?;
        if value != corner
            || !matches!(count, Operand::Scalar { dwords: 1, .. })
            || vertices.is_some_and(|first| first != count)
            || masks.iter().any(|&(reg, _)| reg == dst)
        {
            return None;
        }
        vertices = Some(count);
        masks.push((dst, 1 << index));
    }
    for inst in [or1, or2] {
        let Fields::Sop {
            dst: Some(dst),
            src,
            ..
        } = inst.fields(true)
        else {
            return None;
        };
        let [a, b] = *src.as_slice() else { return None };
        if inst.name() != Some("s_or_b64") {
            return None;
        }
        let joined = mask_bits(&masks, a)? | mask_bits(&masks, b)?;
        masks.push((dst, joined));
    }
    let (dst, [ok, culled, condition]) = valu(select, "v_cndmask_b32")?;
    if ok != word || number(culled) != Some(0x8000_0000) || mask_bits(&masks, condition)? != 7 {
        return None;
    }
    matches!(export.fields(true),
        Fields::Exp { target: 20, src: [Some(value), None, None, None], compr: false, done: true, .. }
        if value == dst
    ).then_some(())
}

fn mask_bits(masks: &[(Operand, u8)], reg: Operand) -> Option<u8> {
    masks
        .iter()
        .rev()
        .find(|&&(dst, _)| dst == reg)
        .map(|&(_, bits)| bits)
}

fn packed_load(win: &[&Instruction]) -> Option<()> {
    let [
        save,
        guard,
        branch,
        add,
        scale,
        load,
        shift1,
        shift2,
        mask0,
        mask1,
        mask2,
        combine,
        restore,
    ] = win
    else {
        return None;
    };
    let (slot, [base_triangle, lane]) = valu(add, "v_add_nc_u32")?;
    let (address, [scaled_slot, shift, base]) = valu(scale, "v_lshl_add_u32")?;
    if !matches!(base_triangle, Operand::Scalar { dwords: 1, .. })
        || lane != V0
        || scaled_slot != slot
        || number(shift) != Some(2)
        || !matches!(base, Operand::Scalar { dwords: 1, .. })
    {
        return None;
    }
    let (mask, [count, lane]) = valu(guard, "v_cmpx_gt_u32")?;
    if mask != EXEC || lane != V0 || !matches!(count, Operand::Scalar { dwords: 1, .. }) {
        return None;
    }
    let saved = mov_exec(save, false)?;
    if branch.name() != Some("s_cbranch_execz") {
        return None;
    }
    let Fields::Sopp { imm } = branch.fields(true) else {
        return None;
    };
    let target = (branch.offset + 4).checked_add_signed(isize::from(imm as i16) * 4)?;
    if target != restore.offset || mov_exec(restore, true)? != saved {
        return None;
    }

    let Fields::Buffer {
        data: Some(word),
        addr,
        rsrc,
        soffset,
        offset: 0,
        offen: true,
        idxen: false,
        format: None,
        lds: false,
        tfe: false,
        ..
    } = load.fields(true)
    else {
        return None;
    };
    if load.name() != Some("buffer_load_dword")
        || addr != address
        || !matches!(rsrc, Operand::Scalar { dwords: 4, .. })
        || number(soffset) != Some(0)
    {
        return None;
    }
    let (part1, [offset1, word1]) = valu(shift1, "v_lshlrev_b32")?;
    let (part2, [offset2, word2]) = valu(shift2, "v_lshlrev_b32")?;
    if word1 != word
        || word2 != word
        || number(offset1) != Some(3)
        || number(offset2) != Some(6)
        || part1 == word
        || part2 == word
        || part1 == part2
    {
        return None;
    }
    let corner0 = and(mask0, word, 0x7f)?;
    let corner1 = and(mask1, part1, 0x0001_fc00)?;
    let corner2 = and(mask2, part2, 0x07f0_0000)?;
    if corner0 == part1
        || corner0 == part2
        || corner1 == part2
        || corner1 == corner0
        || corner2 == corner0
        || corner2 == corner1
    {
        return None;
    }
    let (_, mut args) = valu::<3>(combine, "v_or3_b32")?;
    for corner in [corner0, corner1, corner2] {
        let source = args.iter_mut().find(|source| **source == corner)?;
        *source = Operand::Const(128);
    }
    Some(())
}

fn mov_exec(inst: &Instruction, restore: bool) -> Option<Operand> {
    if inst.name() != Some("s_mov_b64") {
        return None;
    }
    let Fields::Sop {
        dst: Some(dst),
        src,
        ..
    } = inst.fields(true)
    else {
        return None;
    };
    let (exec, saved) = if restore {
        (dst, *src.first()?)
    } else {
        (*src.first()?, dst)
    };
    (exec == EXEC
        && saved != EXEC
        && matches!(
            saved,
            Operand::Scalar {
                code: 0..=104,
                dwords: 2
            }
        ))
    .then_some(saved)
}

fn and(inst: &Instruction, source: Operand, mask: u32) -> Option<Operand> {
    let (dst, [a, b]) = valu(inst, "v_and_b32")?;
    ((a == source && number(b) == Some(mask)) || (b == source && number(a) == Some(mask)))
        .then_some(dst)
}

fn valu<const N: usize>(inst: &Instruction, name: &str) -> Option<(Operand, [Operand; N])> {
    if inst.name() != Some(name) {
        return None;
    }
    let Fields::Valu(v) = inst.fields(true) else {
        return None;
    };
    if v.neg != 0
        || v.abs != 0
        || v.omod != 0
        || v.clamp
        || v.sdwa.is_some()
        || v.dpp.is_some()
        || v.opsel != 0
        || v.carry.is_some()
    {
        return None;
    }
    Some((v.dst?, v.src.try_into().ok()?))
}

fn number(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(n) => Some(n),
        Operand::Const(n @ 128..=192) => Some(u32::from(n) - 128),
        Operand::Scalar {
            code: 125,
            dwords: 1,
        } => Some(0),
        _ => None,
    }
}
