//! The triangle loads of the console's mesh shaders beyond the plain one the
//! first translation takes ([`super::sources`]): the descriptor loaded again
//! behind the lane guard, and groups that hold several copies of one small
//! meshlet. Only the second translation looks for these.

use victory_shader::gfx10::{Fields, Instruction, Operand};

use super::{EXEC, V0, and, mov_exec, number, valu};

/// What one lane's triangle word goes through before the export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::spirv::mesh) enum Triangles {
    /// The meshlet's three local vertices as stored.
    Plain,
    /// The same, plus the lane's own first vertex: a group holds several
    /// copies of one small meshlet, one after the other.
    Copies,
}

/// Recognize the packed-index load and arithmetic inside the lane guard.
/// This establishes the input format and corner order. The original count
/// calculation, export mask and vertex outputs must be qualified separately.
pub(in crate::spirv::mesh) fn sources(insts: &[Instruction]) -> impl Iterator<Item = (usize, Triangles)> + '_ {
    let mut semantic = Vec::new();
    for inst in insts {
        if !matches!(inst.name(), Some("s_nop" | "s_waitcnt" | "s_waitcnt_vscnt")) {
            semantic.push(inst);
        }
    }
    let mut starts = Vec::new();
    for at in 0..semantic.len() {
        // The buffer's descriptor may be loaded again behind the guard.
        let mut win: Vec<&Instruction> = semantic[at..].iter().copied().take(15).collect();
        let reload = (win.get(3).is_some_and(|inst| inst.name() == Some("s_load_dwordx4")))
            .then(|| win.remove(3));
        let kind = if win.get(..13).is_some_and(|win| packed_load(win, reload).is_some()) {
            Triangles::Plain
        } else if win.get(..14).is_some_and(|win| copies_load(win, reload).is_some()) {
            Triangles::Copies
        } else {
            continue;
        };
        starts.push((semantic[at].offset, kind));
    }
    starts.into_iter()
}

/// The lane guard around a triangle load: `exec` is saved, narrowed to the
/// lanes below a count, and `restore` is where the branch around it lands.
fn guarded(save: &Instruction, branch: &Instruction, restore: &Instruction) -> Option<()> {
    let saved = mov_exec(save, false)?;
    if branch.name() != Some("s_cbranch_execz") {
        return None;
    }
    let Fields::Sopp { imm } = branch.fields(true) else {
        return None;
    };
    let target = (branch.offset + 4).checked_add_signed(isize::from(imm as i16) * 4)?;
    (target == restore.offset && mov_exec(restore, true)? == saved).then_some(())
}

/// A whole dword read at `addr`, off a descriptor from before the guard or
/// from `reload`: the register it lands in.
fn word_load(load: &Instruction, addr: Operand, reload: Option<&Instruction>) -> Option<Operand> {
    let Fields::Buffer {
        data: Some(word),
        addr: at,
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
    let loaded = match reload.map(|inst| inst.fields(true)) {
        None => None,
        Some(Fields::Smem { data, .. }) => Some(data),
        Some(_) => return None,
    };
    (load.name() == Some("buffer_load_dword")
        && at == addr
        && matches!(rsrc, Operand::Scalar { dwords: 4, .. })
        && loaded.is_none_or(|data| data == Some(rsrc))
        && number(soffset) == Some(0))
    .then_some(word)
}

/// The load for [`Triangles::Copies`], followed register by register, since
/// the compiler reuses them freely here.
fn copies_load(win: &[&Instruction], reload: Option<&Instruction>) -> Option<()> {
    let [save, guard, branch, add, scale, load, corner0, corner1, corner2, first0, first1, first2, combine, restore] = win
    else {
        return None;
    };
    guarded(save, branch, restore)?;
    let (mask, [lane, count]) = valu(guard, "v_cmpx_lt_u32")?;
    if mask != EXEC || lane != V0 || !matches!(count, Operand::Vector { dwords: 1, .. }) {
        return None;
    }
    let (slot, [first, local]) = valu(add, "v_add_nc_u32")?;
    let (address, [scaled, shift, base]) = valu(scale, "v_lshl_add_u32")?;
    let register = |op: Operand| matches!(op, Operand::Vector { dwords: 1, .. });
    if ![first, local].into_iter().all(register)
        || first == local
        || scaled != slot
        || number(shift) != Some(2)
        || !matches!(base, Operand::Scalar { dwords: 1, .. })
    {
        return None;
    }
    let word = word_load(load, address, reload)?;

    // What each register holds: the word, corner `n`, or corner `n` moved to
    // its place in the export.
    #[derive(Clone, Copy, PartialEq)]
    enum Holds {
        Word,
        Corner(u32),
        Placed(u32),
    }
    let mut held: Vec<(Operand, Holds)> = vec![(word, Holds::Word)];
    let holds = |held: &[(Operand, Holds)], op: Operand| held.iter().find(|&&(reg, _)| reg == op).map(|&(_, h)| h);
    let mut own = None;
    let put = |held: &mut Vec<(Operand, Holds)>, reg: Operand, what: Holds| {
        held.retain(|&(old, _)| old != reg);
        held.push((reg, what));
    };
    for (n, inst) in [corner0, corner1, corner2].into_iter().enumerate() {
        let n = n as u32;
        let (dst, source) = if n == 0 {
            let (dst, [a, b]) = valu(inst, "v_and_b32")?;
            let source = match (number(a), number(b)) {
                (Some(0x7f), None) => b,
                (None, Some(0x7f)) => a,
                _ => return None,
            };
            (dst, source)
        } else {
            let (dst, [source, bit, width]) = valu(inst, "v_bfe_u32")?;
            if number(bit) != Some(7 * n) || number(width) != Some(7) {
                return None;
            }
            (dst, source)
        };
        if holds(&held, source) != Some(Holds::Word) {
            return None;
        }
        put(&mut held, dst, Holds::Corner(n));
    }
    for (n, inst) in [first0, first1, first2].into_iter().enumerate() {
        let n = n as u32;
        let (dst, [a, b]) = if n == 0 {
            valu(inst, "v_add_nc_u32")?
        } else {
            let (dst, [a, b, place]) = valu(inst, "v_add_lshl_u32")?;
            if number(place) != Some(10 * n) {
                return None;
            }
            (dst, [a, b])
        };
        let corner = Some(Holds::Corner(n));
        let added = match (holds(&held, a), holds(&held, b)) {
            (x, None) if x == corner => b,
            (None, x) if x == corner => a,
            _ => return None,
        };
        if !register(added) || own.is_some_and(|own| own != added) {
            return None;
        }
        own = Some(added);
        put(&mut held, dst, Holds::Placed(n));
        // The last addition may write over the copy's first vertex.
        if dst == added && n != 2 {
            return None;
        }
    }
    let (_, args) = valu::<3>(combine, "v_or3_b32")?;
    let mut seen = 0;
    for arg in args {
        let Some(Holds::Placed(n)) = holds(&held, arg) else {
            return None;
        };
        seen |= 1 << n;
    }
    (seen == 7).then_some(())
}

fn packed_load(win: &[&Instruction], reload: Option<&Instruction>) -> Option<()> {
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
    guarded(save, branch, restore)?;
    let word = word_load(load, address, reload)?;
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
