//! Draws of meshes whose groups are not simply their meshlets: groups that
//! hold several copies of one small meshlet, groups that wrap around the
//! meshlets, and groups that take their meshlet from a list of elements.
//!
//! The first two depend on the mesh alone. Their draw commands, one per group,
//! are written once per mesh and kept beside its indices, so such a draw costs
//! no compute. Only a list, which the title rebuilds, needs a dispatch.

use std::sync::{OnceLock, atomic::AtomicU64};

use anyhow::{Context, Result, bail, ensure};

use super::{MeshListBinding, resolve_buffer_slot, resolve_descriptor, resolve_list, sample};
use crate::{
    direct::{
        Device,
        descriptors::{Look, MeshView, Slot},
        reach::Reach,
        root::RootView,
    },
    spirv::mesh::vertex::{
        ConstExpr, MeshDescriptor,
        copies::{Copies, CopyLists, Listing},
    },
};

pub(super) const COPIES_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_copies.spv"));
pub(super) const ELEMENTS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_elements.spv"));

/// The longest table of commands kept per mesh (80 KiB).
pub(super) const TABLE_GROUPS: u32 = 4_096;
/// The table of a mesh whose draws take their group count from the GPU.
const INDIRECT_TABLE_GROUPS: u32 = 2_048;
const MIN_TABLE_GROUPS: u32 = 256;

/// `OLDWOLF_MESH_TABLES=0`: draws that wrap around their meshlets build their
/// commands per draw, as before.
pub(super) fn tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_MESH_TABLES").is_none_or(|v| v != "0"))
}

/// What one draw asks for beyond the topology and the list.
#[derive(Clone)]
pub(in crate::direct) struct CopiesDraw {
    /// A group holds `1 << shift` copies.
    pub(super) shift: u8,
    /// Where the GPU finds the list's first entry.
    pub(super) record: Option<Record>,
    /// Why the draw's list could not be found. It matters only if the mesh
    /// has more than one meshlet to pick from.
    pub(super) unlisted: Option<String>,
}

#[derive(Clone)]
pub(in crate::direct) struct Record {
    pub(super) handle: u64,
    pub(super) descriptor: MeshView,
    pub(super) offset: u64,
}

fn word(root: &impl RootView, slot: u8, dword: u32) -> Result<u32> {
    root.word_at(usize::from(slot), dword as usize)
        .with_context(|| format!("mesh copies constant {slot}:{dword} unbound"))
}

fn eval(root: &impl RootView, e: ConstExpr) -> Result<u32> {
    Ok(e.eval(word(root, e.slot, e.dword)?))
}

pub(super) fn resolve(
    copies: Copies,
    device: &Device,
    views: &mut Look<'_>,
    root: &impl RootView,
    heaps: [u64; 2],
    dynamic_sync: &mut Reach,
) -> Result<(Option<MeshListBinding>, CopiesDraw)> {
    let bits = word(root, copies.slot, copies.dword)?;
    let mut draw = CopiesDraw { shift: copies.shift(bits), record: None, unlisted: None };
    // Several copies per group are always of a mesh's only meshlet.
    let list = match (copies.listing(bits), copies.lists) {
        (Listing::None, _) | (_, None) => None,
        _ if draw.shift > 0 => None,
        (Listing::Near, Some(lists)) => Some(resolve_list(lists.near, device, views, root, heaps, dynamic_sync)),
        (Listing::Recorded, Some(lists)) => {
            Some(recorded(lists, device, views, root, heaps, dynamic_sync).map(|(list, record)| {
                draw.record = Some(record);
                list
            }))
        }
    };
    let list = match list.transpose() {
        Ok(list) => list,
        Err(error) => {
            draw.unlisted = Some(format!("{error:#}"));
            None
        }
    };
    Ok((list, draw))
}

/// The list a record on the GPU points into. Its descriptor's index is a
/// constant of the title's.
fn recorded(
    lists: CopyLists,
    device: &Device,
    views: &mut Look<'_>,
    root: &impl RootView,
    heaps: [u64; 2],
    dynamic_sync: &mut Reach,
) -> Result<(MeshListBinding, Record)> {
    let MeshDescriptor::Indexed { table_slot, heap, .. } = lists.near.descriptor else {
        bail!("unqualified copy list descriptor")
    };
    let table = if heap {
        MeshDescriptor::Heap { byte_offset: 0 }
    } else {
        MeshDescriptor::Table { slot: table_slot, byte_offset: 0 }
    };
    let table = resolve_descriptor(table, root, heaps)?;
    let at = resolve_descriptor(lists.record, root, heaps)?;
    let record = Record {
        handle: at,
        descriptor: resolve_buffer_slot(device, views, at, dynamic_sync)?,
        offset: u64::from(eval(root, lists.record_at)?),
    };
    ensure!(record.offset + 4 <= record.descriptor.byte_len(), "copy record outside its buffer");

    let at = resolve_descriptor(lists.index, root, heaps)?;
    views.sync_now(device, at);
    dynamic_sync.push(at);
    let index = list_index(views.slot(at), at, u64::from(lists.index_at))?;
    let handle = table + u64::from(index) * 32;
    let list = MeshListBinding {
        handle,
        descriptor: resolve_buffer_slot(device, views, handle, dynamic_sync)?,
        base_elem: 0,
        entry_mask: lists.near.entry_mask,
    };
    Ok((list, record))
}

/// The word at `offset` of what the slot `at` holds: the index of a recorded
/// list's descriptor.
///
/// The mesh program reads the same word itself, on the card. So it stands in
/// the title's memory from the submit until the card is done with the draw,
/// and a recorder, which prepares a draw between the two, reads what the card
/// will. While the title still records its list, the word may not be there yet.
///
/// From an empty slot the card reads zero, so the mesh program goes on with the
/// first list. For a few frames of a run the title draws that way.
fn list_index(slot: Option<Slot>, at: u64, offset: u64) -> Result<u32> {
    if matches!(slot, Some(Slot::Null)) {
        return Ok(0);
    }
    let address = match &slot {
        Some(Slot::Constant { address, size } | Slot::Plain { address, size, .. }) if offset + 4 <= u64::from(*size) => Some(address + offset),
        Some(Slot::Buffer(buffer)) if offset + 4 <= buffer.byte_len() => buffer.guest_address().map(|a| a + offset),
        _ => None,
    }
    .filter(|&a| a.is_multiple_of(4) && crate::guest::root_range_access(a, 4, false))
    .with_context(|| {
        // Such a draw is left out: say what stood in the slot.
        let slot = match &slot {
            Some(Slot::Constant { address, size }) => format!("constant {address:#x}+{size}"),
            Some(Slot::Plain { address, size, .. }) => format!("plain {address:#x}+{size}"),
            Some(Slot::Buffer(b)) => format!("buffer {:x?}+{}", b.guest_address(), b.byte_len()),
            Some(_) => "another kind".to_owned(),
            None => "nothing".to_owned(),
        };
        format!("copy list index out of reach: slot {at:#x} holds {slot}, offset {offset}")
    })?;
    // SAFETY: the title's memory holds four readable bytes at `address`.
    Ok(unsafe { (address as *const u32).read_volatile() })
}

/// Where a draw's commands come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Plan {
    /// Group `g` draws meshlet `g`: the mesh's own commands.
    Meshlets,
    /// The mesh's table of commands for `groups` groups.
    Table { groups: u32 },
    /// Commands made for this draw.
    PerDraw,
}

/// `meshlets` is `None` where the CPU cannot read the mesh, `groups` where the
/// GPU decides.
pub(super) fn plan(shift: u8, listed: bool, meshlets: Option<u32>, groups: Option<u32>) -> Result<Plan> {
    if shift > 0 {
        ensure!(meshlets.is_none_or(|n| n == 1), "{} copies per group of a mesh of {meshlets:?} meshlets", 1 << shift);
        let groups = groups.unwrap_or(INDIRECT_TABLE_GROUPS);
        ensure!(groups <= 1 << 16, "{groups} groups of copies");
        return Ok(Plan::Table { groups });
    }
    if listed && meshlets != Some(1) {
        return Ok(Plan::PerDraw);
    }
    Ok(match (groups, meshlets) {
        (Some(groups), Some(n)) if groups <= n => Plan::Meshlets,
        (Some(groups), _) if groups <= TABLE_GROUPS => Plan::Table { groups },
        (None, Some(n)) if n.saturating_mul(16) <= TABLE_GROUPS => {
            Plan::Table { groups: (n * 16).max(INDIRECT_TABLE_GROUPS) }
        }
        _ => Plan::PerDraw,
    })
}

/// How many commands to keep for draws of up to `groups` groups.
pub(super) fn table_size(groups: u32) -> u32 {
    groups.next_power_of_two().max(MIN_TABLE_GROUPS)
}

pub(super) fn note(plan: Plan, shift: u8, label: &str, meshlets: Option<u32>, groups: Option<u32>) {
    static N: AtomicU64 = AtomicU64::new(0);
    if let Some(n) = sample(&N) {
        println!("oldwolf mesh copies | n={n} {label} copies={} meshlets={meshlets:?} groups={groups:?} {plan:?}", 1 << shift);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recorder comes after the title wrote the word, wherever its thread
    /// was when the draw was recorded.
    #[test]
    fn a_list_index_is_read_as_it_stands() {
        let word = std::sync::atomic::AtomicU32::new(7);
        let slot = |size| Some(Slot::Constant { address: word.as_ptr().addr() as u64 - 2040, size });
        assert_eq!(list_index(slot(2048), 0x40, 2040).unwrap(), 7);
        word.store(9, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(list_index(slot(2048), 0x40, 2040).unwrap(), 9);
        let why = |slot, offset| list_index(slot, 0x40, offset).unwrap_err().to_string();
        assert!(why(slot(2040), 2040).contains("slot 0x40 holds constant"), "past the end of the buffer");
        assert!(why(slot(2048), 2042).contains("offset 2042"), "not a whole word");
        assert_eq!(list_index(Some(Slot::Null), 0x40, 2040).unwrap(), 0, "as the card reads an empty slot");
        assert!(why(None, 2040).contains("holds nothing"));
    }

    #[test]
    fn plans_follow_the_mesh() {
        // Copies: a table, whatever the group count's source.
        assert_eq!(plan(3, true, Some(1), Some(2)).unwrap(), Plan::Table { groups: 2 });
        assert_eq!(plan(1, false, None, None).unwrap(), Plan::Table { groups: INDIRECT_TABLE_GROUPS });
        assert!(plan(2, false, Some(3), Some(2)).is_err());
        // One meshlet needs no list.
        assert_eq!(plan(0, true, Some(1), Some(7)).unwrap(), Plan::Table { groups: 7 });
        assert_eq!(plan(0, true, Some(9), Some(7)).unwrap(), Plan::PerDraw);
        assert_eq!(plan(0, true, None, Some(7)).unwrap(), Plan::PerDraw);
        assert_eq!(plan(0, false, Some(9), Some(9)).unwrap(), Plan::Meshlets);
        assert_eq!(plan(0, false, Some(9), Some(10)).unwrap(), Plan::Table { groups: 10 });
        assert_eq!(plan(0, false, Some(9), Some(TABLE_GROUPS + 1)).unwrap(), Plan::PerDraw);
        assert_eq!(plan(0, false, Some(256), None).unwrap(), Plan::Table { groups: 4096 });
        assert_eq!(plan(0, false, Some(257), None).unwrap(), Plan::PerDraw);
        assert_eq!(plan(0, false, None, None).unwrap(), Plan::PerDraw);
        assert_eq!((table_size(2), table_size(257)), (256, 512));
    }
}
