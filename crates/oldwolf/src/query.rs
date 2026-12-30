//! Query heaps (device slot 39). Like the legacy layer, the heap only keeps
//! its description: no query produces a result yet.

use std::ptr;

use crate::{
    com::{self, HResult, Header, Iid, Ref, Table, This, guid},
    direct::Device,
};

const IID: Iid = guid(0x0d9658ae, 0xed45, 0x469e, [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4]);
const PAGEABLE: Iid = guid(0x63ee58fb, 0x1268, 0x4835, [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6]);
const DEVICE_CHILD: Iid = guid(0x905db94b, 0xa00c, 0x4140, [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57]);
const OBJECT: Iid = guid(0xc4fec28f, 0x7966, 0x4e95, [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8]);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    kind: u32,
    count: u32,
    nodes: u32,
}

#[repr(C)]
pub(crate) struct QueryHeap {
    header: Header,
    desc: Desc,
    device: Ref<Device>,
}

impl QueryHeap {
    pub(crate) fn accepts(&self, device: &Device, kind: u32, first: u32, count: u32) -> bool {
        let expected_heap = match kind {
            0 | 1 => 0,
            2 => 1,
            3 => 2,
            _ => return false,
        };
        ptr::eq(&*self.device, device) && self.desc.kind == expected_heap
            && first.checked_add(count).is_some_and(|end| end <= self.desc.count)
    }
}

// SAFETY: the ABI header is first and this interface has a static vtable.
unsafe impl com::Object for QueryHeap {
    const IIDS: &'static [Iid] = &[IID, PAGEABLE, DEVICE_CHILD, OBJECT];
    fn matches_table(table: *const *const ()) -> bool {
        table == METHODS.0.as_ptr()
    }
}

static METHODS: Table<24> = {
    let mut t = com::base::<QueryHeap, 24, 11>();
    t[7] = parent as *const ();
    Table(t)
};

pub(crate) unsafe extern "system" fn create(
    this: This,
    desc: *const Desc,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    if !unsafe { com::supports::<QueryHeap>(iid) } {
        return com::NO_INTERFACE;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if out.is_null() {
        return com::FALSE;
    }
    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 4 {
        println!("oldwolf query heap | slot=39 kind={} count={} results=none", desc.kind, desc.count);
    }
    let heap = QueryHeap { header: Header::new(&METHODS), desc, device };
    unsafe { out.write(Ref::new(heap).into_raw()) };
    com::OK
}

unsafe extern "system" fn parent(this: This, iid: *const Iid, out: *mut This) -> HResult {
    let heap = unsafe { &*this.cast::<QueryHeap>() };
    let device = (&*heap.device as *const Device).cast_mut().cast();
    unsafe { com::query::<Device>(device, iid, out) }
}
