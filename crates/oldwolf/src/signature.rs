//! Command signatures (device slot 41): the record layout of indirect
//! execution.

use std::ptr;

use crate::{
    com::{self, HResult, Header, Iid, Ref, Table, This, guid},
    direct::Device,
};

const IID: Iid = guid(0xc36a797c, 0xec80, 0x4f0a, [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1]);
const PAGEABLE: Iid = guid(0x63ee58fb, 0x1268, 0x4835, [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6]);
const DEVICE_CHILD: Iid = guid(0x905db94b, 0xa00c, 0x4140, [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57]);
const OBJECT: Iid = guid(0xc4fec28f, 0x7966, 0x4e95, [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8]);

#[repr(C)]
pub(crate) struct Desc {
    stride: u32,
    count: u32,
    /// Each a type and up to three 32-bit fields.
    arguments: *const [u32; 4],
    nodes: u32,
}

#[repr(C)]
pub(crate) struct Signature {
    header: Header,
    pub(crate) stride: u32,
    pub(crate) arguments: Vec<[u32; 4]>,
    device: Ref<Device>,
}

impl Signature {
    pub(crate) fn kind(&self, device: &Device) -> Option<IndirectKind> {
        if !ptr::eq(&*self.device, device) || !self.stride.is_multiple_of(4) {
            return None;
        }
        let kind = match self.arguments.as_slice() {
            [[0, ..]] => IndirectKind::Draw,
            [[1, ..]] => IndirectKind::DrawIndexed,
            [[2, ..]] | [[105, 0, ..]] => IndirectKind::Dispatch,
            [[10, ..]] => IndirectKind::Mesh,
            _ => return None,
        };
        (self.stride >= kind.bytes()).then_some(kind)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum IndirectKind {
    Draw = 0,
    DrawIndexed = 1,
    Dispatch = 2,
    Mesh = 3,
}

impl IndirectKind {
    pub(crate) fn bytes(self) -> u32 {
        match self {
            Self::Draw => 16,
            Self::DrawIndexed => 20,
            Self::Dispatch | Self::Mesh => 12,
        }
    }
}

// SAFETY: the ABI header is first and this interface has a static vtable.
unsafe impl com::Object for Signature {
    const IIDS: &'static [Iid] = &[IID, PAGEABLE, DEVICE_CHILD, OBJECT];
    fn matches_table(table: *const *const ()) -> bool {
        table == METHODS.0.as_ptr()
    }
}

static METHODS: Table<24> = {
    let mut t = com::base::<Signature, 24, 12>();
    t[7] = parent as *const ();
    Table(t)
};

pub(crate) unsafe extern "system" fn create(
    this: This,
    desc: *const Desc,
    _root: This,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    if desc.arguments.is_null() && desc.count > 0 {
        return com::INVALID_ARGUMENT;
    }
    if !unsafe { com::supports::<Signature>(iid) } {
        return com::NO_INTERFACE;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if out.is_null() {
        return com::FALSE;
    }
    let arguments = if desc.count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` argument descriptions.
        unsafe { std::slice::from_raw_parts(desc.arguments, desc.count as usize) }.to_vec()
    };
    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 8 {
        let kinds: Vec<u32> = arguments.iter().map(|a| a[0]).collect();
        println!("oldwolf command signature | slot=41 stride={} arguments={kinds:?}", desc.stride);
    }
    let signature = Signature {
        header: Header::new(&METHODS), stride: desc.stride, arguments, device
    };
    unsafe { out.write(Ref::new(signature).into_raw()) };
    com::OK
}

unsafe extern "system" fn parent(this: This, iid: *const Iid, out: *mut This) -> HResult {
    let signature = unsafe { &*this.cast::<Signature>() };
    let device = (&*signature.device as *const Device).cast_mut().cast();
    unsafe { com::query::<Device>(device, iid, out) }
}
