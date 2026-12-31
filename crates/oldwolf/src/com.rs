use std::{
    ffi::c_void,
    marker::PhantomData,
    ops::Deref,
    ptr::{self, NonNull},
    sync::atomic::{AtomicU32, Ordering, fence},
};

pub(crate) type Iid = [u8; 16];
pub(crate) type This = *mut c_void;
pub(crate) type HResult = i32;
pub(crate) const OK: HResult = 0;
pub(crate) const FALSE: HResult = 1;
pub(crate) const NOT_IMPLEMENTED: HResult = 0x8000_4001u32 as i32;
pub(crate) const NO_INTERFACE: HResult = 0x8000_4002u32 as i32;
pub(crate) const POINTER: HResult = 0x8000_4003u32 as i32;
pub(crate) const FAIL: HResult = 0x8000_4005u32 as i32;
pub(crate) const OUT_OF_MEMORY: HResult = 0x8007_000eu32 as i32;
pub(crate) const INVALID_ARGUMENT: HResult = 0x8007_0057u32 as i32;

pub(crate) const fn guid(a: u32, b: u16, c: u16, tail: [u8; 8]) -> Iid {
    let [a0, a1, a2, a3] = a.to_le_bytes();
    let [b0, b1] = b.to_le_bytes();
    let [c0, c1] = c.to_le_bytes();
    let [d0, d1, d2, d3, d4, d5, d6, d7] = tail;
    [
        a0, a1, a2, a3, b0, b1, c0, c1, d0, d1, d2, d3, d4, d5, d6, d7,
    ]
}

const UNKNOWN: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

#[repr(C)]
pub(crate) struct Header {
    methods: *const *const (),
    abi_flags: u32,
    references: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<Header>() == 16);

// SAFETY: the vtable is static, and the ABI bookkeeping is atomic or immutable.
unsafe impl Send for Header {}
unsafe impl Sync for Header {}

impl Header {
    pub(crate) const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Self {
            methods: table.0.as_ptr(),
            abi_flags: 0,
            references: AtomicU32::new(1),
        }
    }
}

pub(crate) struct Table<const N: usize>(pub(crate) [*const (); N]);
// SAFETY: entries are immutable pointers to process-lifetime executable code.
unsafe impl<const N: usize> Sync for Table<N> {}

/// # Safety
/// Implementors have Header as the first field, and each supported interface
/// shares that prefix and reference count. matches_table accepts only the
/// implementor's own vtables.
pub(crate) unsafe trait Object: Sized {
    const IIDS: &'static [Iid];
    fn matches_table(table: *const *const ()) -> bool;
}

pub(crate) struct Ref<T: Object>(NonNull<T>, PhantomData<T>);

impl<T: Object> Ref<T> {
    pub(crate) fn new(object: T) -> Self {
        Self(NonNull::from(Box::leak(Box::new(object))), PhantomData)
    }

    /// # Safety
    /// A non-null pointer to an Oldwolf COM header with a held reference.
    pub(crate) unsafe fn borrow_raw(value: This) -> Option<Self> {
        let object = NonNull::new(value.cast::<T>())?;
        // SAFETY: all Oldwolf objects start with an initialized Header.
        let head = unsafe { &*value.cast::<Header>() };
        if !T::matches_table(head.methods) {
            return None;
        }
        increment(head);
        Some(Self(object, PhantomData))
    }

    /// Like [`Self::borrow_raw`], but returns `None` if the object's reference
    /// count has already reached zero (concurrent drop).
    ///
    /// # Safety
    /// `value` must point to a still-allocated `Header` while the caller holds
    /// a lock preventing its destruction (e.g. cleared in `Drop`).
    pub(crate) unsafe fn try_borrow_raw(value: This) -> Option<Self> {
        let object = NonNull::new(value.cast::<T>())?;
        let head = unsafe { &*value.cast::<Header>() };
        if !T::matches_table(head.methods) {
            return None;
        }
        head.references
            .fetch_update(Ordering::Acquire, Ordering::Relaxed, |n| {
                (n > 0 && n < u32::MAX).then_some(n + 1)
            })
            .ok()?;
        Some(Self(object, PhantomData))
    }

    pub(crate) fn into_raw(self) -> This {
        let ptr = self.0.as_ptr().cast();
        std::mem::forget(self);
        ptr
    }
}

impl<T: Object> Deref for Ref<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        // SAFETY: each Ref holds one count on the Box.
        unsafe { self.0.as_ref() }
    }
}

impl<T: Object> Clone for Ref<T> {
    fn clone(&self) -> Self {
        // SAFETY: account for the new holder before returning it.
        increment(unsafe { &*self.0.as_ptr().cast::<Header>() });
        Self(self.0, PhantomData)
    }
}

// SAFETY: Ref holds a COM reference and exposes only a shared reference to T.
unsafe impl<T: Object + Send + Sync> Send for Ref<T> {}
unsafe impl<T: Object + Send + Sync> Sync for Ref<T> {}

impl<T: Object> Drop for Ref<T> {
    fn drop(&mut self) {
        // SAFETY: this owner transfers its reference back to the Box.
        unsafe { release::<T>(self.0.as_ptr().cast()) };
    }
}

fn increment(header: &Header) -> u32 {
    let previous = header.references.fetch_add(1, Ordering::Relaxed);
    if previous == 0 || previous == u32::MAX {
        let msg = format!(
            "COM refcount invalid (previous={previous}, header={:#x})",
            std::ptr::from_ref(header).addr()
        );
        #[cfg(windows)]
        victory_loader::report_abort(&msg);
        #[cfg(not(windows))]
        eprintln!("VIctory: fatal abort ({msg})");
        std::process::abort();
    }
    previous + 1
}

pub(crate) unsafe extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: COM invokes these methods with a reference to its object.
    increment(unsafe { &*this.cast::<Header>() })
}

pub(crate) unsafe extern "system" fn release<T: Object>(this: This) -> u32 {
    // SAFETY: this is the header of a Box<T> with one held reference.
    let header = unsafe { &*this.cast::<Header>() };
    let remaining = header.references.fetch_sub(1, Ordering::Release) - 1;
    if remaining == 0 {
        fence(Ordering::Acquire);
        // SAFETY: the last reference reconstructs and frees the unique Box.
        unsafe { drop(Box::from_raw(this.cast::<T>())) };
    }
    remaining
}

pub(crate) unsafe fn supports<T: Object>(requested: *const Iid) -> bool {
    // SAFETY: the caller supplied a readable IID or null.
    unsafe { requested.as_ref() }.is_some_and(|iid| *iid == UNKNOWN || T::IIDS.contains(iid))
}

pub(crate) unsafe extern "system" fn query<T: Object>(
    this: This,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: COM supplied a writable output and an optional IID.
    unsafe { out.write(ptr::null_mut()) };
    if !unsafe { supports::<T>(iid) } {
        return NO_INTERFACE;
    }
    unsafe {
        add_ref(this);
        out.write(this);
    }
    OK
}

unsafe extern "system" fn set_name(_this: This, name: *const u16) -> HResult {
    if name.is_null() {
        return OK;
    }
    static LOG_NAMES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG_NAMES.get_or_init(|| std::env::var_os("OLDWOLF_LOG_OBJECT_NAMES").is_some_and(|v| v == "1")) {
        let mut length = 0;
        // SAFETY: name is the caller's NUL-terminated Win32 UTF-16 tag.
        while length < 128 && unsafe { name.add(length).read() } != 0 {
            length += 1;
        }
        let label = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, length) });
        eprintln!("oldwolf graphics object | {label}");
    }
    OK
}

include!(concat!(env!("OUT_DIR"), "/oldwolf_missing_slots.rs"));

pub(crate) const fn base<T: Object, const N: usize, const KIND: u32>() -> [*const (); N] {
    let available = missing_slots::<KIND>();
    let mut methods = [std::ptr::null(); N];
    let mut i = 0;
    while i < N {
        methods[i] = available[i];
        i += 1;
    }
    methods[0] = query::<T> as *const ();
    methods[1] = add_ref as *const ();
    methods[2] = release::<T> as *const ();
    methods[6] = set_name as *const ();
    methods
}

/// Stop at the first unsupported graphics method and name the call sites.
extern "system" fn unsupported<const KIND: u32, const SLOT: usize>() -> ! {
    report_missing(KIND, SLOT)
}

#[inline(never)]
fn report_missing(kind: u32, slot: usize) -> ! {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let mut callers = [ptr::null_mut(); 8];
    // SAFETY: eight writable stack entries and no returned hash.
    let count = unsafe {
        RtlCaptureStackBackTrace(
            0,
            callers.len() as u32,
            callers.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    let callers: Vec<_> = callers[..usize::from(count)]
        .iter()
        .map(|ptr| victory_loader::locate(ptr.addr()))
        .collect();
    let object = match kind {
        1 => "device",
        2 => "queue",
        3 => "allocator",
        4 => "list",
        5 => "resource",
        6 => "fence",
        7 => "descriptor-heap",
        8 => "resource-heap",
        9 => "root-signature",
        10 => "pipeline",
        11 => "query-heap",
        12 => "command-signature",
        _ => "unknown",
    };
    let offset = slot * size_of::<*const ()>();
    let message = format!(
        "oldwolf unsupported graphics method | object={object} | slot={slot} offset={offset:#x} | callers={callers:?}"
    );
    victory_loader::log_crash(&message);
    std::process::exit(3);
}
