use std::{
    ffi::c_void,
    sync::atomic::{AtomicU32, Ordering},
};

use anyhow::{Context, Result, ensure};

pub(crate) const EXPORT: &str = "D3D12SerializeVersionedRootSignature";
const INVALID_ARGUMENT: i32 = 0x8007_0057u32 as i32;
const NO_INTERFACE: i32 = 0x8000_4002u32 as i32;
const POINTER: i32 = 0x8000_4003u32 as i32;
const CONSOLE_FLAG_MASK: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
struct Description {
    parameters: u32,
    parameter_array: *const c_void,
    samplers: u32,
    sampler_array: *const c_void,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VersionedDescription {
    version: u32,
    description: Description,
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`, written here: the RTS0
/// layout `direct::root` decodes, in a checksummed DXBC container. No host
/// D3D12 (Windows 10's in-box serializer rejects the title's directly
/// indexed heap flags 0x400/0x800, which dropped whole effects).
pub(crate) extern "system" fn serialize(
    description: *const VersionedDescription,
    result: *mut *mut c_void,
    errors: *mut *mut c_void,
) -> i32 {
    if !errors.is_null() {
        // SAFETY: the title passed room for an optional error blob.
        unsafe { errors.write(std::ptr::null_mut()) };
    }
    if result.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: title passed writable space for the output interface pointer.
    unsafe { result.write(std::ptr::null_mut()) };
    // SAFETY: the title provides the versioned ABI record or null.
    let Some(description) = (unsafe { description.as_ref() }).copied() else {
        return INVALID_ARGUMENT;
    };
    // SAFETY: the record's arrays stay live for the call.
    match unsafe { rts0(&description) } {
        Ok(part) => {
            // SAFETY: checked non-null above.
            unsafe { result.write(Blob::new(container(b"RTS0", &part)).cast()) };
            0
        }
        Err(error) => {
            static FAILS: AtomicU32 = AtomicU32::new(0);
            let n = FAILS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                eprintln!(
                    "oldwolf root serialize failed | n={n} version={} | {error:#}",
                    description.version
                );
            }
            INVALID_ARGUMENT
        }
    }
}

fn push(out: &mut Vec<u8>, words: &[u32]) {
    for word in words {
        out.extend_from_slice(&word.to_le_bytes());
    }
}

fn patch(out: &mut [u8], at: usize, value: usize) -> Result<()> {
    let value = u32::try_from(value).context("root signature too large")?;
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Raw `count` records of `stride` bytes at `array`.
unsafe fn records<'a>(array: *const c_void, count: u32, stride: usize) -> Result<&'a [u8]> {
    if count == 0 {
        return Ok(&[]);
    }
    ensure!(!array.is_null(), "null array with {count} entries");
    // SAFETY: the caller's array holds `count` records.
    Ok(unsafe { std::slice::from_raw_parts(array.cast(), count as usize * stride) })
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// The RTS0 part: header, parameter headers, their payloads, then the
/// static samplers. Range and sampler records keep the API layout, which
/// is also the serialized one (1.0 ranges 20 bytes, 1.1+ 24; samplers 52,
/// 1.2 56).
unsafe fn rts0(description: &VersionedDescription) -> Result<Vec<u8>> {
    let version = description.version;
    ensure!((1..=3).contains(&version), "unsupported root signature version {version}");
    let d = description.description;
    ensure!(d.parameters <= 64, "{} root parameters", d.parameters);
    let params = unsafe { records(d.parameter_array, d.parameters, 32)? };
    let samplers = unsafe {
        records(d.sampler_array, d.samplers, if version >= 3 { 56 } else { 52 })?
    };
    let range_stride = if version == 1 { 20 } else { 24 };
    let mut out = Vec::with_capacity(256);
    push(&mut out, &[version, d.parameters, 24, d.samplers, 0, d.flags & !CONSOLE_FLAG_MASK]);
    let headers = out.len();
    out.resize(headers + params.len() / 32 * 12, 0);
    for (index, param) in params.chunks_exact(32).enumerate() {
        let kind = u32_at(param, 0);
        let header = headers + index * 12;
        patch(&mut out, header, kind as usize)?;
        patch(&mut out, header + 4, u32_at(param, 24) as usize)?;
        let at = out.len();
        patch(&mut out, header + 8, at)?;
        match kind {
            0 => {
                let count = u32_at(param, 8);
                let array = u64::from_le_bytes(param[16..24].try_into().unwrap()) as *const c_void;
                let ranges = unsafe { records(array, count, range_stride)? };
                let at = out.len();
                push(&mut out, &[count, (at + 8) as u32]);
                out.extend_from_slice(ranges);
            }
            1 => out.extend_from_slice(&param[8..20]),
            2..=4 => out.extend_from_slice(&param[8..if version == 1 { 16 } else { 20 }]),
            other => anyhow::bail!("unknown root parameter type {other}"),
        }
    }
    let at = out.len();
    patch(&mut out, 16, at)?;
    out.extend_from_slice(samplers);
    Ok(out)
}

/// A one-part DXBC container with its checksum.
fn container(fourcc: &[u8; 4], part: &[u8]) -> Vec<u8> {
    let total = 44 + part.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    push(&mut out, &[1, total as u32, 1, 36]);
    out.extend_from_slice(fourcc);
    push(&mut out, &[part.len() as u32]);
    out.extend_from_slice(part);
    let hash = dxbc_checksum(&out[20..]);
    for (i, word) in hash.iter().enumerate() {
        out[4 + i * 4..8 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// DXBC's MD5 variant: the bit count leads the last block and
/// `(bits >> 2) | 1` ends it.
fn dxbc_checksum(data: &[u8]) -> [u32; 4] {
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let bits = (data.len() as u32).wrapping_mul(8);
    let tail_bits = (bits >> 2) | 1;
    let full = data.len() & !63;
    for block in data[..full].chunks_exact(64) {
        md5_block(&mut state, block.try_into().unwrap());
    }
    let rest = &data[full..];
    let mut block = [0u8; 64];
    if rest.len() >= 56 {
        block[..rest.len()].copy_from_slice(rest);
        block[rest.len()] = 0x80;
        md5_block(&mut state, &block);
        block = [0; 64];
        block[..4].copy_from_slice(&bits.to_le_bytes());
    } else {
        block[..4].copy_from_slice(&bits.to_le_bytes());
        block[4..4 + rest.len()].copy_from_slice(rest);
        block[4 + rest.len()] = 0x80;
    }
    block[60..].copy_from_slice(&tail_bits.to_le_bytes());
    md5_block(&mut state, &block);
    state
}

fn md5_block(state: &mut [u32; 4], block: &[u8; 64]) {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    let k = |i: usize| ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
    let m: Vec<u32> = block.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let [mut a, mut b, mut c, mut d] = *state;
    for i in 0..64 {
        let (f, g) = match i / 16 {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let rotated = a.wrapping_add(f).wrapping_add(k(i)).wrapping_add(m[g]).rotate_left(S[i]);
        a = d;
        d = c;
        c = b;
        b = b.wrapping_add(rotated);
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(v);
    }
}

/// `ID3DBlob`: IUnknown, then buffer pointer and size.
#[repr(C)]
struct Blob {
    vtable: *const BlobVtable,
    references: AtomicU32,
    bytes: Vec<u8>,
}

#[repr(C)]
struct BlobVtable {
    query: unsafe extern "system" fn(*mut Blob, *const c_void, *mut *mut c_void) -> i32,
    add_ref: unsafe extern "system" fn(*mut Blob) -> u32,
    release: unsafe extern "system" fn(*mut Blob) -> u32,
    buffer: unsafe extern "system" fn(*mut Blob) -> *const u8,
    size: unsafe extern "system" fn(*mut Blob) -> usize,
}

static BLOB_METHODS: BlobVtable = BlobVtable {
    query: blob_query,
    add_ref: blob_add_ref,
    release: blob_release,
    buffer: blob_buffer,
    size: blob_size,
};

impl Blob {
    fn new(bytes: Vec<u8>) -> *mut Blob {
        Box::into_raw(Box::new(Blob {
            vtable: &BLOB_METHODS,
            references: AtomicU32::new(1),
            bytes,
        }))
    }
}

/// IUnknown and ID3D10Blob (8ba5fb08-5195-40e2-ac58-0d989c3a0102).
const BLOB_IIDS: [[u8; 16]; 2] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46],
    [0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
];

unsafe extern "system" fn blob_query(this: *mut Blob, iid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: COM passes a 16-byte IID or null, and a writable out.
    unsafe {
        out.write(std::ptr::null_mut());
        if iid.is_null() || !BLOB_IIDS.contains(&iid.cast::<[u8; 16]>().read_unaligned()) {
            return NO_INTERFACE;
        }
        blob_add_ref(this);
        out.write(this.cast());
    }
    0
}

unsafe extern "system" fn blob_add_ref(this: *mut Blob) -> u32 {
    // SAFETY: a live blob.
    unsafe { &*this }.references.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn blob_release(this: *mut Blob) -> u32 {
    // SAFETY: a live blob; the last reference frees it.
    let left = unsafe { &*this }.references.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

unsafe extern "system" fn blob_buffer(this: *mut Blob) -> *const u8 {
    unsafe { &*this }.bytes.as_ptr()
}

unsafe extern "system" fn blob_size(this: *mut Blob) -> usize {
    unsafe { &*this }.bytes.len()
}

type Serialize = unsafe extern "system" fn(
    *const VersionedDescription,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

pub(crate) fn verify(serializer: usize) -> Result<()> {
    let description = VersionedDescription {
        version: 2,
        description: Description {
            parameters: 0,
            parameter_array: std::ptr::null(),
            samplers: 0,
            sampler_array: std::ptr::null(),
            flags: 0x0100_0000,
        },
    };
    let mut blob = std::ptr::null_mut();
    // SAFETY: the HLE resolver returned the registered signature's address.
    let call: Serialize = unsafe { std::mem::transmute(serializer) };
    let hr = unsafe { call(&description, &mut blob, std::ptr::null_mut()) };
    ensure!(
        hr == 0 && !blob.is_null(),
        "serialize versioned root signature (HRESULT {hr:#x})"
    );
    let blob = blob.cast::<Blob>();
    // SAFETY: a successful serializer returned an owned ID3DBlob COM interface.
    let valid = unsafe {
        let methods = &*(*blob).vtable;
        let valid = (methods.size)(blob) >= 4 && {
            let prefix = (methods.buffer)(blob);
            !prefix.is_null() && prefix.cast::<[u8; 4]>().read() == *b"DXBC"
        };
        (methods.release)(blob);
        valid
    };
    ensure!(
        valid,
        "root signature utility returned an invalid DXBC blob"
    );
    println!("oldwolf root signature export | version 1.1 DXBC blob verified");
    Ok(())
}

#[repr(C)]
struct Parameter {
    kind: u32,
    payload: [u64; 2],
    visibility: u32,
}

const _: () = assert!(size_of::<Parameter>() == 32);

fn table(ranges: &[[u32; 6]]) -> Parameter {
    Parameter {
        kind: 0,
        payload: [ranges.len() as u64, ranges.as_ptr().addr() as u64],
        visibility: 0,
    }
}

/// Build a root ABI fixture with a table, inline constants and a root SRV.
pub(crate) fn root_fixture() -> Result<Vec<u8>> {
    serialize_parameters(&[
        table(&[[2, 4, 5, 2, 0, 3]]),
        Parameter {
            kind: 1,
            payload: [8, 4],
            visibility: 0,
        },
        Parameter {
            kind: 3,
            payload: [7, 0],
            visibility: 0,
        },
    ])
}

pub(crate) fn lut_root_fixture() -> Result<Vec<u8>> {
    let ranges = [
        [0, 1, 0, 1, 0, 0],
        [1, 1, 0, 1, 0, 1],
        [2, 1, 0, 1, 0, 2],
        [2, 1, 1, 1, 1, 3],
    ];
    serialize_parameters(&[
        Parameter {
            kind: 1,
            payload: [8, 4],
            visibility: 0,
        },
        table(&ranges),
    ])
}

pub(crate) fn graphics_root_fixture(register: u32, textured: bool) -> Result<Vec<u8>> {
    if textured {
        let views = [[0, 1, 2, 0, 1, 0], [2, 1, 0, 0, 0, 1]];
        serialize_parameters(&[
            table(&views),
            Parameter {
                kind: 1,
                payload: [500, 2],
                visibility: 0,
            },
        ])
    } else {
        serialize_parameters(&[table(&[[2, 1, register, 0, 0, 0]])])
    }
}

fn serialize_parameters(parameters: &[Parameter]) -> Result<Vec<u8>> {
    let description = VersionedDescription {
        version: 2,
        description: Description {
            parameters: parameters.len() as u32,
            parameter_array: parameters.as_ptr().cast(),
            samplers: 0,
            sampler_array: std::ptr::null(),
            flags: 0,
        },
    };
    let mut blob = std::ptr::null_mut();
    let hr = serialize(&description, &mut blob, std::ptr::null_mut());
    ensure!(
        hr == 0 && !blob.is_null(),
        "serialize root parameters fixture (HRESULT {hr:#x})"
    );
    let blob = blob.cast::<Blob>();
    // SAFETY: the successful call returned an owned ID3DBlob with live bytes.
    let bytes = unsafe {
        let methods = &*(*blob).vtable;
        let payload = (methods.buffer)(blob);
        let size = (methods.size)(blob);
        let bytes = std::slice::from_raw_parts(payload, size).to_vec();
        (methods.release)(blob);
        bytes
    };
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Our checksum matches the one the host's serializer stamps, and our
    /// RTS0 parameters match the host's byte for byte.
    #[test]
    fn matches_host_serializer() {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let dll: Vec<_> = "d3d12.dll".encode_utf16().chain([0]).collect();
        let host: Serialize = unsafe {
            let module = LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            assert!(!module.is_null());
            std::mem::transmute(GetProcAddress(module, c"D3D12SerializeVersionedRootSignature".as_ptr().cast()).unwrap())
        };
        let ranges = [[0u32, 4, 2, 0, 0, 0], [1, 2, 0, 1, 0, 4], [2, 1, 3, 0, 0, u32::MAX]];
        let params = [
            table(&ranges),
            Parameter { kind: 1, payload: [8 | 1 << 32, 4], visibility: 5 },
            Parameter { kind: 3, payload: [7, 0], visibility: 0 },
            Parameter { kind: 2, payload: [1 | 2 << 32, 0], visibility: 1 },
        ];
        let sampler: [u32; 13] = [0x15, 1, 2, 3, 0, 16, 2, 1, 0, 0x7f7f_ffff, 4, 0, 5];
        for samplers in [0u32, 1] {
            let description = VersionedDescription {
                version: 2,
                description: Description {
                    parameters: params.len() as u32,
                    parameter_array: params.as_ptr().cast(),
                    samplers,
                    sampler_array: sampler.as_ptr().cast(),
                    flags: 1,
                },
            };
            let bytes = |call: Serialize| unsafe {
                let mut blob = std::ptr::null_mut();
                assert_eq!(call(&description, &mut blob, std::ptr::null_mut()), 0);
                let blob = blob.cast::<Blob>();
                let m = &*(*blob).vtable;
                let v = std::slice::from_raw_parts((m.buffer)(blob), (m.size)(blob)).to_vec();
                (m.release)(blob);
                v
            };
            let theirs = bytes(host);
            let ours = bytes(serialize);
            let stamped: Vec<u32> = theirs[4..20].chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
            assert_eq!(dxbc_checksum(&theirs[20..]).to_vec(), stamped, "checksum");
            assert_eq!(ours, theirs, "blob bytes");
        }
    }
}
