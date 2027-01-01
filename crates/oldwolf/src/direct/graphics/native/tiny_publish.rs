//! Publish the entire directory in a single NTFS transaction. Closing the
//! last handle without a commit aborts it, including on any early return.
use super::*;
use std::{
    ffi::c_void,
    fs::File,
    io::Write,
    os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    ptr::null_mut,
};

type Handle = *mut c_void;

#[link(name = "KtmW32")]
unsafe extern "system" {
    fn CreateTransaction(
        attributes: Handle,
        id: Handle,
        options: u32,
        level: u32,
        flags: u32,
        timeout: u32,
        description: *const u16,
    ) -> Handle;
    fn CommitTransaction(transaction: Handle) -> i32;
}
#[link(name = "Kernel32")]
unsafe extern "system" {
    fn GetDiskFreeSpaceExW(
        dir: *const u16,
        available: *mut u64,
        total: *mut u64,
        free: *mut u64,
    ) -> i32;
    fn CreateDirectoryTransactedW(
        template: *const u16,
        path: *const u16,
        attributes: Handle,
        transaction: Handle,
    ) -> i32;
    fn CreateFileTransactedW(
        path: *const u16,
        access: u32,
        share: u32,
        attributes: Handle,
        creation: u32,
        flags: u32,
        template: Handle,
        transaction: Handle,
        mini_version: *mut u16,
        extra: Handle,
    ) -> Handle;
}

fn wide(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain([0]).collect()
}
fn check(ok: i32) -> std::io::Result<()> {
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub(super) fn write(dir: &Path, files: &BTreeMap<String, &[u8]>) -> Result<u64> {
    let bytes = files.values().map(|v| v.len() as u64).sum::<u64>();
    ensure!(bytes <= LIMIT, "package {bytes} exceeds 512 MiB");
    let parent = wide(dir.parent().unwrap());
    let mut free = 0;
    // The fixed parent must already exist. Never replace a prior capture.
    unsafe {
        check(GetDiskFreeSpaceExW(
            parent.as_ptr(),
            &mut free,
            null_mut(),
            null_mut(),
        ))
        .context("free space on D:")?;
        ensure!(
            free >= bytes + (1 << 30),
            "only {free} bytes free, need {bytes} plus 1 GiB reserve"
        );
        let h = CreateTransaction(null_mut(), null_mut(), 0, 0, 0, 0, std::ptr::null());
        if h as isize == -1 {
            return Err(std::io::Error::last_os_error()).context("begin NTFS transaction");
        }
        let transaction = OwnedHandle::from_raw_handle(h);
        let tx = transaction.as_raw_handle();
        check(CreateDirectoryTransactedW(
            std::ptr::null(),
            wide(dir).as_ptr(),
            null_mut(),
            tx,
        ))
        .with_context(|| format!("create {}", dir.display()))?;
        for (name, data) in files {
            let h = CreateFileTransactedW(
                wide(&dir.join(name)).as_ptr(),
                0x40000000,
                0,
                null_mut(),
                1,
                0x80,
                null_mut(),
                tx,
                null_mut(),
                null_mut(),
            );
            if h as isize == -1 {
                return Err(std::io::Error::last_os_error()).context(name.clone());
            }
            let mut file = File::from_raw_handle(h);
            file.write_all(data)
                .and_then(|_| file.sync_all())
                .with_context(|| format!("write {name}"))?;
        }
        check(CommitTransaction(tx)).context("publish NTFS directory")?;
    }
    Ok(bytes)
}
