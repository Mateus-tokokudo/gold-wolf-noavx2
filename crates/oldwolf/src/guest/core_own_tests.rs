use anyhow::{Context, Result, ensure};

use super::super::{
    clear_test_device_caches, freeing, reserved, resolve, section_opened,
    tests::{FORCE, SERIAL, TestSection},
    view_mapped, view_unmapping,
};
use super::{
    own::{BATCH, TEST_OWN, TRIAL, TRIAL_FRAMES, goes},
    tests::{Card, Second, bound, clear, fill, next_frame, on, read_pages},
    *,
};
use crate::guest::core_textures;

fn is_own(address: usize) -> bool {
    let area = area_at(address).expect("an area");
    area.pages[(address - area.base) / PAGE].state.load(SeqCst) & (OWN | TRIAL | BOUND) == OWN | BOUND
}

fn on_trial(address: usize) -> bool {
    let area = area_at(address).expect("an area");
    area.pages[(address - area.base) / PAGE].state.load(SeqCst) & TRIAL != 0
}

/// The bytes in the title's memory, past the protection.
fn home_word(address: usize) -> u32 {
    let hot = lock(&HOT);
    let m = hot.slots.iter().flatten().find(|m| m.faces.iter().any(|f| f.start() == address)).expect("held");
    // SAFETY: a page of the import's own view.
    unsafe { (m.home.bytes().expect("a view") as *const u32).read_volatile() }
}

fn word(address: usize) -> u32 {
    // SAFETY: a mapped page of the test; ours or not, a read comes through.
    unsafe { (address as *const u32).read_volatile() }
}

/// The card writes a whole page, as a shader would: told as its write.
fn card_writes(card: &Card, buffer: &Buffer, base: usize, p: usize, value: u32) -> Result<()> {
    used([((base + p * PAGE) as u64, PAGE as u64, true)].into_iter());
    // SAFETY: inside the buffer.
    card.run(|c| unsafe { card.gpu.device.cmd_fill_buffer(c, buffer.handle, (p * PAGE) as u64, PAGE as u64, value) })
}

/// What the card writes and reads moves into VRAM and is written there; every
/// way back to the CPU brings the newest bytes.
#[test]
fn gpu_own_pages_live_in_vram() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 32;
    let (a, b) = (TestSection::new(PAGES * PAGE)?, TestSection::new(PAGES * PAGE)?);
    fill(&a, 7919);
    fill(&b, 104_729);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    section_opened(b.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGES * PAGE)?;
    let at = |p: usize| base + p * PAGE;

    // Pages 0..16 are written by the card each frame, the others never.
    let mut value = 0x1000_0000;
    let mut round = |n: usize| -> Result<u32> {
        for _ in 0..n {
            value += 1;
            read_pages(base, 0..PAGES);
            used([(base as u64, 16 * PAGE as u64, true)].into_iter());
            // SAFETY: inside the buffer.
            card.run(|c| unsafe { gpu.device.cmd_fill_buffer(c, buffer.handle, 0, 16 * PAGE as u64, value) })?;
            step(&gpu);
            next_frame();
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(value)
    };
    on(1000);
    TEST_OWN.store(1, SeqCst);
    let now = round(60)?;
    assert!((0..16).all(|p| !is_own(at(p))), "off, and taken all the same");
    assert_eq!(word(at(3)), now);
    TEST_OWN.store(2, SeqCst);
    round(20)?;
    assert!(on_trial(at(3)));
    // A read ends its trial; the others pass.
    let now = round(1)?;
    assert_eq!(word(at(3)), now);
    assert!(!on_trial(at(3)) && is_writable(at(3)));
    let now = round(70)?;
    for p in (0..16).filter(|&p| p != 3) {
        assert!(is_own(at(p)), "page {p} is not the card's");
        assert_ne!(home_word(at(p)), now, "page {p}: the card still writes system memory");
    }
    assert!(!is_own(at(3)));
    assert_eq!(bound(), PAGES - 1, "the ones nobody writes move as before");
    let got = card.read(&buffer, &[0, 3, 15, 20])?;
    assert!(got[..3 * PAGE].chunks_exact(4).all(|w| w == now.to_le_bytes()));
    assert!(got[3 * PAGE..] == a.title()[20 * PAGE..21 * PAGE]);

    // The CPU reads: it gets what the card wrote last, and the page stays.
    assert_eq!(word(at(5)), now);
    assert!(!is_own(at(5)) && is_writable(at(5)));
    let now = round(3)?;
    assert_eq!(word(at(5)), now, "the card writes the title's memory again");
    // The CPU writes a part.
    a.title()[6 * PAGE + 100] = 0xEE;
    let mut is = now.to_le_bytes().repeat(PAGE / 4);
    is[100] = 0xEE;
    assert!(a.title()[6 * PAGE..7 * PAGE] == is);
    assert!(card.read(&buffer, &[6])? == is);
    // The kernel writes a part.
    core_textures::host_write(at(7) + 100, 1, Some(true));
    assert!(is_writable(at(7)));
    a.title()[7 * PAGE + 100] = 0xEE;
    core_textures::host_write(at(7) + 100, 1, Some(false));
    assert!(card.read(&buffer, &[7])? == is);
    // Somebody who does not fault looks.
    assert!(is_own(at(8)));
    let mut bytes = [0; 4];
    crate::copy_backing::read(at(8) as u64, &mut bytes)?;
    assert_eq!(u32::from_le_bytes(bytes), now);
    assert!(own::holds(at(9)) && !own::holds(at(8)));

    // The title takes a page away and shows it again.
    assert!(is_own(at(9)));
    view_unmapping(at(9), PAGE);
    view_mapped(at(9), PAGE, b.handle, 2 * PAGE as u64);
    assert!(card.read(&buffer, &[9])? == b.title()[2 * PAGE..3 * PAGE]);
    view_unmapping(at(9), PAGE);
    view_mapped(at(9), PAGE, a.handle, 9 * PAGE as u64);
    assert_eq!(word(at(9)), now, "what the card wrote is gone");
    // And shows one of them at a second address.
    assert!(is_own(at(10)));
    view_unmapping(at(25), PAGE);
    view_mapped(at(25), PAGE, a.handle, 10 * PAGE as u64);
    assert!(!is_own(at(10)));
    assert_eq!(&card.read(&buffer, &[25])?[..4], now.to_le_bytes());

    // A label the runtime looks at past the protection.
    assert!(is_own(at(11)));
    own::keep_home(at(11) + 64);
    assert!(!is_own(at(11)));
    let now = round(400)?;
    assert!(!is_own(at(11)) && !on_trial(at(11)));
    assert!(is_own(at(5)) && is_own(at(12)), "they come back after a rest");
    assert_eq!(word(at(11)), now);

    // Off: all home, with the newest bytes.
    TEST_SWITCH.store(1, SeqCst);
    let until = Instant::now() + Duration::from_secs(5);
    while OURS_ALL.load(SeqCst) != 0 && Instant::now() < until {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    assert_eq!((bound(), OURS_ALL.load(SeqCst)), (0, 0));
    for _ in 0..4 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    assert!(lock(&HOT).blocks.iter().all(Option::is_none), "blocks stay");
    for p in 0..16 {
        assert!(is_writable(at(p)), "page {p} stays closed");
        assert_eq!(word(at(p)), now, "page {p}");
    }
    assert!(!BROKEN.load(SeqCst));

    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// The title shows the same memory at six addresses, as its pools do. The card
/// owns it at all of them, and the CPU gets it back through any.
#[test]
fn gpu_own_page_with_many_addresses() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 16;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 7919);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let more = (0..5).map(|_| Second::new(&a, PAGES * PAGE)).collect::<Result<Vec<_>>>()?;
    let bases: Vec<usize> = std::iter::once(base).chain(more.iter().map(|m| m.base)).collect();
    let buffers = bases
        .iter()
        .map(|&b| Ok(resolve(&gpu, b as u64, (PAGES * PAGE) as u64).context("resolve")?.0))
        .collect::<Result<Vec<_>>>()?;
    let card = Card::new(&gpu, PAGES * PAGE)?;
    on(1000);
    let round = |n: usize, value: u32| -> Result<()> {
        for i in 0..n {
            bases.iter().for_each(|&b| read_pages(b, 0..PAGES));
            for p in 0..4 {
                let k = (i + p) % bases.len();
                card_writes(&card, &buffers[k], bases[k], p, value)?;
            }
            step(&gpu);
            next_frame();
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    };
    // Without `own` nothing with more than four moves, as ever.
    TEST_OWN.store(1, SeqCst);
    round(80, 5)?;
    assert_eq!(bound(), 0);
    TEST_OWN.store(4, SeqCst);
    round(120, 5)?;
    round(2, 6)?;
    for p in 0..4 {
        assert!(bases.iter().all(|b| is_own(b + p * PAGE)), "page {p}, refused {REFUSED:?}");
        assert_ne!(home_word(base + p * PAGE), 6, "page {p}: the card still writes system memory");
        for buffer in &buffers {
            assert!(card.read(buffer, &[p])?.chunks_exact(4).all(|w| w == 6u32.to_le_bytes()), "page {p}");
        }
    }
    for p in 0..4 {
        assert_eq!(word(bases[p + 2] + p * PAGE), 6, "page {p}");
        assert!(bases.iter().all(|b| !is_own(b + p * PAGE) && is_writable(b + p * PAGE)), "page {p} stays closed");
        more[4 - p].page(p)[..4].copy_from_slice(&7u32.to_le_bytes());
        for buffer in &buffers {
            assert_eq!(card.read(buffer, &[p])?[..8], [7, 0, 0, 0, 6, 0, 0, 0], "page {p}");
        }
    }
    assert!(!BROKEN.load(SeqCst));
    TEST_SWITCH.store(1, SeqCst);
    let until = Instant::now() + Duration::from_secs(5);
    while OURS_ALL.load(SeqCst) != 0 && Instant::now() < until {
        step(&gpu);
        card.read(&buffers[0], &[0])?;
    }
    assert_eq!((bound(), OURS_ALL.load(SeqCst)), (0, 0));
    more.into_iter().for_each(Second::close);
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffers);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// The card is busy with long work that will write the page at its end. The
/// CPU gets what was there when it asked, at once, and in the end the page has
/// both: what the CPU wrote meanwhile and what the card did.
#[test]
fn gpu_own_page_comes_at_once() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    ensure!(gpu.side.is_some(), "no second queue");
    const PAGES: usize = 8;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 7919);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGES * PAGE)?;
    let long = Buffer::new(&gpu, 256 << 20, crate::memory::Placement::Local)?;
    on(1000);
    TEST_OWN.store(4, SeqCst);
    let mut value = 0x2000_0000;
    let mut round = |n: usize| -> Result<u32> {
        for _ in 0..n {
            value += 1;
            for p in 0..PAGES {
                card_writes(&card, &buffer, base, p, value)?;
            }
            step(&gpu);
            next_frame();
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(value)
    };
    let was = round(120)?;
    let at = |p: usize, word: usize| base + p * PAGE + word * 4;
    assert!((0..PAGES).all(|p| is_own(at(p, 0))), "{}", own::counts());

    // About 100 ms of work, then a write to words 8..16 of page 3.
    let d = &gpu.device;
    let brought = own::brought();
    // SAFETY: test-owned objects; waited for below.
    unsafe {
        d.reset_command_pool(card.pool, ash::vk::CommandPoolResetFlags::empty())?;
        d.begin_command_buffer(card.command, &Default::default())?;
        for i in 0..40 {
            d.cmd_fill_buffer(card.command, long.handle, 0, 256 << 20, i);
            let barrier = [ash::vk::MemoryBarrier2::default()
                .src_stage_mask(ash::vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(ash::vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(ash::vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(ash::vk::AccessFlags2::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(card.command, &ash::vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        d.cmd_fill_buffer(card.command, buffer.handle, (3 * PAGE + 32) as u64, 32, 0x7777_7777);
        d.end_command_buffer(card.command)?;
        let commands = [ash::vk::CommandBufferSubmitInfo::default().command_buffer(card.command)];
        crate::copy_backing::submit(&gpu, &commands, card.fence)?;
    }
    let began = Instant::now();
    assert_eq!(word(at(3, 8)), was);
    let took = began.elapsed();
    // SAFETY: a page of the test, writable now.
    unsafe {
        (at(3, 100) as *mut u32).write_volatile(0x1234_5678);
        (at(3, 7) as *mut u32).write_volatile(0x1234_5679);
    }
    // SAFETY: the fence of the submit above.
    let still = unsafe { !d.get_fence_status(card.fence)? };
    assert!(still, "the card was too fast for this test: {took:?}");
    // Work after it sees both.
    // SAFETY: as above.
    unsafe {
        d.wait_for_fences(&[card.fence], true, u64::MAX)?;
        d.reset_fences(&[card.fence])?;
    }
    eprintln!("own at once | the CPU waited {took:?}, the card worked for {:?}", began.elapsed());
    assert!(took < Duration::from_millis(20));
    let mut is = was.to_le_bytes().repeat(PAGE / 4);
    is[32..64].copy_from_slice(&0x7777_7777u32.to_le_bytes().repeat(8));
    is[400..404].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    is[28..32].copy_from_slice(&0x1234_5679u32.to_le_bytes());
    let differ = |got: &[u8]| -> Vec<String> {
        let words = got.chunks_exact(4).zip(is.chunks_exact(4)).enumerate().filter(|(_, (a, b))| a != b);
        words.take(6).map(|(i, (a, b))| format!("{i}: {a:x?} not {b:x?}")).collect()
    };
    assert_eq!(differ(&card.read(&buffer, &[3])?), [""; 0], "for the card");
    assert_eq!(differ(&a.title()[3 * PAGE..4 * PAGE]), [""; 0], "for the CPU");
    assert_eq!(own::brought(), brought + 1);
    assert!(!BROKEN.load(SeqCst));

    TEST_SWITCH.store(1, SeqCst);
    let until = Instant::now() + Duration::from_secs(5);
    while OURS_ALL.load(SeqCst) != 0 && Instant::now() < until {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    assert_eq!(OURS_ALL.load(SeqCst), 0);
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop((buffer, long));
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// The CPU, the kernel, the card and remaps at random over pages the card
/// owns: each reader must see what was written last, whoever wrote it.
#[test]
fn gpu_own_pages_stress() -> Result<()> {
    stress(1)
}

/// The same over the second queue.
#[test]
fn gpu_own_pages_stress_at_once() -> Result<()> {
    stress(3)
}

fn stress(level: u32) -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 160;
    let a = TestSection::new(PAGES * PAGE)?;
    let base = a.title().as_ptr() as usize;
    a.title().fill(0);
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, 16 * PAGE)?;
    // What the first word of each page must be. The lock keeps others out.
    let truth: Vec<Mutex<u32>> = (0..PAGES).map(|_| Mutex::new(0)).collect();
    let done = AtomicBool::new(false);
    let bad = AtomicU64::new(0);
    let cpu = AtomicU64::new(0);
    let next = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as usize
    };
    on(1000);
    TEST_OWN.store(level + 1, SeqCst);
    let brought = own::brought();
    let moves = MOVES.load(SeqCst);
    let result = std::thread::scope(|scope| -> Result<usize> {
        scope.spawn(|| {
            while !done.load(SeqCst) {
                step(&gpu);
                std::thread::sleep(Duration::from_micros(300));
            }
        });
        for thread in 0..3u64 {
            let (truth, done, bad, cpu, next) = (&truth, &done, &bad, &cpu, &next);
            scope.spawn(move || {
                let mut random = 0x9E37 + thread * 7717;
                while !done.load(SeqCst) {
                    // Most pages are left alone long enough to be taken.
                    let p = if next(&mut random) % 6 != 0 { next(&mut random) % 12 } else { next(&mut random) % PAGES };
                    let address = base + p * PAGE;
                    let mut is = lock(&truth[p]);
                    if word(address) != *is {
                        bad.fetch_add(1, SeqCst);
                        eprintln!("own stress | the CPU reads {:#x} in page {p}, not {:#x}", word(address), *is);
                    }
                    let value = next(&mut random) as u32;
                    match next(&mut random) % 4 {
                        0 => {
                            // SAFETY: a mapped page; its writers hold the lock.
                            unsafe { (address as *mut u32).write_volatile(value) };
                            *is = value;
                        }
                        1 => {
                            core_textures::host_write(address, 4, Some(true));
                            // SAFETY: as above.
                            unsafe { (address as *mut u32).write_volatile(value) };
                            core_textures::host_write(address, 4, Some(false));
                            *is = value;
                        }
                        _ => {}
                    }
                    cpu.fetch_add(1, SeqCst);
                    drop(is);
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
        }
        let check = || -> Result<usize> {
            let mut random = 0x51_7CC1;
            let mut reads = 0;
            let began = Instant::now();
            let seconds = std::env::var("OWN_STRESS_SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(12);
            while began.elapsed() < Duration::from_secs(seconds) {
                read_pages(base, 0..PAGES);
                // The card writes a few pages in one go.
                for _ in 0..4 {
                    let p = next(&mut random) % PAGES;
                    let mut is = lock(&truth[p]);
                    *is = next(&mut random) as u32;
                    card_writes(&card, &buffer, base, p, *is)?;
                    if next(&mut random) % 24 == 0 {
                        view_unmapping(base + p * PAGE, PAGE);
                        view_mapped(base + p * PAGE, PAGE, a.handle, (p * PAGE) as u64);
                    }
                }
                let mut list: Vec<usize> = (0..16).map(|_| next(&mut random) % PAGES).collect();
                list.sort_unstable();
                list.dedup();
                let held: Vec<_> = list.iter().map(|&p| lock(&truth[p])).collect();
                let got = card.read(&buffer, &list)?;
                for (i, &p) in list.iter().enumerate() {
                    let is = u32::from_le_bytes(got[i * PAGE..i * PAGE + 4].try_into()?);
                    ensure!(is == *held[i], "the card reads {is:#x} in page {p}, not {:#x}, after {reads} reads", *held[i]);
                }
                reads += list.len();
                drop(held);
                next_frame();
            }
            Ok(reads)
        };
        let result = check();
        done.store(true, SeqCst);
        result
    });
    let reads = result?;
    eprintln!(
        "own stress | card reads={reads} cpu={} moves={} bound={} | {}",
        cpu.load(SeqCst),
        MOVES.load(SeqCst) - moves,
        bound(),
        own::counts(),
    );
    assert_eq!(bad.load(SeqCst), 0, "stale for the CPU");
    let brought = own::brought() - brought;
    assert_eq!(brought > 100, level == 3, "over the second queue: {brought}");
    assert!(MOVES.load(SeqCst) - moves > 100, "hardly anything moved");
    assert!(!BROKEN.load(SeqCst));

    TEST_SWITCH.store(1, SeqCst);
    let until = Instant::now() + Duration::from_secs(5);
    while OURS_ALL.load(SeqCst) != 0 && Instant::now() < until {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    assert_eq!(OURS_ALL.load(SeqCst), 0);
    for (p, is) in truth.iter().enumerate() {
        assert_eq!(word(base + p * PAGE), *lock(is), "page {p}");
    }
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// `HOT_REST_GROWS`: each time the CPU fetches a page again it rests twice as
/// long, and one that lived in VRAM for long begins anew.
#[test]
fn a_page_fetched_again_and_again_rests_longer() {
    // SAFETY: a zeroed `Page` is a valid one, as for `Area`.
    let page: Page = unsafe { std::mem::zeroed() };
    let mut now = 100_000;
    let mut rests = Vec::new();
    for stay in [10, 10, 10, 10, 10, 10, own::MOST_REST + 1, 10] {
        page.since.store(now, Relaxed);
        now += stay;
        own::fetched(&page, now);
        rests.push(own::rest_after(page.fetched.load(Relaxed)));
        now += rests.last().unwrap();
    }
    assert_eq!(rests, [2048, 4096, 8192, 16384, 20_000, 20_000, 2048, 4096]);
    page.fetched.store(u8::MAX, Relaxed);
    own::fetched(&page, page.since.load(Relaxed));
    assert_eq!(own::rest_after(page.fetched.load(Relaxed)), own::MOST_REST);
}

#[test]
fn pages_wait_for_each_other_but_not_for_long() {
    // Nothing is ready.
    assert!(!goes(0, 0, 0) && !goes(0, 500, 64));
    // Without a group each goes when its trial is over.
    assert!(goes(1, TRIAL_FRAMES, 0));
    // With one they wait for the number, or for the oldest.
    assert!(!goes(63, TRIAL_FRAMES, 64) && goes(64, TRIAL_FRAMES, 64));
    assert!(!goes(1, 3 * TRIAL_FRAMES - 1, 64) && goes(1, 3 * TRIAL_FRAMES, 64));
    // The largest group the menu gives can be reached.
    assert!(goes(BATCH, TRIAL_FRAMES, 384));
}
