//! What `MESH_PREP_SHORT` makes of a pass is what the runtime makes of it when
//! it is held for all of it.

use std::time::Instant;

use super::*;
use crate::{
    direct::{descriptors::title_view, record_bench::make_bench_device},
    guest::core_memory::{
        self,
        tests::{FORCE, SERIAL, TestSection},
    },
};

const PAGE: u64 = 64 << 10;
/// Somewhere the title has nothing.
const AT: u64 = 0x7b30_0000_0000;
const PAGES: u64 = 32;
/// Room for a mesh, a list or the arguments of many draws.
const PART: u64 = 4096;
const PARTS: u64 = PAGE / PART;
const LABELS: [&str; 3] = ["vs=a", "vs=b", "vs=c"];

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
}

/// Two sections, and title pages that show one or the other.
struct Title {
    device: Ref<Device>,
    sections: [TestSection; 2],
}

impl Title {
    fn new(random: &mut Random) -> Result<Self> {
        let device = make_bench_device();
        let bytes = (PAGES * PAGE) as usize;
        let sections = [TestSection::new(bytes)?, TestSection::new(bytes)?];
        for section in &sections {
            core_memory::section_opened(section.handle, bytes as u64, true);
            for part in section.title().chunks_exact_mut(PART as usize) {
                part[..4].copy_from_slice(&(1 + random.below(250) as u32).to_le_bytes());
            }
        }
        let title = Self { device, sections };
        (0..PAGES).for_each(|page| title.show(page, random));
        Ok(title)
    }

    fn show(&self, page: u64, random: &mut Random) {
        let (section, from) = (&self.sections[random.below(2) as usize], random.below(PAGES) * PAGE);
        core_memory::view_mapped((AT + page * PAGE) as usize, PAGE as usize, section.handle, from);
    }

    /// The title puts something else at a page.
    fn show_another(&self, page: u64, random: &mut Random) {
        core_memory::view_unmapping((AT + page * PAGE) as usize, PAGE as usize);
        self.show(page, random);
        crate::guest::advance_test_epoch();
    }

    /// Half of them all in their record, as `PLAIN_SLOTS` has them.
    fn view(&self, random: &mut Random) -> MeshView {
        let part = AT + random.below(PAGES * PARTS) * PART;
        if random.one_in(2) {
            return MeshView::Plain { address: part, size: PART as u32, stride: 4 };
        }
        title_view(&self.device, part, PART as u32 / 4, 4).into()
    }

    fn draws(&self, count: u64, random: &mut Random) -> Vec<MeshDraw> {
        let arguments: Vec<_> = (0..4)
            .map(|_| Resource::from_test_guest_buffer(&self.device, AT + random.below(PAGES * PARTS) * PART, PART))
            .collect();
        let binding = |random: &mut Random| MeshListBinding {
            handle: 0,
            descriptor: self.view(random),
            base_elem: (random.below(200) + if random.one_in(8) { 900 } else { 0 }) as u32,
            entry_mask: 0x1ffff,
        };
        (0..count)
            .map(|_| {
                let copies = random.one_in(3).then(|| copies::CopiesDraw {
                    shift: random.below(6).saturating_sub(3) as u8,
                    record: random.one_in(2).then(|| copies::Record {
                        handle: 0,
                        descriptor: self.view(random),
                        offset: 4 * random.below(1100),
                    }),
                    unlisted: random.one_in(6).then(|| "nowhere".to_owned()),
                });
                MeshDraw {
                    topology_handle: 0,
                    topology: self.view(random),
                    list: random.one_in(3).then(|| binding(random)),
                    direct_mod: copies.is_some() || random.one_in(3),
                    copies,
                    launch: if random.one_in(3) {
                        MeshLaunch::Direct { groups: random.below(600) as u32 }
                    } else {
                        let arguments = arguments[random.below(4) as usize].clone();
                        MeshLaunch::Indirect { arguments, offset: 4 * random.below(1000) }
                    },
                    in_order: false,
                }
            })
            .collect()
    }

    fn pass<'a>(&self, draws: &[MeshDraw], frame: u64) -> Result<PassPrep<'a>> {
        let meshes: Vec<_> = draws.iter().enumerate().map(|(n, draw)| Some((draw, LABELS[n % 3]))).collect();
        let mut staged = own_arguments(&self.device, draws.iter().map(|draw| Some(&draw.launch)))?;
        prepare_pass(&self.device, &meshes, &mut staged, frame, &mut Default::default(), &[])
    }

    fn end(self) {
        core_memory::view_unmapping(AT as usize, (PAGES * PAGE) as usize);
        core_memory::flush_binds(&self.device.gpu);
        // SAFETY: nothing else is on this device.
        let _ = unsafe { self.device.gpu.device.device_wait_idle() };
        *self.device.mesh.lock().unwrap() = None;
    }
}

/// A segment whose passes go the short way, whatever the switch says.
fn begin_short() {
    defer_decodes(Vec::new());
    let mut spans = Spans::default();
    spans.set(true);
    assert!(spans.on(), "needs OLDWOLF_COPY_BACKING=1");
    DEFERRED.with(|slot| slot.borrow_mut().as_mut().expect("a segment").spans = Some(spans));
}

/// Whether `a` holds enough kept commands for the draw, which `b` was made
/// after: a later draw of the pass may have asked for a larger table since.
fn fits(a: &PreparedMesh<'_>, b: &PreparedMesh<'_>) -> bool {
    match (&a.table, &b.table) {
        (None, None) => a.guard_count_cap == b.guard_count_cap,
        (Some(one), Some(other)) => {
            let enough = |of: &PreparedMesh<'_>, table: &TopologyCache| {
                of.direct_groups <= table.commands && of.guard_count_cap == table.commands.min(group_cap())
            };
            (one.shift, one.meshlets, one.source_size) == (other.shift, other.meshlets, other.source_size)
                && one.commands <= other.commands
                && enough(a, one)
                && enough(b, other)
        }
        _ => false,
    }
}

fn same(a: &Option<PreparedMesh<'_>>, b: &Option<PreparedMesh<'_>>, made_before: bool) -> bool {
    let (Some(a), Some(b)) = (a, b) else { return a.is_none() && b.is_none() };
    let place = |of: &(Arc<Buffer>, u64)| (of.0.address, of.1);
    let list = |of: &PreparedMesh<'_>| of.list.as_ref().map(|l| (l.0.address, l.1, l.2, l.3, l.4));
    let table = |of: &PreparedMesh<'_>| of.table.as_ref().map(|table| Arc::as_ptr(table).addr());
    Arc::ptr_eq(&a.topology, &b.topology)
        && (a.source.0.address, a.source.1, a.source.2) == (b.source.0.address, b.source.1, b.source.2)
        && (a.guest, a.direct_mod, a.elements, a.label.as_ref()) == (b.guest, b.direct_mod, b.elements, b.label.as_ref())
        && list(a) == list(b)
        && if made_before { fits(a, b) } else { (table(a), a.guard_count_cap) == (table(b), b.guard_count_cap) }
        && (a.record.as_ref().map(place), a.args.as_ref().map(place)) == (b.record.as_ref().map(place), b.args.as_ref().map(place))
        && (a.direct_groups, a.max_groups) == (b.direct_groups, b.max_groups)
}

#[test]
fn gpu_the_short_way_prepares_the_same_pass() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    FORCE.with(|force| force.set(true));
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let title = Title::new(&mut random)?;
    let (mut drawn, mut skipped, mut made, mut tables) = (0, 0, 0, 0);
    for frame in 1..60 {
        begin_short();
        for _ in 0..4 {
            // Each pass has views of its own, as every frame has. Some pages show something else by then.
            if random.one_in(2) {
                title.show_another(random.below(PAGES), &mut random);
            }
            for _ in 0..random.below(6) {
                let at = (random.below(PAGES * PARTS) * PART) as usize;
                let count = 1 + random.below(250) as u32;
                title.sections[random.below(2) as usize].title()[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
            let draws = title.draws(1 + random.below(60), &mut random);
            let short = title.pass(&draws, frame)?;
            assert!(short.short);
            let spans = DEFERRED.with(|slot| slot.borrow_mut().as_mut().unwrap().spans.take());
            let held = title.pass(&draws, frame)?;
            DEFERRED.with(|slot| slot.borrow_mut().as_mut().unwrap().spans = spans);
            // Nothing is new to the runtime now, so this one has to find the same objects.
            let again = title.pass(&draws, frame)?;
            assert!(!held.short && again.short);
            for (short, made_before) in [(&short, true), (&again, false)] {
                assert_eq!(short.skipped, held.skipped, "frame {frame}");
                assert_eq!(short.items.len(), held.items.len());
                for (n, (short, held)) in short.items.iter().zip(&held.items).enumerate() {
                    assert!(
                        same(short, held, made_before),
                        "frame {frame} draw {n}, short made before: {made_before}\nshort {:?}\nheld  {:?}",
                        short.as_ref().map(PreparedMesh::describe),
                        held.as_ref().map(PreparedMesh::describe),
                    );
                }
            }
            made += held.items.iter().flatten().filter(|item| item.max_groups > 0).count();
            tables += held.items.iter().flatten().filter(|item| item.table.is_some()).count();
            drawn += held.items.iter().flatten().count();
            skipped += held.skipped.iter().filter(|&&skipped| skipped).count();
            assert_eq!(short.into_keeps().len(), 1, "one owner for all of it");
        }
        assert!(take_decodes().is_empty());
    }
    println!("draws={drawn} skipped={skipped} with commands of their own={made} with a table={tables}");
    assert!(drawn > 3000 && skipped > 50 && made > 500 && tables > 100);
    title.end();
    FORCE.with(|force| force.set(false));
    Ok(())
}

/// What a mesh draw costs in [`prepare_pass`], for three recorders at once:
/// passes of 33 draws of 500 meshes, about a frame of core2-47.
#[test]
#[ignore = "offline benchmark, run alone with the live settings"]
fn gpu_mesh_prep_cost() -> Result<()> {
    const PASSES: usize = 92;
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    FORCE.with(|force| force.set(true));
    let mut random = Random(0x5eed_1234_5678_9abc);
    let title = Title::new(&mut random)?;
    let passes: Vec<Vec<Vec<MeshDraw>>> =
        (0..3).map(|_| (0..PASSES).map(|_| title.draws(33, &mut random)).collect()).collect();
    for threads in [1, 3] {
        for short in [false, true] {
            let mut times = Vec::new();
            for frame in 1..=20 {
                let started = Instant::now();
                std::thread::scope(|scope| {
                    for passes in &passes[..threads] {
                        let title = &title.device;
                        scope.spawn(move || {
                            FORCE.with(|force| force.set(true));
                            for passes in passes.chunks(2) {
                                if short {
                                    begin_short();
                                }
                                for draws in passes {
                                    let meshes: Vec<_> = draws.iter().map(|draw| Some((draw, LABELS[0]))).collect();
                                    let launches = draws.iter().map(|draw| Some(&draw.launch));
                                    let mut staged = own_arguments(title, launches).expect("arguments");
                                    let copies = &mut Default::default();
                                    let prep = prepare_pass(title, &meshes, &mut staged, frame, copies, &[]).expect("a pass");
                                    std::hint::black_box(prep.into_keeps());
                                }
                                take_decodes();
                            }
                        });
                    }
                });
                times.push(started.elapsed().as_nanos() as f64 / (PASSES * 33) as f64);
            }
            times.sort_unstable_by(f64::total_cmp);
            println!("mesh prepare | recorders={threads} short={short}: {:.0} ns for a draw of each", times[times.len() / 2]);
        }
    }
    drop(passes);
    title.end();
    FORCE.with(|force| force.set(false));
    Ok(())
}
