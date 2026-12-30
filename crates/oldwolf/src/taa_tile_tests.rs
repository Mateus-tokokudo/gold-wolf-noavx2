//! Card-free proof for both real OWC tails. Use OLDWOLF_TAA_TEST_FAST=...fast.owc.
use super::cpu_vm::{BufDesc, GroupAudit, LANES, ParsedSpv, VmEnv, compare_results, run_parsed};
use crate::direct::bindless::Prepared;
use std::{collections::BTreeSet, path::PathBuf};

const PORTS: [[u32; 5]; 9] = [
    [370, 574, 579, 580, 581],
    [597, 731, 758, 759, 757],
    [776, 928, 936, 937, 938],
    [954, 1106, 1114, 1115, 1116],
    [1132, 1273, 1276, 1274, 1275],
    [1310, 1440, 1472, 1452, 1453],
    [1488, 1619, 1632, 1630, 1631],
    [1666, 1797, 1810, 1808, 1809],
    [1843, 1997, 2026, 2024, 2025],
];

const BASE: u32 = 16;
const CB: u64 = 0x8000_0000;
const EXPOSURE: u64 = 0x8001_0000;

fn scene(seed: u64, group: [u32; 2], src: [u32; 2], dst: [u32; 2]) -> VmEnv {
    let mut env = VmEnv::deterministic(seed);
    env.workgroup_id = [group[0], group[1], 0];
    env.push_override = Some(vec![BASE, 64]);
    env.img_salt = seed;
    env.img_mode = 0;
    env.img_overrides.clear();
    env.img_lane_overrides.clear();
    env.helper_mask = 0;
    env.slots[(BASE + 22) as usize] = BufDesc { base: CB, size: 1024, stride: 16 };
    env.slots[68] = BufDesc { base: EXPOSURE, size: 64, stride: 8 };
    env.write_u32(EXPOSURE, [1.0f32, 0.125, 8.0][seed as usize % 3].to_bits());
    for i in 0..256 {
        env.write_u32(CB + 4 * i, 0.25f32.to_bits());
    }
    for i in 0..2 {
        env.write_u32(CB + 4 * i, (src[i as usize] as f32).to_bits());
        env.write_u32(CB + 40 + 4 * i, (1.0 / dst[i as usize] as f32).to_bits());
    }
    // +22 vector 11 yz drive exposure. Two independent conditional outputs.
    env.write_u32(CB + 180, 1f32.to_bits());
    env.write_u32(CB + 184, 0f32.to_bits());
    env.write_u32(CB + 164, (seed & 1) as u32);
    env.write_u32(CB + 104, ((seed >> 1) & 1) as u32);
    env.audit = Some(GroupAudit {
        capture: PORTS.into_iter().flatten().collect(),
        ..Default::default()
    });
    env
}

fn source() -> PathBuf {
    std::env::var_os("OLDWOLF_TAA_TEST_FAST").expect("set OLDWOLF_TAA_TEST_FAST").into()
}

#[test]
#[ignore = "requires the audited TAA2 FAST file and sibling tile"]
fn taa_tile_real_workgroups() {
    let path = source();
    let tile = path.with_file_name(path.file_name().unwrap().to_str().unwrap().replace(".fast.owc", ".taa-tile-v1.owc"));
    let (words, push, base, count, _) = Prepared::read_owc_for_test(&path).unwrap();
    let (tiled, _, _, _, _) = Prepared::read_owc_for_test(&tile).unwrap();
    let original = ParsedSpv::parse(&words).unwrap();
    let variant = ParsedSpv::parse(&tiled).unwrap();
    let hd = [1280, 720];
    let out = [1920, 1080];
    let cases = [
        ([0, 0], hd, out, true),
        ([1, 1], hd, out, true),
        ([239, 134], hd, out, true),
        ([239, 0], hd, out, true),
        ([0, 134], hd, out, true),
        ([121, 67], hd, out, true),
        ([90, 38], [960, 540], out, true),
        ([30, 31], [1277, 719], out, true),
        ([0, 0], [1, 1], out, true),
        ([10, 10], [1440, 810], out, true),
        ([42, 16], out, out, false),
        ([10, 10], out, hd, false),
        ([9, 9], [1600, 540], out, false),
    ];
    let mut all_writes = 0;
    let mut cases_run = 0;
    let mut tiled_groups = 0;
    let mut regions = BTreeSet::new();
    let mut history = None;
    for (i, (group, src, dst, fits)) in cases.into_iter()
        .chain(std::iter::repeat_n(([120, 67], hd, out, true), 9)).enumerate()
    {
        let mut a = scene(i as u64 + 1, group, src, dst);
        if i >= cases.len() {
            let special = [
                [0, 0x8000_0000, 1, 0x007f_ffff],
                [0x7fc0_1234, 0x7f80_0000, 0xff80_0000, 0x8000_0000],
                [65504f32.to_bits(), 0x0080_0000, 1, 0x3f80_0000],
            ];
            if let Some(&rgba) = special.get(i - cases.len()) {
                a.img_overrides.insert(BASE + 7, rgba);
            }
            if let Some(previous) = history {
                a.img_overrides.insert(BASE + 3, previous);
            }
            a.img_overrides.insert(BASE + 10, [0.75f32.to_bits(), (-0.25f32).to_bits(), 0, 0]);
        }
        let mut b = a.clone();
        b.audit.as_mut().unwrap().lds_words = Some(320);
        let (live, _) = run_parsed(&original, &push, base, count, &mut a, 100_000).unwrap();
        let (new, _) = run_parsed(&variant, &push, base, count, &mut b, 100_000).unwrap();
        let left = a.audit.unwrap();
        let right = b.audit.unwrap();
        assert_eq!(right.barriers, usize::from(fits), "case {i}");
        assert_eq!(right.reads, if fits { 45 * LANES } else { 0 });
        assert_eq!(left.values.len(), 45);
        for id in PORTS.into_iter().flatten() {
            for lane in 0..LANES {
                assert_eq!(left.values[&id][lane], right.values[&id][lane], "case {i} lane {lane} %{id}");
            }
        }
        let taps = |a: &GroupAudit| a.fetches.iter().copied().filter(|v| v.0 == BASE + 7).collect::<Vec<_>>();
        let (old, new_taps) = (taps(&left), taps(&right));
        assert_eq!(old.len(), 576);
        assert_eq!(new_taps.len(), if fits { 64 } else { 576 });
        assert_eq!(old.into_iter().collect::<BTreeSet<_>>(), new_taps.into_iter().collect::<BTreeSet<_>>());
        if i == 5 {
            assert!(left.values[&370].iter().collect::<BTreeSet<_>>().len() > 8, "degenerate colour input");
        }
        assert_eq!(left.writes, right.writes, "per-lane write trace case {i}");
        compare_results(&format!("case {i}"), &live, &new).unwrap();
        let written: BTreeSet<_> = left.writes.iter().map(|w| w.1 - BASE).collect();
        for slot in [15, 16, 17, 18, 19, 20] {
            let expected = match slot {
                17 => ((i + 1) & 2) == 0,
                19 => ((i + 1) & 2) != 0,
                18 => ((i + 1) & 1) != 0,
                _ => true,
            };
            assert_eq!(written.contains(&slot), expected, "case {i} region {slot}");
            if expected {
                assert_eq!(left.writes.iter().filter(|w| w.1 == BASE + slot).count(), LANES);
            }
        }
        regions.extend(written);
        history = left.writes.iter().find(|w| w.1 == BASE + 20).map(|w| w.3);
        all_writes += left.writes.len();
        cases_run += 1;
        tiled_groups += usize::from(fits);
    }
    assert_eq!(regions.len(), 6);
    eprintln!("TAA2 groups={cases_run} tiled={tiled_groups} values={} regions={regions:?} writes={all_writes} bit_diffs=0",
        cases_run * 45 * LANES);

    // Negative control: a VM that made stores visible immediately could
    // falsely prove a shader whose barrier had been removed.
    let mut broken = tiled;
    let mut at = 5;
    while at < broken.len() && broken[at] & 65535 != 224 {
        at += (broken[at] >> 16) as usize;
    }
    assert_eq!(broken[at] >> 16, 4);
    broken.drain(at..at + 4);
    let mut env = scene(7, [34, 34], hd, out);
    env.audit.as_mut().unwrap().lds_words = Some(320);
    let negative = ParsedSpv::parse(&broken).unwrap();
    let err = run_parsed(&negative, &push, base, count, &mut env, 100_000).err().unwrap();
    assert!(err.contains("unpublished LDS read"), "{err}");
}
