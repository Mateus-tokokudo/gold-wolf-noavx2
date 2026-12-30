use super::*;

fn make(bytes: usize) -> Stamps {
    Stamps(OnceLock::from(StampMap::new(bytes.div_ceil(SPARSE_PAGE))))
}

#[test]
fn grouped_and_flat_match_after_each_update() {
    const P: usize = SPARSE_PAGE;
    let mut x = 0x1234_abcd_9876_5432u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x as usize
    };
    for pages in [1, GROUP - 1, GROUP, GROUP + 1, 2 * GROUP, 257, 513] {
        let size = pages * P - 7;
        let flat = make(size);
        let grouped = make(size);
        let mut expected = vec![0u64; pages];
        for i in 0..1024 {
            let from = next() % (size + P);
            let len = [0, 1, P, GROUP * P, NO_LENGTH, next() % (size + 1)][i % 6];
            let end = (from + len).min(size);
            let stamp = pack_stamp((next() % 23) as u32, (next() % 128) as u64);
            if from < end {
                for value in &mut expected[from / P..end.div_ceil(P)] {
                    *value = (*value).max(stamp);
                }
            }
            for (map, mode) in [(&flat, false), (&grouped, i % 7 != 0)] {
                map.set_mode(size, from, from + len, stamp, mode);
                for (page, &value) in expected.iter().enumerate() {
                    assert_eq!(map.0.get().unwrap().get(page), Some(value));
                }
            }
        }
    }
}

#[test]
fn grouped_expiry_uses_the_largest_packed_stamp() {
    const P: usize = SPARSE_PAGE;
    let size = 4 * GROUP * P;
    let map = make(size);
    map.set_mode(size, 0, size, pack_stamp(1, 20), true);
    map.set_mode(size, P, P + 1, pack_stamp(2, 10), false);
    assert!(map.any_after(0, P, 10, 4));
    assert!(!map.any_after(P, 2 * P, 10, 4));
    assert!(map.any_after(P, 2 * P, 10, 3));
    map.set_mode(size, 0, size, pack_stamp(3, 2), true);
    assert!(!map.any_after(0, size, 2, 5));
    assert!(map.any_after(0, size, 1, 5));
    assert!(map.any_after(size, size + 1, 999, 999));
}

#[test]
fn overlapping_workers_preserve_every_page_maximum() {
    const P: usize = SPARSE_PAGE;
    const SIZE: usize = 2048 * P;
    let flat = make(SIZE);
    let grouped = make(SIZE);
    std::thread::scope(|scope| {
        for worker in 0..6 {
            let (flat, grouped) = (&flat, &grouped);
            scope.spawn(move || {
                for i in 0..4096 {
                    let from = (i * 7919 + worker * 997) % SIZE;
                    let end = from + if i % 3 == 0 { P } else { NO_LENGTH };
                    let stamp = pack_stamp((i / 8) as u32, (i + worker) as u64);
                    flat.set_mode(SIZE, from, end, stamp, false);
                    grouped.set_mode(SIZE, from, end, stamp, true);
                }
            });
        }
    });
    for i in 0..SIZE / P {
        assert_eq!(
            flat.0.get().unwrap().get(i),
            grouped.0.get().unwrap().get(i)
        );
    }
}

/// Supply oldwolf-frame-uses-*.tsv via OLDWOLF_STAMP_TRACE to time a
/// captured address distribution. This measures stamp updates in isolation.
#[test]
#[ignore = "offline page-stamp benchmark"]
fn stamp_cost() {
    use std::{hint::black_box, time::Instant};
    const SIZE: usize = 16 << 30;
    let mut requests = Vec::new();
    if let Some(path) = std::env::var_os("OLDWOLF_STAMP_TRACE") {
        let trace = std::fs::read_to_string(path).unwrap();
        for line in trace.lines() {
            let Some(homes) = line.split('\t').nth(9) else {
                continue;
            };
            for token in homes.split_ascii_whitespace() {
                let Some((key, tag)) = token.split_once('=') else {
                    continue;
                };
                if !tag.starts_with("rmem:") {
                    continue;
                }
                let Some((addr, len)) = key.strip_prefix('b').and_then(|k| k.split_once('+'))
                else {
                    continue;
                };
                let addr = usize::from_str_radix(addr, 16).unwrap() % SIZE;
                let len = usize::from_str_radix(len, 16).unwrap();
                requests.push((addr, len));
            }
        }
    } else {
        for i in 0..5231usize {
            requests.push((i.wrapping_mul(0x9e37_79b9) % SIZE, 256));
        }
    }
    assert!(!requests.is_empty());
    for (label, len) in [
        ("as listed", None),
        ("unknown", Some(NO_LENGTH)),
        ("short", Some(256)),
    ] {
        let mut times = [vec![], vec![]];
        let maps = [make(SIZE), make(SIZE)];
        for turn in 0..24 {
            for j in 0..2 {
                let which = j ^ (turn & 1);
                let map = &maps[which];
                let start = Instant::now();
                for (i, &(addr, listed)) in black_box(&requests).iter().enumerate() {
                    let stamp = pack_stamp(1 + turn as u32, (i / 256) as u64);
                    map.set_mode(SIZE, addr, addr + len.unwrap_or(listed), stamp, which == 1);
                }
                let ns = start.elapsed().as_nanos() as f64 / requests.len() as f64;
                if turn >= 3 {
                    times[which].push(ns);
                }
            }
        }
        for page in 0..SIZE / SPARSE_PAGE {
            assert_eq!(
                maps[0].0.get().unwrap().get(page),
                maps[1].0.get().unwrap().get(page)
            );
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!(
            "{label} n={} flat/grouped ns per call {:.2}/{:.2}",
            requests.len(),
            times[0][10],
            times[1][10]
        );
    }
}

#[test]
fn a_page_reader_never_loses_a_published_group() {
    use std::sync::mpsc::sync_channel;
    const P: usize = SPARSE_PAGE;
    const SIZE: usize = 3 * GROUP * P;
    let stamps = make(SIZE);
    let (start, go) = sync_channel(0);
    let (done, finish) = sync_channel(0);
    std::thread::scope(|scope| {
        let (start, finish) = (start, finish);
        let shared = &stamps;
        scope.spawn(move || {
            for n in 1..=4096 {
                go.recv().unwrap();
                shared.set_mode(SIZE, GROUP * P, 2 * GROUP * P, n, n % 5 != 0);
                done.send(()).unwrap();
            }
        });
        for n in 1..=4096 {
            let page = GROUP + n as usize % GROUP;
            let from = page * P + 1;
            start.send(()).unwrap();
            let seen = stamps.0.get().unwrap().get(page).unwrap();
            finish.recv().unwrap();
            assert!(seen == n - 1 || seen == n);
            assert!(stamps.any_after(from, from + 1, n - 1, 0));
            assert!(!stamps.any_after(from, from + 1, n, 0));
            assert!(!stamps.any_after(0, GROUP * P, 0, 0));
            assert!(!stamps.any_after(2 * GROUP * P, SIZE, 0, 0));
        }
    });
}

#[test]
fn every_reader_sees_the_same_ranges_across_live_changes() {
    use crate::live::{self, Id};
    const P: usize = SPARSE_PAGE;
    const SIZE: usize = 64 * P;
    let _serial = super::super::tests::SERIAL
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let previous = [Id::GroupPageStamps, Id::UnreadPagesLifetime].map(live::int);
    let [flat, switched] = std::array::from_fn(|_| after_use::tests::region());
    tests::LIES.set(Some(|_, _| Lies::Textures));
    assert_eq!(live::default_value(Id::GroupPageStamps), 1);
    assert!(!live::def(Id::GroupPageStamps).startup_only);
    for (n, (from, end, known)) in [
        (3 * P + 1, 56 * P, false),
        (16 * P, 33 * P, true),
        (4 * P, 64 * P, true),
        (31 * P, 32 * P, false),
        (16 * P, 48 * P, false),
    ]
    .into_iter()
    .enumerate()
    {
        let stamp = pack_stamp(1 + n as u32, 11 + n as u64);
        for (region, grouped) in [(&flat, false), (&switched, n % 2 == 0)] {
            live::set_for_test(Id::GroupPageStamps, i64::from(grouped));
            region.given.set(SIZE, from, end);
            region.given_stamps.set(SIZE, from, end, stamp);
            if known {
                region.given_known_stamps.set(SIZE, from, end, stamp);
            }
        }
        for lifetime in [0, 1] {
            live::set_for_test(Id::UnreadPagesLifetime, lifetime);
            for (work, frame) in [(0, 0), (11, 3), (13, 5), (99, 4), (99, 99)] {
                let parts = [(0, 23 * P), (25 * P, SIZE)];
                assert_eq!(
                    unread(&flat, &parts, work, frame),
                    unread(&switched, &parts, work, frame)
                );
                for page in 0..64 {
                    let (a, b) = (page * P, (page + 1) * P);
                    assert_eq!(
                        all_unread(&flat, a, b, work, frame),
                        all_unread(&switched, a, b, work, frame)
                    );
                    assert_eq!(
                        classify_unordered(&flat, a, b, work, frame),
                        classify_unordered(&switched, a, b, work, frame)
                    );
                }
            }
        }
    }
    tests::LIES.set(None);
    live::set_for_test(Id::GroupPageStamps, previous[0]);
    live::set_for_test(Id::UnreadPagesLifetime, previous[1]);
}
