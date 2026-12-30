//! Continue a lookup in the current snapshot without searching the map again.

use super::*;

/// Position in an immutable snapshot. A view may start in a previous
/// chunk or group, so keep the tails at all three levels when seeking.
struct ViewCursor<'a> {
    groups: &'a [(usize, Arc<ViewGroup>)],
    chunks: &'a [(usize, Arc<Sorted<View>>)],
    views: &'a [(usize, View)],
}

impl<'a> ViewCursor<'a> {
    #[inline]
    fn seek(map: &'a ViewMap, address: usize) -> Option<Self> {
        let groups = &map.groups.0;
        let mut g = map.groups.up_to(address >> VIEW_GROUP_SHIFT).len();
        while g > 0 {
            g -= 1;
            let group = &groups[g].1;
            let mut c = group.up_to(address >> VIEW_CHUNK_SHIFT).len();
            while c > 0 {
                c -= 1;
                let chunk = &group.0[c].1;
                if let Some(i) = chunk.up_to(address).len().checked_sub(1) {
                    return Some(Self {
                        groups: &groups[g + 1..],
                        chunks: &group.0[c + 1..],
                        views: &chunk.0[i..],
                    });
                }
            }
        }
        None
    }
}

impl Iterator for ViewCursor<'_> {
    type Item = (usize, View);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((&view, tail)) = self.views.split_first() {
                self.views = tail;
                return Some(view);
            }
            if let Some(((_, chunk), tail)) = self.chunks.split_first() {
                self.chunks = tail;
                self.views = &chunk.0;
                continue;
            }
            let ((_, group), tail) = self.groups.split_first()?;
            self.groups = tail;
            self.chunks = &group.0;
        }
    }
}

impl ViewMap {
    /// Visit from the last start at or below address to the first
    /// rejected entry or the exclusive end. Return the starting address.
    #[inline]
    pub(super) fn walk_from(
        &self,
        address: usize,
        end: usize,
        cursor: bool,
        mut visit: impl FnMut(usize, View) -> bool,
    ) -> Option<usize> {
        if cursor {
            let walk = ViewCursor::seek(self, address)?;
            let first = walk.views[0].0;
            for (at, view) in walk {
                if at >= end || !visit(at, view) {
                    break;
                }
            }
            Some(first)
        } else {
            let (first, _) = self.at_or_before(address)?;
            for (at, view) in self.range(first, end) {
                if !visit(at, view) {
                    break;
                }
            }
            Some(first)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_matches_two_searches_across_holes_and_snapshot_changes() {
        const C: usize = 1 << VIEW_CHUNK_SHIFT;
        const G: usize = 1 << VIEW_GROUP_SHIFT;
        let mut views = ViewMap::default();
        let mut seed = 1usize;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let check = |map: &ViewMap, address, end| {
            let expected = map.at_or_before(address);
            for fast in [false, true] {
                let mut found = Vec::new();
                let first = map.walk_from(address, end, fast, |at, v| {
                    found.push((at, v));
                    true
                });
                assert_eq!(first, expected.map(|v| v.0));
                if let Some(first) = first {
                    assert!(map.range(first, end).eq(found));
                }
            }
        };
        check(&views, 0, usize::MAX);
        for at in [0, C - 1, C, G - 4, 4 * G + 123, 7 * G, usize::MAX - 1] {
            views.insert(
                at,
                View {
                    end: at + 1,
                    section: at,
                    offset: 0,
                },
            );
        }
        let snapshot = views.clone();
        views.remove(&(G - 4));
        for _ in 0..1024 {
            let at = next() % (8 * G);
            views.insert(
                at,
                View {
                    end: at + 1,
                    section: at,
                    offset: 0,
                },
            );
        }
        for map in [&views, &snapshot] {
            for at in [0, 1, C - 1, C, C + 1, G - 4, G, 3 * G, 7 * G, usize::MAX] {
                for end in [0, at, at.saturating_add(1), usize::MAX] {
                    check(map, at, end);
                }
            }
            for _ in 0..4096 {
                let address = next() % (9 * G);
                check(map, address, address + next() % (G * 2));
            }
        }
    }

    #[test]
    #[ignore = "offline view lookup benchmark"]
    fn view_cursor_cost() {
        use std::{hint::black_box, time::Instant};
        const P: usize = 65536;
        const SIZE: usize = 16 << 30;
        let mut views = ViewMap::default();
        for i in 0..SIZE / P {
            if i % 17 != 0 {
                views.insert(
                    i * P,
                    View {
                        end: (i + 1) * P,
                        section: i / 128,
                        offset: 0,
                    },
                );
            }
        }
        let mut addresses = Vec::new();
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
                    let Some((addr, _)) = key.strip_prefix('b').and_then(|k| k.split_once('+'))
                    else {
                        continue;
                    };
                    addresses.push(usize::from_str_radix(addr, 16).unwrap() % SIZE);
                }
            }
        } else {
            addresses.extend((0..5231usize).map(|i| i.wrapping_mul(0x9e37_79b9) % SIZE));
        }
        assert!(!addresses.is_empty());
        for long in [false, true] {
            let mut times = [vec![], vec![], vec![]];
            for turn in 0..24 {
                let mut sums = [0usize; 3];
                for j in 0..3 {
                    let which = (j + turn) % 3;
                    let start = Instant::now();
                    for &a in black_box(&addresses) {
                        let end = if long { usize::MAX } else { a + 4 };
                        let sum = &mut sums[which];
                        macro_rules! visit {
                            ($walk:expr) => {{
                                let mut at = a;
                                for (start, view) in $walk {
                                    if start > at {
                                        break;
                                    }
                                    *sum = sum.wrapping_add(view.end);
                                    at = view.end;
                                    if at >= end {
                                        break;
                                    }
                                }
                            }};
                        }
                        if which == 0 {
                            if let Some((first, _)) = views.at_or_before(a) {
                                visit!(views.range(first, end));
                            }
                        } else {
                            let mut at = a;
                            let _ =
                                views.walk_from(a, end, black_box(which == 2), |start, view| {
                                    if start > at {
                                        return false;
                                    }
                                    *sum = sum.wrapping_add(view.end);
                                    at = view.end;
                                    at < end
                                });
                        }
                    }
                    let ns = start.elapsed().as_nanos() as f64 / addresses.len() as f64;
                    if turn >= 3 {
                        times[which].push(ns);
                    }
                }
                assert_eq!(sums, [sums[0]; 3]);
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            println!(
                "long={long} n={} base/off/on ns per call {:.2}/{:.2}/{:.2}",
                addresses.len(),
                times[0][10],
                times[1][10],
                times[2][10]
            );
        }
    }
}
