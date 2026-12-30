//! Rays that hit, as one setting of the start: `OLDWOLF_RAY_LIGHT=1`, off by
//! itself.
//!
//! The title's trees are built by card programs that ours cannot run. Its ray
//! programs are therefore translated to find nothing (`miss` and `noraw` in
//! `programs.txt`), and a light probe in a room sees the sky. With the setting
//! the trees are ours ([`crate::direct::own_memory`]), and those of [`PROGRAMS`]
//! are translated without the two. Such a translation is a file of its own
//! beside the other, so either way nothing is translated anew.
//!
//! It stands for `OLDWOLF_OWN_TREES`, its `_KEYS`, `OLDWOLF_RAY_NODE`,
//! `OLDWOLF_RAY_SCALAR`, `OLDWOLF_RAY_BOUNDS`, `OLDWOLF_GREY_ANY_FRAME` and
//! `GREY_RESOLVES` with its list, and the title goes on preparing the scene of
//! the rays (`OLDWOLF_RAY_SCENE_REST`). It is read once: the title writes the
//! record of a scene a single time, and its library is caught while it loads.
//! `RAYS_HIT=0` empties the trees in the running game.

use std::{collections::HashMap, sync::OnceLock};

/// The programs whose rays go through trees of ours, with their options of
/// `programs.txt` when they do. A program belongs here only if all it reads by
/// address comes out of such a tree: the others would read what the title has
/// there, which is not on the card.
const PROGRAMS: [(&str, &str); 2] = [
    // Light probes of the world. Without the wave's sections its walk does not end.
    ("3592426e3e9142d8", "v2,wave"),
    // Fog probes.
    ("36f04a4ed0ad1d9b", "v2"),
];

/// The resolves that `direct::skip` leaves out, and that ask what a wall is made
/// of. The grey one runs in place of them (`own_memory::grey_for`).
pub(crate) const GREY_RESOLVES: &str = include_str!("../../../rx580/skip/grey_resolves.txt");

pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("OLDWOLF_RAY_LIGHT").is_some_and(|v| v == "1");
        if on {
            eprintln!("oldwolf ray light | on | programs={}", PROGRAMS.len());
        }
        on
    })
}

/// How a program is translated for rays that hit; `None` for all but a few.
pub(crate) fn options(hash: &str) -> Option<&'static str> {
    let key = hash.get(..16)?;
    PROGRAMS.iter().find(|(name, _)| *name == key).map(|&(_, options)| options)
}

const FLOOR: u64 = 0x1_0000;

/// How many places of a program read by an address without having looked at it.
/// An address is looked at when the block of the read is entered only with
/// `address >= 0x10000`, or when a buffer that is not there (`base == 0`) is
/// taken for another or not read. Without a tree, or with an empty record, every
/// address is below that, so such a program ends as if its rays had missed.
pub(crate) fn unchecked_reads(words: &[u32]) -> usize {
    let mut made: HashMap<u32, &[u32]> = HashMap::new();
    let mut long: HashMap<u32, u64> = HashMap::new();
    // The ways into a block: the condition, if it is entered when that holds.
    let mut into: HashMap<u32, Vec<Option<u32>>> = HashMap::new();
    let mut reads = Vec::new();
    let (mut block, mut rest) = (0, words.get(5..).unwrap_or_default());
    while let Some(&first) = rest.first() {
        let Some((op, tail)) = rest.split_at_checked((first >> 16) as usize).filter(|(op, _)| !op.is_empty()) else {
            return usize::MAX;
        };
        rest = tail;
        match (first as u16, op) {
            (43, &[_, _, id, low, high]) => drop(long.insert(id, u64::from(high) << 32 | u64::from(low))),
            (248, &[_, label]) => block = label,
            (249, &[_, to]) => into.entry(to).or_default().push(None),
            (250, &[_, condition, then, other, ..]) => {
                into.entry(then).or_default().push(Some(condition));
                into.entry(other).or_default().push(None);
            }
            (251, &[_, _, ref labels @ ..]) => labels.iter().for_each(|&to| into.entry(to).or_default().push(None)),
            (CONVERT_U_TO_PTR, &[_, _, _, address]) => reads.push((block, address)),
            // OpBitcast, OpIAdd, OpLogicalAnd, OpSelect, OpINotEqual,
            // OpUGreaterThan, OpUGreaterThanEqual.
            (124 | 128 | 167 | 169 | 171 | 172 | 174, &[_, _, id, ..]) => drop(made.insert(id, op)),
            _ => {}
        }
    }
    let look = Look { made, long };
    let seen = |(block, address): &(u32, u32)| {
        let entered = match into.get(block).map(Vec::as_slice) {
            Some(&[Some(condition)]) => Some(condition),
            _ => None,
        };
        look.is_there(*address) || entered.is_some_and(|condition| look.holds(condition, *address))
    };
    reads.iter().filter(|read| !seen(read)).count()
}

const CONVERT_U_TO_PTR: u16 = 120;

struct Look<'a> {
    made: HashMap<u32, &'a [u32]>,
    long: HashMap<u32, u64>,
}

impl Look<'_> {
    /// An address without what is added to it.
    fn root(&self, mut id: u32) -> u32 {
        while let Some(&&[op, _, _, a, b]) = self.made.get(&id)
            && op as u16 == 128
        {
            id = match (self.long.contains_key(&a), self.long.contains_key(&b)) {
                (false, true) => a,
                (true, false) => b,
                _ => break,
            };
        }
        id
    }

    /// Whether the condition says that a buffer is there, or that `address` is one.
    fn holds(&self, condition: u32, address: u32) -> bool {
        match self.made.get(&condition) {
            Some(&&[op, _, _, a, b]) => match op as u16 {
                167 => self.holds(a, address) || self.holds(b, address),
                171 => [a, b].iter().any(|id| self.long.get(id) == Some(&0)),
                174 => self.long.get(&b) == Some(&FLOOR) && self.root(a) == self.root(address),
                // What `picture::noraw` makes of it: never.
                172 => a == b,
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether the address is that of a buffer, or of another when that is not there.
    fn is_there(&self, address: u32) -> bool {
        match self.made.get(&address) {
            Some(&&[op, _, _, a, b]) if op as u16 == 128 => self.is_there(a) || self.is_there(b),
            Some(&&[op, _, _, a]) if op as u16 == 124 => self.is_there(a),
            Some(&&[op, _, _, condition, _, _]) if op as u16 == 169 => self.is_a_buffer(condition),
            _ => false,
        }
    }

    fn is_a_buffer(&self, condition: u32) -> bool {
        match self.made.get(&condition) {
            Some(&&[op, _, _, a, b]) => match op as u16 {
                167 => self.is_a_buffer(a) || self.is_a_buffer(b),
                171 => [a, b].iter().any(|id| self.long.get(id) == Some(&0)),
                // Its size, which is 0 when it is not there, holds the read.
                174 => matches!(self.made.get(&a), Some(&&[op, _, _, there, _, _]) if op as u16 == 169 && self.is_a_buffer(there)),
                _ => false,
            },
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read of the address `read`, in a block entered with `condition`:
    /// 20 is an address, 21 another, 22 is 20 + 8, 23 a buffer or another one, and
    /// so is 28, by the buffer's size.
    fn module(condition: &[u32], read: u32) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 60, 0];
        let mut op = |code: u32, args: &[u32]| {
            w.push((args.len() as u32 + 1) << 16 | code);
            w.extend(args);
        };
        op(43, &[3, 10, 0, 0]);
        op(43, &[3, 11, FLOOR as u32, 0]);
        op(43, &[3, 12, 8, 0]);
        op(248, &[50]);
        op(128, &[3, 22, 20, 12]);
        op(171, &[1, 30, 20, 10]);
        op(169, &[3, 24, 30, 20, 21]);
        op(128, &[3, 23, 24, 25]);
        op(169, &[2, 26, 30, 17, 18]);
        op(174, &[1, 27, 26, 19]);
        op(169, &[3, 28, 27, 20, 21]);
        op(174, &[1, 34, 17, 19]);
        op(169, &[3, 29, 34, 20, 21]);
        op(condition[0], &[&[1, 31], &condition[1..]].concat());
        op(167, &[1, 32, 33, 31]);
        op(247, &[52, 0]);
        op(250, &[32, 51, 52]);
        op(248, &[51]);
        op(120, &[4, 40, read]);
        op(249, &[52]);
        op(248, &[52]);
        w
    }

    #[test]
    fn every_read_by_address_is_looked_at() {
        let floor = |of: u32| [174, of, 11];
        assert_eq!(unchecked_reads(&module(&floor(20), 20)), 0);
        assert_eq!(unchecked_reads(&module(&floor(20), 22)), 0, "the same address and a little more");
        assert_eq!(unchecked_reads(&module(&floor(22), 20)), 0);
        assert_eq!(unchecked_reads(&module(&floor(21), 20)), 1, "another address was looked at");
        assert_eq!(unchecked_reads(&module(&[174, 20, 12], 20)), 1, "another floor");
        assert_eq!(unchecked_reads(&module(&[176, 20, 11], 20)), 1, "below it");
        assert_eq!(unchecked_reads(&module(&[171, 20, 10], 21)), 0, "a buffer that is there");
        assert_eq!(unchecked_reads(&module(&[172, 11, 11], 21)), 0, "never read");
        assert_eq!(unchecked_reads(&module(&[176, 20, 11], 23)), 0, "a buffer, or the other one");
        assert_eq!(unchecked_reads(&module(&[176, 20, 11], 28)), 0, "a buffer that is long enough");
        assert_eq!(unchecked_reads(&module(&[176, 20, 11], 29)), 1, "another number that is");
        // The same block entered another way as well.
        let mut two = module(&floor(20), 20);
        two.extend([2 << 16 | 248, 53, 2 << 16 | 249, 51]);
        assert_eq!(unchecked_reads(&two), 1);
        two.push(0);
        assert_eq!(unchecked_reads(&two), usize::MAX, "cut short");
    }

    #[test]
    fn the_programs_and_the_resolves_are_named_once() {
        let keys: std::collections::HashSet<&str> = GREY_RESOLVES.lines().collect();
        assert_eq!(keys.len(), GREY_RESOLVES.lines().count());
        assert_eq!(keys.len(), 322);
        assert!(keys.iter().all(|key| key.len() == 32 && key.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())));
        for (key, of) in PROGRAMS {
            let miss = crate::programs::get(key);
            assert!(miss.has("miss") && miss.has("noraw"), "{key} finds nothing without the setting");
            assert!(!of.contains("miss") && !of.contains("noraw"));
            assert!(!keys.iter().any(|one| one.starts_with(key)));
        }
    }

    /// `OLDWOLF_RAY_FILES=<folder>`: the prepared programs of both kinds.
    #[test]
    #[ignore = "needs a folder of prepared programs"]
    fn the_prepared_ray_programs_look_at_every_address() {
        let folder = std::env::var_os("OLDWOLF_RAY_FILES").expect("OLDWOLF_RAY_FILES");
        for (key, _) in PROGRAMS {
            for rays in [false, true] {
                let start = crate::programs::with_rays(rays, || crate::programs::Program::filename(&format!("{key:0<64}")));
                let end = start.split_once('.').unwrap().1;
                let path = std::fs::read_dir(&folder).unwrap().map(|e| e.unwrap().path()).find(|path| {
                    path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with(key) && name.ends_with(end))
                });
                let bytes = std::fs::read(path.unwrap_or_else(|| panic!("no file of {key} with rays={rays}"))).unwrap();
                let words: Vec<_> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let at = words.iter().position(|&w| w == 0x0723_0203).expect("a refused program");
                let count = |code: u16| {
                    let (mut n, mut at) = (0, at + 5);
                    while at < words.len() && words[at] >> 16 != 0 {
                        n += usize::from(words[at] as u16 == code);
                        at += (words[at] >> 16) as usize;
                    }
                    n
                };
                let (reads, floors) = (count(CONVERT_U_TO_PTR), count(174));
                println!("{key} rays={rays} | words={} reads={reads} compares={floors} unchecked={}", words.len() - at, unchecked_reads(&words[at..]));
                assert!(reads > 0);
                assert_eq!(unchecked_reads(&words[at..]), 0);
            }
        }
    }
}
