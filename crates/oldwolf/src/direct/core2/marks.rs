//! Which words of the title somebody waits for.
//!
//! The title stores about a hundred values a frame from its queues. Three of
//! four go to words no queue ever waits for: marks of how far it got. The
//! rest are labels, and behind one another queue may go first: only there a
//! segment has to end (`CORE2_STORES_MODE` 5).

use std::sync::{Mutex, MutexGuard};

use super::book::{Key, place};
use crate::direct::descriptors::FastMap;

/// Stores without a waiter after which a word is taken for a mark.
const MARK: u32 = 64;
/// Words that are remembered; the title has some hundred.
const MOST: usize = 1 << 16;

#[derive(Default)]
struct Word {
    stores: u32,
    waited: bool,
}

static WORDS: Mutex<Option<FastMap<Key, Word>>> = Mutex::new(None);

fn words() -> MutexGuard<'static, Option<FastMap<Key, Word>>> {
    WORDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A queue will wait for the word at `address`. From now on a store to it is
/// one to a label, whatever it was before.
pub(super) fn waited(address: u64) {
    let key = place(address);
    words().get_or_insert_default().entry(key).or_default().waited = true;
}

/// Whether somebody may wait for a store to these bytes. `count`: whether
/// the store is being made and not only looked at.
pub(super) fn label(address: u64, bytes: u64, count: bool) -> bool {
    if bytes > 8 || address & 7 != 0 && (address & 7) + bytes > 8 {
        return true;
    }
    let key = place(address);
    let mut words = words();
    let words = words.get_or_insert_default();
    if words.len() > MOST {
        words.retain(|_, word| word.waited);
    }
    let word = words.entry(key).or_default();
    word.stores = word.stores.saturating_add(u32::from(count));
    word.waited || word.stores <= MARK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_is_a_mark_until_somebody_waits_for_it() {
        let at = 0x7b10_0000_0018;
        for _ in 0..MARK {
            assert!(label(at, 8, true));
        }
        assert!(label(at, 8, false) && !label(at, 8, true));
        assert!(!label(at, 4, false), "the same cell");
        assert!(label(at + 8, 8, false), "another word");
        waited(at + 4);
        assert!(label(at, 8, true));
        assert!(label(at + 4, 8, false), "over two cells");
    }
}
