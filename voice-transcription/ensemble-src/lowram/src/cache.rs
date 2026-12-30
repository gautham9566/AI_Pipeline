//! Only the packs used by one group of recognizers must be resident.
//! Slots are borrowed until the parallel group completes. No background
//! loading or detached reference can keep an evicted pack alive.
use std::collections::VecDeque;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub peak: usize,
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
}

pub struct PackCache<T> {
    capacity: usize,
    slots: VecDeque<(usize, OnceLock<T>)>, // oldest first
    stats: Stats,
}

impl<T> PackCache<T> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            capacity,
            slots: VecDeque::with_capacity(capacity),
            stats: Stats::default(),
        }
    }

    /// Reserve all distinct keys for this group before starting any loads.
    /// A new key must not evict a key that will be used later in this same group.
    pub fn prepare(&mut self, keys: &[usize]) {
        debug_assert!(keys.len() <= self.capacity);
        for &key in keys {
            if let Some(i) = self.slots.iter().position(|(k, _)| *k == key) {
                let slot = self.slots.remove(i).unwrap();
                self.slots.push_back(slot);
                self.stats.hits += 1;
            } else {
                if self.slots.len() == self.capacity {
                    let cold = self
                        .slots
                        .iter()
                        .position(|(k, _)| !keys.contains(k))
                        .expect("group fits cache");
                    self.slots.remove(cold);
                    self.stats.evictions += 1;
                }
                self.slots.push_back((key, OnceLock::new()));
                self.stats.misses += 1;
            }
        }
        self.stats.peak = self.stats.peak.max(self.slots.len());
    }

    pub fn get_or_init(&self, key: usize, load: impl FnOnce() -> T) -> &T {
        self.slots
            .iter()
            .find(|(k, _)| *k == key)
            .expect("reserved pack")
            .1
            .get_or_init(load)
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn protect_hits_even_when_missing_key_is_first() {
        let mut cache = PackCache::new(3);
        cache.prepare(&[0, 1, 2]);
        for key in 0..3 {
            cache.get_or_init(key, || key);
        }
        cache.prepare(&[3, 0, 2]);
        assert_eq!(
            *cache.get_or_init(0, || panic!("lost the oldest required key")),
            0
        );
        assert_eq!(*cache.get_or_init(2, || panic!("lost a hit")), 2);
        cache.get_or_init(3, || 3);
        cache.prepare(&[0]);
        cache.prepare(&[4]);
        assert_eq!(
            cache.slots.iter().map(|x| x.0).collect::<Vec<_>>(),
            [2, 0, 4]
        );
        let s = cache.stats();
        assert_eq!((s.peak, s.hits, s.misses, s.evictions), (3, 3, 5, 2));
    }

    #[test]
    fn one_slot_drops_old_pack_before_replacement_and_shares_load() {
        let count = AtomicUsize::new(0);
        let mut cache = PackCache::new(1);
        for i in 0..5 {
            cache.prepare(&[i]);
            assert_eq!(count.load(Ordering::Relaxed), i);
            let load = || {
                cache.get_or_init(i, || {
                    count.fetch_add(1, Ordering::Relaxed);
                    std::sync::Arc::new(i)
                })
            };
            let (a, b) = rayon::join(load, load);
            assert!(std::sync::Arc::ptr_eq(a, b));
            let weak = std::sync::Arc::downgrade(a);
            cache.prepare(&[i + 1]);
            assert!(weak.upgrade().is_none());
        }
        assert_eq!(count.load(Ordering::Relaxed), 5);
        assert_eq!(cache.stats().peak, 1);
    }
}
