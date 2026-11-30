//! A set of half-open `u64` ranges, kept sorted and merged. Its storage is reused, so steady-state
//! use doesn't allocate.

#[derive(Clone, Debug, Default)]
pub struct RangeSet {
    r: Vec<(u64, u64)>,
}

impl RangeSet {
    pub fn with_capacity(n: usize) -> Self {
        RangeSet {
            r: Vec::with_capacity(n),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.r.is_empty()
    }

    pub fn len(&self) -> usize {
        self.r.len()
    }

    /// Total count of elements covered by all ranges in the set.
    pub fn span_sum(&self) -> u64 {
        self.r.iter().map(|&(s, e)| e - s).sum()
    }

    pub fn clear(&mut self) {
        self.r.clear();
    }

    /// Ascending.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (u64, u64)> + '_ {
        self.r.iter().copied()
    }

    pub fn first(&self) -> Option<(u64, u64)> {
        self.r.first().copied()
    }

    pub fn last(&self) -> Option<(u64, u64)> {
        self.r.last().copied()
    }

    pub fn contains(&self, v: u64) -> bool {
        let i = self.r.partition_point(|&(_, e)| e <= v);
        i < self.r.len() && self.r[i].0 <= v
    }

    /// Adds `[s, e)`. Returns whether any of it was new.
    pub fn insert(&mut self, s: u64, e: u64) -> bool {
        if s >= e {
            return false;
        }
        // The first range that ends at or after `s`: every range from it to the first that starts
        // after `e` touches [s, e) and merges with it.
        let i = self.r.partition_point(|&(_, re)| re < s);
        let mut j = i;
        while j < self.r.len() && self.r[j].0 <= e {
            j += 1;
        }
        if i == j {
            self.r.insert(i, (s, e));
            return true;
        }
        let (ns, ne) = (s.min(self.r[i].0), e.max(self.r[j - 1].1));
        // Stored ranges never touch, so two touched means [s, e) spans a gap; one touched is new
        // unless [s, e) is inside it.
        let (rs, re) = self.r[i];
        let new = i + 1 != j || s < rs || e > re;
        self.r[i] = (ns, ne);
        self.r.drain(i + 1..j);
        new
    }

    /// Removes everything below `v`.
    pub fn remove_below(&mut self, v: u64) {
        let i = self.r.partition_point(|&(_, e)| e <= v);
        self.r.drain(..i);
        if let Some(f) = self.r.first_mut() {
            f.0 = f.0.max(v);
        }
    }

    /// Drops the lowest ranges beyond `n`.
    pub fn keep_highest(&mut self, n: usize) {
        if self.r.len() > n {
            let k = self.r.len() - n;
            self.r.drain(..k);
        }
    }

    /// Removes and returns the lowest range, at most `max` long.
    pub fn pop_first(&mut self, max: u64) -> Option<(u64, u64)> {
        let (s, e) = *self.r.first()?;
        if e - s <= max {
            self.r.remove(0);
            Some((s, e))
        } else {
            self.r[0].0 = s + max;
            Some((s, s + max))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RangeSet;

    #[test]
    fn insert_merges() {
        let mut s = RangeSet::default();
        assert!(s.insert(10, 20));
        assert!(s.insert(30, 40));
        assert!(!s.insert(12, 18));
        assert!(s.insert(20, 30));
        assert_eq!(s.iter().collect::<Vec<_>>(), [(10, 40)]);
        assert!(s.insert(0, 5));
        assert!(s.insert(45, 50));
        assert!(s.insert(3, 47));
        assert_eq!(s.iter().collect::<Vec<_>>(), [(0, 50)]);
        assert!(s.contains(0) && s.contains(49) && !s.contains(50));
        s.remove_below(25);
        assert_eq!(s.first(), Some((25, 50)));
        assert_eq!(s.pop_first(10), Some((25, 35)));
        assert_eq!(s.pop_first(100), Some((35, 50)));
        assert!(s.is_empty());
    }

    #[test]
    fn matches_a_bitmap() {
        let mut rng = crate::crypto::tests::Rng(9);
        let mut s = RangeSet::default();
        let mut bits = [false; 300];
        for _ in 0..2000 {
            let a = rng.next() % 300;
            let b = (a + rng.next() % 20).min(300);
            let new = (a..b).any(|i| !bits[i as usize]);
            assert_eq!(s.insert(a, b), new);
            for i in a..b {
                bits[i as usize] = true;
            }
            for (i, &bit) in bits.iter().enumerate() {
                assert_eq!(s.contains(i as u64), bit);
            }
            for w in s.iter().collect::<Vec<_>>().windows(2) {
                assert!(w[0].1 < w[1].0, "merged and sorted");
            }
        }
    }
}
