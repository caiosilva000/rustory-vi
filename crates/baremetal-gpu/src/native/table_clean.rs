//! Clean tables are valid only while preparing one submission. Plain title stores have no
//! notification; the next submission must read the records again, even with unchanged epochs.
//! Entries found clean are kept as ranges, so a table overlapping earlier ones reads only the rest.
use std::{cell::{Cell, RefCell}, collections::{BTreeMap, HashMap}};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dependencies {
    pub memory: u64,
    pub resources: u64,
    pub spans: u64,
}

type Table = (u64, usize, usize); // heap address, first entry, exclusive end

/// The entries of one heap found clean under one set of dependencies: disjoint, merged ranges
/// `start -> end`. A mark under other dependencies replaces them (older marks are only dropped).
#[derive(Default)]
struct Clean {
    dependencies: Option<Dependencies>,
    ranges: BTreeMap<usize, usize>,
}

#[derive(Default)]
pub(super) struct CleanTables {
    active: Cell<bool>,
    entries: RefCell<HashMap<u64, Clean>>,
    scratch: RefCell<Vec<(usize, usize)>>,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.entries.borrow_mut().clear();
    }
}

impl CleanTables {
    pub fn begin(&self, enabled: bool) -> Preparation<'_> {
        self.entries.borrow_mut().clear();
        self.active.set(enabled);
        Preparation(self)
    }

    #[cfg(test)]
    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        self.gaps(table, dependencies).is_empty()
    }

    /// The parts of `table` not known clean under `dependencies`, in order. Give the vector back
    /// to [`Self::recycle`] when done.
    pub fn gaps(&self, (heap, first, end): Table, dependencies: Dependencies) -> Vec<(usize, usize)> {
        let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
        gaps.clear();
        if first >= end {
            return gaps;
        }
        let entries = self.entries.borrow();
        let clean = entries.get(&heap).filter(|c| self.active.get() && c.dependencies == Some(dependencies));
        let Some(clean) = clean else {
            gaps.push((first, end));
            return gaps;
        };
        let mut from = first;
        // The range starting at or before `first` may reach into the table; then those after it.
        let before = clean.ranges.range(..=first).next_back().map(|(&a, &b)| (a, b));
        for (a, b) in before.into_iter().chain(clean.ranges.range(first + 1..end).map(|(&a, &b)| (a, b))) {
            if from >= end {
                break;
            }
            if a > from {
                gaps.push((from, a.min(end)));
            }
            from = from.max(b);
        }
        if from < end {
            gaps.push((from, end));
        }
        gaps
    }

    pub fn recycle(&self, gaps: Vec<(usize, usize)>) {
        *self.scratch.borrow_mut() = gaps;
    }

    pub fn mark(&self, (heap, first, end): Table, dependencies: Dependencies) {
        if !self.active.get() || first >= end {
            return;
        }
        let mut entries = self.entries.borrow_mut();
        let clean = entries.entry(heap).or_default();
        if clean.dependencies != Some(dependencies) {
            clean.ranges.clear();
            clean.dependencies = Some(dependencies);
        }
        let (mut a, mut b) = (first, end);
        // Merge every range that overlaps or touches [a, b).
        let touching: Vec<usize> = clean
            .ranges
            .range(..=b)
            .rev()
            .take_while(|&(_, &e)| e >= a)
            .map(|(&s, _)| s)
            .collect();
        for s in touching {
            let e = clean.ranges.remove(&s).expect("listed");
            a = a.min(s);
            b = b.max(e);
        }
        clean.ranges.insert(a, b);
    }

    pub fn invalidate(&self, heap: u64, first: usize, end: usize) {
        if !self.active.get() {
            return;
        }
        let mut entries = self.entries.borrow_mut();
        let Some(clean) = entries.get_mut(&heap) else { return };
        let hit: Vec<(usize, usize)> = clean
            .ranges
            .range(..end)
            .rev()
            .take_while(|&(_, &e)| e > first)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in hit {
            clean.ranges.remove(&s);
            if s < first {
                clean.ranges.insert(s, first);
            }
            if end < e {
                clean.ranges.insert(end, e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_dependencies_and_overlapping_writes() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let table = (100, 4, 16);
        clean.mark(table, deps);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true);
            clean.mark(table, deps);
            assert!(clean.contains(table, deps));
            assert!(!clean.contains((100, 4, 17), deps));
            assert!(!clean.contains((101, 4, 16), deps));
            for changed in [Dependencies { memory: 2, ..deps }, Dependencies { resources: 3, ..deps }, Dependencies { spans: 4, ..deps }] {
                assert!(!clean.contains(table, changed));
            }
            for range in [(100, 0, 4), (100, 16, 20), (101, 4, 16)] {
                clean.invalidate(range.0, range.1, range.2);
                assert!(clean.contains(table, deps));
            }
            for range in [(3, 5), (15, 17), (5, 6), (0, 20)] {
                clean.mark(table, deps);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn overlapping_tables_leave_only_the_unread_part() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let _scope = clean.begin(true);
        assert_eq!(clean.gaps((7, 10, 26), deps), [(10, 26)]);
        clean.mark((7, 10, 26), deps);
        assert_eq!(clean.gaps((7, 14, 30), deps), [(26, 30)]);
        assert_eq!(clean.gaps((7, 4, 12), deps), [(4, 10)]);
        assert_eq!(clean.gaps((7, 4, 40), deps), [(4, 10), (26, 40)]);
        assert!(clean.gaps((7, 12, 20), deps).is_empty());
        assert_eq!(clean.gaps((8, 12, 20), deps), [(12, 20)]);
        clean.mark((7, 30, 40), deps);
        clean.mark((7, 26, 30), deps);
        assert!(clean.gaps((7, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert_eq!(clean.gaps((7, 10, 40), deps), [(20, 22)]);
        assert!(clean.gaps((7, 10, 20), deps).is_empty() && clean.gaps((7, 22, 40), deps).is_empty());
        let other = Dependencies { spans: 4, ..deps };
        assert_eq!(clean.gaps((7, 10, 12), other), [(10, 12)]);
        clean.mark((7, 10, 12), other);
        assert_eq!(clean.gaps((7, 10, 40), deps), [(10, 40)], "marks under other dependencies replace the old");
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false);
        let deps = Dependencies { memory: 1, resources: 1, spans: 1 };
        clean.mark((1, 0, 16), deps);
        assert!(!clean.contains((1, 0, 16), deps));
    }
}
