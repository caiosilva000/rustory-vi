//! Pool memory wired ahead of the GPU, by a helper thread nobody waits for.
//!
//! Metal wires a wrapped pool's pages when a command buffer first names it, and lets go when the
//! command buffers that name it are done (`wired` swung between about 4.5 and 12 GB in the
//! overnight runs). On a Mac with little free memory the first wiring of the 4.17 GB pool `0xa`
//! took the title's frame thread about 1.6 s (frames 256 to 320 ran at 13 fps against 20, in both
//! runs of 27 November: `docs/native-host.md`, "Sound gaps and the slow intro"), and every later
//! gap between two command buffers let the kernel compress those pages again. Here each big pool
//! is wired (`mlock`) from a helper thread as soon as the title creates it, a step at a time, so
//! the kernel's work happens while the title loads and stays done: Metal then finds the pages
//! wired, and nothing but the title's own `VirtualFree` takes them back.
//!
//! **Off by default (`VICTORY_PIN_POOLS=1` turns it on): an experiment.** `shortcut:` a guess that
//! the stall is the wiring and not the GPU's own first use of the buffer (not measured: the log
//! line this writes says how long wiring took, and the frame windows of the next run say whether
//! the stall went). And a side effect that is measured: `mlock` of untouched memory raises the
//! process footprint by all of it (1 GiB: +1,074 MB), where Metal's own wiring does not (the
//! footprint rose 0.2 GB at the wrap that wired 4.8 GB), and the footprint is what
//! `XMemGetWorkingSetStatistics` tells the title it uses. [`pinned_bytes`] is what the host
//! takes off that figure again. Pools of less than [`MIN_POOL`] are left to Metal, and no more
//! than half of the machine's memory is wired this way in all, so a Series X run on a small Mac
//! does not wire what it cannot spare.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::memory::{PoolInfo, PoolObserver, PoolTable};

/// Pools smaller than this are left to Metal: a thread is not worth them.
const MIN_POOL: usize = 64 << 20;
/// What one `mlock` call wires. A single call over 4 GB holds the kernel's map for as long as the
/// whole range takes; steps let the compressor keep up and the title's own page faults through.
const STEP: usize = 64 << 20;
/// Between two steps.
const PAUSE: Duration = Duration::from_millis(1);

/// Whether pools are wired ahead of the GPU (`VICTORY_PIN_POOLS=1`; off unless asked for).
pub fn enabled() -> bool {
    std::env::var("VICTORY_PIN_POOLS").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
}

/// Bytes wired by this module so far: they are in the process footprint without the title having
/// touched them, so the footprint the title is told leaves them out.
pub fn pinned_bytes() -> usize {
    pinner().wired()
}

#[derive(Default)]
struct State {
    /// Bytes wired by all pools together.
    total: usize,
    /// The pools being or done being wired, and what of each is.
    pools: HashMap<usize, usize>,
}

/// What the wiring of all pools shares: a budget, and which pools are still wanted.
pub struct Pinner {
    cap: usize,
    state: Mutex<State>,
}

/// How the wiring of one pool ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// All of it.
    Done,
    /// The pool was released.
    Released,
    /// The budget ran out.
    Capped,
    /// The kernel refused (the text is its reason).
    Failed(String),
}

impl Pinner {
    pub fn new(cap: usize) -> Pinner {
        Pinner {
            cap,
            state: Mutex::default(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Notes that pool `id` is to be wired; false if it already is.
    fn register(&self, id: usize) -> bool {
        self.lock().pools.insert(id, 0).is_none()
    }

    /// Takes `step` bytes of the budget for pool `id`: false if the pool was released or the
    /// budget has less than that.
    fn reserve(&self, id: usize, step: usize) -> bool {
        let State { total, pools } = &mut *self.lock();
        match pools.get_mut(&id) {
            Some(wired) if *total + step <= self.cap => {
                *wired += step;
                *total += step;
                true
            }
            _ => false,
        }
    }

    /// Gives back what [`Pinner::reserve`] took for a step that did not happen.
    fn refund(&self, id: usize, step: usize) {
        let State { total, pools } = &mut *self.lock();
        if let Some(wired) = pools.get_mut(&id) {
            *wired -= step;
            *total -= step;
        }
    }

    fn wanted(&self, id: usize) -> bool {
        self.lock().pools.contains_key(&id)
    }

    /// Pool `id` is gone (its mapping with it): its bytes are the budget's again.
    pub fn release(&self, id: usize) {
        let State { total, pools } = &mut *self.lock();
        if let Some(wired) = pools.remove(&id) {
            *total -= wired;
        }
    }

    /// Bytes wired by all pools.
    pub fn wired(&self) -> usize {
        self.lock().total
    }

    /// Wires `[base, base + len)` of pool `id`, `step` bytes and a `pause` at a time, until it is
    /// done, released, out of budget or refused. Returns the bytes wired and why it stopped.
    pub fn wire(
        &self,
        id: usize,
        base: usize,
        len: usize,
        step: usize,
        pause: Duration,
    ) -> (usize, Outcome) {
        self.wire_with(id, base, len, step, pause, victory_platform::mem::wire)
    }

    /// [`Pinner::wire`] with the call that wires a range given (the kernel refuses so seldom
    /// that a test cannot ask it to).
    fn wire_with(
        &self,
        id: usize,
        base: usize,
        len: usize,
        step: usize,
        pause: Duration,
        mut wire: impl FnMut(usize, usize) -> std::io::Result<()>,
    ) -> (usize, Outcome) {
        let mut wired = 0;
        while wired < len {
            let n = step.min(len - wired);
            if !self.reserve(id, n) {
                let why = if self.wanted(id) {
                    Outcome::Capped
                } else {
                    Outcome::Released
                };
                return (wired, why);
            }
            if let Err(e) = wire(base + wired, n) {
                self.refund(id, n);
                return (wired, Outcome::Failed(e.to_string()));
            }
            wired += n;
            if !pause.is_zero() {
                std::thread::sleep(pause);
            }
        }
        (wired, Outcome::Done)
    }

    /// Starts wiring `pool` on a thread of its own.
    pub fn start(&'static self, pool: &PoolInfo) {
        if !self.register(pool.id) {
            return;
        }
        let (id, base, len) = (pool.id, pool.base, pool.len);
        let spawned = std::thread::Builder::new()
            .name("victory-pin-pool".into())
            .spawn(move || {
                let started = Instant::now();
                let (wired, outcome) = self.wire(id, base, len, STEP, PAUSE);
                tracing::info!(
                    pool = format_args!("{id:#x}"),
                    len,
                    wired,
                    took_ms = started.elapsed().as_millis() as u64,
                    ?outcome,
                    frame = crate::frame::current(),
                    "pool wired ahead of the GPU"
                );
            });
        if spawned.is_err() {
            self.release(pool.id);
        }
    }
}

/// The wiring every pool of the process shares: up to half of the machine's memory.
fn pinner() -> &'static Pinner {
    static PINNER: OnceLock<Pinner> = OnceLock::new();
    PINNER.get_or_init(|| Pinner::new(victory_platform::mem::physical_memory() / 2))
}

/// The pool observer of the runtime: feeds the pool table, and wires each big pool at once.
pub struct Pinning {
    table: Arc<PoolTable>,
}

impl Pinning {
    pub fn new(table: Arc<PoolTable>) -> Pinning {
        Pinning { table }
    }
}

impl PoolObserver for Pinning {
    fn pool_created(&self, pool: &PoolInfo) {
        self.table.pool_created(pool);
        if pool.len >= MIN_POOL && enabled() {
            pinner().start(pool);
        }
    }

    fn pool_released(&self, pool: &PoolInfo) {
        pinner().release(pool.id);
        self.table.pool_released(pool);
    }

    fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
        self.table.mapped(at, len, pool, offset);
    }

    fn unmapped(&self, at: usize, len: usize) {
        self.table.unmapped(at, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_platform::mem::{PagePool, resident};

    fn pool(len: usize) -> (PagePool, usize) {
        let pool = PagePool::new(len).unwrap();
        let base = pool.base().unwrap() as usize;
        (pool, base)
    }

    #[test]
    fn a_pool_is_wired_in_steps_and_all_of_it_is_resident() {
        let (pool, base) = pool(8 << 20);
        let pinner = Pinner::new(1 << 30);
        assert!(pinner.register(1));
        assert_eq!(resident(base, pool.len()), 0);
        let (wired, outcome) = pinner.wire(1, base, pool.len(), 1 << 20, Duration::ZERO);
        assert_eq!((wired, outcome), (8 << 20, Outcome::Done));
        assert_eq!(resident(base, pool.len()), pool.len());
        assert_eq!(pinner.wired(), 8 << 20);
        // The pool going gives the budget back.
        pinner.release(1);
        assert_eq!(pinner.wired(), 0);
    }

    #[test]
    fn the_budget_is_all_pools_share_and_a_pool_over_it_stops_at_it() {
        let (a, a_base) = pool(8 << 20);
        let (b, b_base) = pool(8 << 20);
        let pinner = Pinner::new(12 << 20);
        pinner.register(1);
        pinner.register(2);
        assert_eq!(
            pinner.wire(1, a_base, a.len(), 1 << 20, Duration::ZERO),
            (8 << 20, Outcome::Done)
        );
        // 4 MiB of the budget are left for the second pool.
        assert_eq!(
            pinner.wire(2, b_base, b.len(), 1 << 20, Duration::ZERO),
            (4 << 20, Outcome::Capped)
        );
        assert_eq!(pinner.wired(), 12 << 20);
        assert_eq!(resident(b_base, b.len()), 4 << 20);
    }

    #[test]
    fn a_pool_released_while_it_is_wired_stops_and_gives_its_bytes_back() {
        let (pool, base) = pool(8 << 20);
        let pinner = Pinner::new(1 << 30);
        pinner.register(1);
        // Released before the first step: nothing is wired.
        pinner.release(1);
        assert_eq!(
            pinner.wire(1, base, pool.len(), 1 << 20, Duration::ZERO),
            (0, Outcome::Released)
        );
        assert_eq!(pinner.wired(), 0);
    }

    #[test]
    fn a_refused_step_gives_back_what_it_took_and_keeps_what_was_wired() {
        let pinner = Pinner::new(1 << 30);
        pinner.register(1);
        // The kernel takes the first two steps and refuses the third (wired memory is limited).
        let mut calls = 0;
        let (wired, outcome) = pinner.wire_with(1, 0x1_0000, 8 << 20, 1 << 20, Duration::ZERO, |_, _| {
            calls += 1;
            if calls <= 2 { Ok(()) } else { Err(std::io::Error::from_raw_os_error(35)) }
        });
        assert_eq!(wired, 2 << 20);
        assert!(matches!(outcome, Outcome::Failed(_)), "{outcome:?}");
        // Only the two steps that happened are charged to the budget.
        assert_eq!(pinner.wired(), 2 << 20);
        // The steps were taken in order, a step apart.
        let mut seen = Vec::new();
        let other = Pinner::new(1 << 30);
        other.register(2);
        other.wire_with(2, 0x1_0000, 3 << 20, 1 << 20, Duration::ZERO, |at, n| {
            seen.push((at, n));
            Ok(())
        });
        assert_eq!(
            seen,
            [(0x1_0000, 1 << 20), (0x1_0000 + (1 << 20), 1 << 20), (0x1_0000 + (2 << 20), 1 << 20)]
        );
    }

    #[test]
    fn a_pool_is_wired_once() {
        let pinner = Pinner::new(1 << 30);
        assert!(pinner.register(7));
        assert!(!pinner.register(7));
        pinner.release(7);
        assert!(pinner.register(7));
    }
}
