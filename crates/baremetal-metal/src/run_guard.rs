//! Early stop for a title run sharing the GPU with the desktop.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use std::time::Duration;

const POLL_INTERVAL: Duration = Duration::from_millis(250);
const MAX_IN_FLIGHT_AGE: Duration = Duration::from_secs(4);
const RUNNING: u8 = 0;
const STOPPING: u8 = 1;
const TRIPPED: u8 = 2;

struct RunGuard {
    request: OnceLock<mpsc::Sender<()>>,
    state: AtomicU8,
}

impl RunGuard {
    const fn new() -> Self {
        Self { request: OnceLock::new(), state: AtomicU8::new(RUNNING) }
    }

    fn enable(
        &'static self,
        shutdown: fn(),
        oldest_flight: fn() -> Option<Duration>,
    ) -> std::io::Result<()> {
        let (request, watch) = mpsc::channel();
        std::thread::Builder::new().name("metal-run-guard".into()).spawn(move || {
            loop {
                match watch.recv_timeout(POLL_INTERVAL) {
                    Ok(()) => {
                        shutdown();
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if self.state.load(Ordering::Acquire) == RUNNING
                            && let Some(age) = oldest_flight().filter(|&age| age >= MAX_IN_FLIGHT_AGE)
                        {
                            self.trip(format_args!(
                                "oldest command buffer still pending after {:.1}s",
                                age.as_secs_f64()
                            ));
                        }
                    }
                }
            }
        })?;
        let _ = self.request.set(request);
        Ok(())
    }

    fn begin_shutdown(&self) {
        if self.request.get().is_some() {
            let _ = self.state.compare_exchange(RUNNING, STOPPING, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    fn trip(&self, reason: std::fmt::Arguments<'_>) {
        if let Some(request) = self.request.get()
            && self.state.compare_exchange(RUNNING, TRIPPED, Ordering::AcqRel, Ordering::Acquire).is_ok()
        {
            eprintln!("GPU guard: {reason}");
            let _ = request.send(());
        }
    }
}

static GUARD: RunGuard = RunGuard::new();

pub(crate) fn enable(shutdown: fn(), oldest_flight: fn() -> Option<Duration>) -> std::io::Result<()> {
    GUARD.enable(shutdown, oldest_flight)
}

pub(crate) fn stopping() -> bool {
    GUARD.state.load(Ordering::Acquire) != RUNNING
}

pub(crate) fn enabled() -> bool {
    GUARD.request.get().is_some()
}

pub(crate) fn begin_shutdown() {
    GUARD.begin_shutdown();
}

pub(crate) fn trip(reason: std::fmt::Arguments<'_>) {
    GUARD.trip(reason);
}

/// Keep one quarter of Metal's recommended working set available to the desktop and the driver.
fn memory_limit(recommended: u64) -> u64 {
    recommended - recommended / 4
}

pub(crate) fn check(dev: &ProtocolObject<dyn MTLDevice>, incoming: u64) -> Result<(), String> {
    if enabled() && !stopping() {
        let limit = memory_limit(dev.recommendedMaxWorkingSetSize());
        let allocated = (dev.currentAllocatedSize() as u64).saturating_add(incoming);
        if limit != 0 && allocated >= limit {
            trip(format_args!(
                "Metal allocation would reach {} MiB (limit {} MiB)",
                allocated >> 20,
                limit >> 20
            ));
        }
    }
    if stopping() { Err("Metal run is stopping".into()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_limit_leaves_room_below_the_working_set() {
        assert_eq!(memory_limit(0), 0);
        assert!(memory_limit(18186 << 20) < 14000 << 20);
        assert_eq!(memory_limit(16 << 30), 12 << 30);
    }

    #[test]
    fn first_guard_trip_stops_work_and_requests_shutdown_once() {
        let guard = RunGuard::new();
        let (sender, receiver) = mpsc::channel();
        guard.request.set(sender).unwrap();
        guard.trip(format_args!("synthetic Metal error"));
        guard.trip(format_args!("another synthetic error"));
        guard.begin_shutdown();
        assert_eq!(guard.state.load(Ordering::Acquire), TRIPPED);
        assert_eq!(receiver.try_recv(), Ok(()));
        assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty));
    }

    #[test]
    fn completion_errors_during_normal_shutdown_do_not_request_another_shutdown() {
        let guard = RunGuard::new();
        let (sender, receiver) = mpsc::channel();
        guard.request.set(sender).unwrap();
        guard.begin_shutdown();
        guard.trip(format_args!("synthetic late failure"));
        assert_eq!(guard.state.load(Ordering::Acquire), STOPPING);
        assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty));
    }

    #[test]
    fn watchdog_requests_shutdown_when_a_command_buffer_never_completes() {
        static GUARD: RunGuard = RunGuard::new();
        static SHUTDOWN: OnceLock<mpsc::Sender<()>> = OnceLock::new();
        let (sender, receiver) = mpsc::channel();
        SHUTDOWN.set(sender).unwrap();
        GUARD
            .enable(|| SHUTDOWN.get().unwrap().send(()).unwrap(), || Some(MAX_IN_FLIGHT_AGE))
            .unwrap();
        assert_eq!(receiver.recv_timeout(Duration::from_secs(2)), Ok(()));
        assert_eq!(GUARD.state.load(Ordering::Acquire), TRIPPED);
    }
}
