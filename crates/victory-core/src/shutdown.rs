//! One-shot process shutdown callbacks so GPU work and residency sets are
//! drained before fatal exits, aborts, panics, or title faults.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

struct Registry {
    handlers: Mutex<Vec<fn()>>,
    ran: AtomicBool,
}

impl Registry {
    const fn new() -> Self {
        Self {
            handlers: Mutex::new(Vec::new()),
            ran: AtomicBool::new(false),
        }
    }

    fn register(&self, handler: fn()) {
        self.handlers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(handler);
    }

    fn run(&self) {
        if self.ran.swap(true, Ordering::AcqRel) {
            return;
        }
        let handlers: Vec<fn()> = self
            .handlers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for handler in handlers.into_iter().rev() {
            handler();
        }
    }
}

static REGISTRY: Registry = Registry::new();

/// Registers `handler` to run at most once on process shutdown or fatal fault.
pub fn register_shutdown(handler: fn()) {
    REGISTRY.register(handler);
}

/// Runs registered shutdown handlers once, in reverse registration order.
pub fn run_shutdown() {
    REGISTRY.run();
}

#[cfg(test)]
mod tests {
    use super::Registry;
    use std::sync::Mutex;

    #[test]
    fn shutdown_handlers_run_once_in_reverse_order() {
        static LOG: Mutex<Vec<u8>> = Mutex::new(Vec::new());
        fn first() {
            LOG.lock().unwrap().push(1);
        }
        fn second() {
            LOG.lock().unwrap().push(2);
        }

        let reg = Registry::new();
        reg.register(first);
        reg.register(second);
        reg.run();
        reg.run();

        assert_eq!(*LOG.lock().unwrap(), vec![2, 1]);
    }
}
