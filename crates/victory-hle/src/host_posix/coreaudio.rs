//! Where the mixer's frames go: an audio output behind a trait, with
//! CoreAudio (an AudioToolbox `AudioQueue`, called through a small FFI of
//! our own: no crate is added) and a silent one that keeps time when there is
//! no device.
//!
//! All [`CoreAudio`] streams of the same `(rate, channels)` (XAudio2, WASAPI
//! and Spatial Audio all open 48 kHz stereo float) share one hardware
//! `AudioQueue` and mix in userspace (`#336`). Re-activating a spatial or
//! WASAPI stream under world-load memory pressure attaches to the running
//! queue without calling `AudioQueueNewOutput` / `AudioQueueStart` again, so a
//! transient `'what'` (`2003329396`) from `coreaudiod` cannot strand the new
//! stream on [`Silent`] while the earlier queue keeps running.
//!
//! An [`Output`] asks for frames: the render function is called on the
//! device's thread with a buffer of interleaved 32-bit floats to fill, and
//! stops being called when the output is dropped.

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// Fills a buffer of interleaved float frames or handles an output failure.
pub type Render = Box<dyn FnMut(io::Result<&mut [f32]>) + Send>;

/// An open output: it plays until it is dropped.
pub trait Output: Send {}

/// Opens an output of `channels` at `rate` that pulls frames from `render`.
pub type Opener = fn(rate: u32, channels: u32, render: Render) -> io::Result<Box<dyn Output>>;

/// CoreAudio, or the silent clock if it cannot open.
pub fn open_default(rate: u32, channels: u32, render: Render) -> io::Result<Box<dyn Output>> {
    match CoreAudio::open(rate, channels, render) {
        Ok(output) => Ok(Box::new(output)),
        Err((e, render)) => {
            tracing::warn!(error = %e, "no audio device: sound is mixed and dropped");
            Ok(Box::new(Silent::open(rate, channels, render)))
        }
    }
}

fn quantum_frames(rate: u32) -> u32 {
    (rate / 100).max(1) // 10 ms
}

// AudioToolbox's AudioQueue.

type OSStatus = i32;
type AudioQueueRef = *mut c_void;

#[repr(C)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}

#[repr(C)]
struct AudioQueueBuffer {
    capacity: u32,
    data: *mut c_void,
    byte_size: u32,
    user_data: *mut c_void,
    packet_description_capacity: u32,
    packet_descriptions: *mut c_void,
    packet_description_count: u32,
}

type OutputCallback = extern "C" fn(*mut c_void, AudioQueueRef, *mut AudioQueueBuffer);

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioQueueNewOutput(
        format: *const AudioStreamBasicDescription,
        callback: OutputCallback,
        user: *mut c_void,
        run_loop: *mut c_void,
        run_loop_mode: *const c_void,
        flags: u32,
        queue: *mut AudioQueueRef,
    ) -> OSStatus;
    fn AudioQueueAllocateBuffer(
        queue: AudioQueueRef,
        bytes: u32,
        buffer: *mut *mut AudioQueueBuffer,
    ) -> OSStatus;
    fn AudioQueueEnqueueBuffer(
        queue: AudioQueueRef,
        buffer: *mut AudioQueueBuffer,
        packets: u32,
        descriptions: *const c_void,
    ) -> OSStatus;
    fn AudioQueueStart(queue: AudioQueueRef, start_time: *const c_void) -> OSStatus;
    fn AudioQueueStop(queue: AudioQueueRef, immediate: u8) -> OSStatus;
    fn AudioQueueDispose(queue: AudioQueueRef, immediate: u8) -> OSStatus;
}

/// `'lpcm'`, linear PCM; float, packed.
const FORMAT_LINEAR_PCM: u32 = 0x6C70_636D;
const FLAGS_FLOAT_PACKED: u32 = 1 | 8;
const BUFFERS: usize = 3;
/// How many times `AudioQueueStart` is tried, and how long between tries.
const RETRIES: usize = 3;
const START_RETRY_MS: u64 = 250;

/// AudioQueue entry points, injectable in tests so retry and failure paths run deterministically.
#[derive(Clone, Copy)]
struct QueueApi {
    new_output: unsafe extern "C" fn(
        *const AudioStreamBasicDescription,
        OutputCallback,
        *mut c_void,
        *mut c_void,
        *const c_void,
        u32,
        *mut AudioQueueRef,
    ) -> OSStatus,
    allocate_buffer:
        unsafe extern "C" fn(AudioQueueRef, u32, *mut *mut AudioQueueBuffer) -> OSStatus,
    enqueue_buffer:
        unsafe extern "C" fn(AudioQueueRef, *mut AudioQueueBuffer, u32, *const c_void) -> OSStatus,
    start: unsafe extern "C" fn(AudioQueueRef, *const c_void) -> OSStatus,
    stop: unsafe extern "C" fn(AudioQueueRef, u8) -> OSStatus,
    dispose: unsafe extern "C" fn(AudioQueueRef, u8) -> OSStatus,
    retry_delay: Duration,
}

const REAL_API: QueueApi = QueueApi {
    new_output: AudioQueueNewOutput,
    allocate_buffer: AudioQueueAllocateBuffer,
    enqueue_buffer: AudioQueueEnqueueBuffer,
    start: AudioQueueStart,
    stop: AudioQueueStop,
    dispose: AudioQueueDispose,
    retry_delay: Duration::from_millis(START_RETRY_MS),
};

struct SlotState {
    render: Option<Render>,
    closed: bool,
    in_call: Option<ThreadId>,
}

struct Slot {
    id: u64,
    state: Mutex<SlotState>,
    done: Condvar,
}

#[derive(Default)]
struct MixerSlots {
    next_id: u64,
    active: Vec<Arc<Slot>>,
}

struct MixerState {
    slots: Mutex<MixerSlots>,
    failed: AtomicBool,
}

/// Owned 1-to-1 by one `AudioQueueRef`: mutated only by its serial `refill` callback, then freed
/// after synchronous `AudioQueueDispose`.
struct QueueCtx {
    state: Arc<MixerState>,
    scratch: UnsafeCell<Vec<f32>>,
    snapshot: UnsafeCell<Vec<Arc<Slot>>>,
    bytes: u32,
    started: AtomicBool,
    closing: AtomicBool,
    enqueue:
        unsafe extern "C" fn(AudioQueueRef, *mut AudioQueueBuffer, u32, *const c_void) -> OSStatus,
    /// `VICTORY_TRACE_AUDIO=1`: how regularly the device asks for buffers. Mutated only by the
    /// serial callback.
    cadence: Option<UnsafeCell<Cadence>>,
}

struct MixerQueue {
    queue: AudioQueueRef,
    ctx: *mut QueueCtx,
    state: Arc<MixerState>,
    api: QueueApi,
}

// SAFETY: `AudioQueueRef` is thread-safe and `ctx` is touched only by the serial callback and
// by `Drop` after `AudioQueueDispose(..., 1)` has stopped all callbacks.
unsafe impl Send for MixerQueue {}
unsafe impl Sync for MixerQueue {}

impl Drop for MixerQueue {
    fn drop(&mut self) {
        // SAFETY: our queue and context; after synchronous dispose no callback runs.
        unsafe {
            (*self.ctx).closing.store(true, Ordering::Release);
            (self.api.stop)(self.queue, 1);
            (self.api.dispose)(self.queue, 1);
            drop(Box::from_raw(self.ctx));
        }
    }
}

/// How regularly the device asked for buffers, logged once a second by `VICTORY_TRACE_AUDIO=1`.
/// A buffer is 10 ms of sound and three are queued, so a callback that comes more than about
/// 20 ms after the one before can have let the device run dry, which the title's own counters
/// (the ring a callback pulls from) do not see.
struct Cadence {
    last: Option<Instant>,
    since: Instant,
    calls: u32,
    longest: Duration,
    late: u32,
}

/// A gap between two callbacks past this is counted as late (the rhythm is 10 to 12 ms).
const LATE: Duration = Duration::from_millis(15);

/// One second of [`Cadence`].
#[derive(Debug, PartialEq)]
struct CadenceReport {
    calls: u32,
    longest_ms: f64,
    late: u32,
}

impl Cadence {
    fn new(now: Instant) -> Cadence {
        Cadence {
            last: None,
            since: now,
            calls: 0,
            longest: Duration::ZERO,
            late: 0,
        }
    }

    /// Notes a callback at `now`; the second's numbers when a second is over.
    fn record(&mut self, now: Instant) -> Option<CadenceReport> {
        if let Some(last) = self.last {
            let gap = now.saturating_duration_since(last);
            self.longest = self.longest.max(gap);
            self.late += u32::from(gap > LATE);
        }
        self.last = Some(now);
        self.calls += 1;
        if now.saturating_duration_since(self.since) < Duration::from_secs(1) {
            return None;
        }
        let report = CadenceReport {
            calls: self.calls,
            longest_ms: self.longest.as_secs_f64() * 1000.0,
            late: self.late,
        };
        *self = Cadence { last: self.last, since: now, calls: 0, longest: Duration::ZERO, late: 0 };
        Some(report)
    }
}

// How the thread that runs the callbacks is scheduled. The queue's own thread is an ordinary one
// (QoS "default", not real-time: measured on this Mac), and the title's busy threads run at the
// top QoS class (`SetThreadPriority`, `system.rs`), so a callback can wait behind them for longer
// than the 20 ms the queued buffers last. A device's own IO thread is real-time for that reason.

#[repr(C)]
struct TimeConstraint {
    period: u32,
    computation: u32,
    constraint: u32,
    preemptible: i32,
}

#[repr(C)]
struct TimebaseInfo {
    numer: u32,
    denom: u32,
}

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    fn mach_thread_self() -> u32;
    fn mach_timebase_info(info: *mut TimebaseInfo) -> i32;
    fn thread_policy_set(thread: u32, flavor: u32, policy: *const c_void, count: u32) -> i32;
}

const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
const THREAD_TIME_CONSTRAINT_POLICY: u32 = 2;

/// What [`raise_current_thread`] got from the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Priority {
    /// Left alone (`VICTORY_AUDIO_REALTIME=0`).
    Unchanged,
    /// The top QoS class. The real-time band was refused, or the call was answered and the
    /// policy did not show afterwards: that is what the queue's own thread does here (a thread
    /// the system manages), so there only the QoS class holds.
    Qos,
    /// Real-time: 10 ms period, up to 2 ms of work, done within 8 ms.
    RealTime,
}

/// Puts the calling thread in the top QoS class and the real-time band, unless
/// `VICTORY_AUDIO_REALTIME=0`. The callback does a few microseconds of work a period, far inside
/// what a real-time thread may use.
fn raise_current_thread() -> Priority {
    if std::env::var("VICTORY_AUDIO_REALTIME").is_ok_and(|v| v.trim() == "0") {
        return Priority::Unchanged;
    }
    let mut timebase = TimebaseInfo { numer: 0, denom: 0 };
    // SAFETY: plain calls about the calling thread, into locals of the right size.
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if mach_timebase_info(&mut timebase) != 0 || timebase.numer == 0 {
            return Priority::Qos;
        }
        // Mach time units in a millisecond.
        let ms = |n: u64| (n * 1_000_000 * u64::from(timebase.denom) / u64::from(timebase.numer)) as u32;
        let policy = TimeConstraint {
            period: ms(10),
            computation: ms(2),
            constraint: ms(8),
            preemptible: 1,
        };
        let status = thread_policy_set(
            mach_thread_self(),
            THREAD_TIME_CONSTRAINT_POLICY,
            (&raw const policy).cast(),
            4,
        );
        if status == 0 && is_real_time() { Priority::RealTime } else { Priority::Qos }
    }
}

/// Whether the calling thread has a real-time (time-constraint) policy of its own.
fn is_real_time() -> bool {
    unsafe extern "C" {
        fn thread_policy_get(
            thread: u32,
            flavor: u32,
            policy: *mut c_void,
            count: *mut u32,
            default: *mut i32,
        ) -> i32;
    }
    let mut policy = [0u32; 4];
    let (mut count, mut default) = (4u32, 0i32);
    // SAFETY: a query about the calling thread into four words.
    let status = unsafe {
        thread_policy_get(
            mach_thread_self(),
            THREAD_TIME_CONSTRAINT_POLICY,
            policy.as_mut_ptr().cast(),
            &mut count,
            &mut default,
        )
    };
    status == 0 && default == 0
}

thread_local! {
    /// Whether this thread has been through [`raise_current_thread`].
    static RAISED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// The default output device, as the CoreAudio HAL describes it.

#[repr(C)]
struct PropertyAddress {
    selector: u32,
    scope: u32,
    element: u32,
}

#[link(name = "CoreAudio", kind = "framework")]
unsafe extern "C" {
    fn AudioObjectGetPropertyData(
        object: u32,
        address: *const PropertyAddress,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
        data: *mut c_void,
    ) -> OSStatus;
}

/// A HAL four-character code (`'glob'`).
const fn four(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// One plain-data property of a HAL object.
fn property<T: Copy + Default>(object: u32, selector: u32, scope: u32) -> Option<T> {
    let address = PropertyAddress { selector, scope, element: 0 };
    let mut value = T::default();
    let mut size = size_of::<T>() as u32;
    // SAFETY: a valid address and room for `size` bytes; the HAL says how many it wrote.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object,
            &address,
            0,
            std::ptr::null(),
            &mut size,
            (&raw mut value).cast(),
        )
    };
    (status == 0 && size as usize == size_of::<T>()).then_some(value)
}

/// What a device's transport is called in a log.
fn transport_name(code: u32) -> &'static str {
    match &code.to_be_bytes() {
        b"bltn" => "built-in",
        b"blue" => "bluetooth",
        b"blea" => "bluetooth-le",
        b"usb " => "usb",
        b"hdmi" => "hdmi",
        b"dprt" => "displayport",
        b"airp" => "airplay",
        b"virt" => "virtual",
        b"aggr" => "aggregate",
        b"thun" => "thunderbolt",
        _ => "other",
    }
}

/// The default output device in a line: its transport, the rate it runs at, and how much it
/// buffers (its IO cycle, in frames at that rate, and the device's own latency and safety offset).
fn default_output_device() -> Option<String> {
    const SYSTEM: u32 = 1;
    let global = four(b"glob");
    let output = four(b"outp");
    let device: u32 = property(SYSTEM, four(b"dOut"), global).filter(|&d| d != 0)?;
    let transport: u32 = property(device, four(b"tran"), global).unwrap_or(0);
    let rate: f64 = property(device, four(b"nsrt"), global).unwrap_or(0.0);
    let cycle: u32 = property(device, four(b"fsiz"), global).unwrap_or(0);
    let latency: u32 = property(device, four(b"ltnc"), output).unwrap_or(0);
    let safety: u32 = property(device, four(b"saft"), output).unwrap_or(0);
    Some(format!(
        "{} at {rate:.0} Hz, IO cycle {cycle} frames, latency {latency} frames, safety offset {safety} frames",
        transport_name(transport)
    ))
}

struct Hub {
    api: QueueApi,
    queues: Mutex<BTreeMap<(u32, u32), Arc<MixerQueue>>>,
}

static DEFAULT_HUB: LazyLock<Hub> = LazyLock::new(|| Hub::new(REAL_API));

fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

extern "C" fn refill(user: *mut c_void, queue: AudioQueueRef, buffer: *mut AudioQueueBuffer) {
    // SAFETY: `user` is our `QueueCtx`, alive until the queue is disposed;
    // `buffer` is one of ours, and AudioToolbox serialises callbacks per queue.
    unsafe {
        let ctx = &*user.cast::<QueueCtx>();
        if ctx.closing.load(Ordering::Acquire) {
            return;
        }
        // The first callback on a thread raises its priority (see `raise_current_thread`).
        if !RAISED.with(|raised| raised.replace(true)) {
            let priority = raise_current_thread();
            tracing::info!(?priority, "CoreAudio: output callback thread priority");
        }
        if let Some(cadence) = &ctx.cadence
            && let Some(report) = (*cadence.get()).record(Instant::now())
        {
            tracing::info!(
                callbacks = report.calls,
                longest_gap_ms = report.longest_ms,
                late = report.late,
                "CoreAudio: output callbacks in the last second (a gap over 15 ms may have let the device run dry)"
            );
        }
        let started = ctx.started.load(Ordering::Acquire);
        let buffer = &mut *buffer;
        let sample_count = ctx.bytes as usize / size_of::<f32>();
        let samples = std::slice::from_raw_parts_mut(buffer.data.cast::<f32>(), sample_count);
        samples.fill(0.0);

        let snap = &mut *ctx.snapshot.get();
        snap.clear();
        if started {
            let slots = lock_unpoisoned(&ctx.state.slots);
            snap.extend(slots.active.iter().cloned());
        }

        let tid = std::thread::current().id();
        let scratch = &mut *ctx.scratch.get();
        for slot in snap.iter() {
            let mut render = {
                let mut st = lock_unpoisoned(&slot.state);
                if st.closed {
                    continue;
                }
                let Some(r) = st.render.take() else {
                    continue;
                };
                st.in_call = Some(tid);
                r
            };
            scratch[..sample_count].fill(0.0);
            render(Ok(&mut scratch[..sample_count]));
            for (dst, &src) in samples.iter_mut().zip(&scratch[..sample_count]) {
                *dst += src;
            }
            let drop_after = {
                let mut st = lock_unpoisoned(&slot.state);
                st.in_call = None;
                let discard = if st.closed {
                    Some(render)
                } else {
                    st.render = Some(render);
                    None
                };
                slot.done.notify_all();
                discard
            };
            drop(drop_after);
        }

        buffer.byte_size = ctx.bytes;
        let status = (ctx.enqueue)(queue, buffer, 0, std::ptr::null());
        // shortcut: runtime output failure is detected on enqueue, monitor queue state if a device can stop without another refill.
        if status != 0 && started && !ctx.closing.swap(true, Ordering::AcqRel) {
            ctx.state.failed.store(true, Ordering::Release);
            for slot in snap.iter() {
                let mut render = {
                    let mut st = lock_unpoisoned(&slot.state);
                    if st.closed {
                        continue;
                    }
                    let Some(r) = st.render.take() else {
                        continue;
                    };
                    st.in_call = Some(tid);
                    r
                };
                render(Err(io::Error::other(format!(
                    "AudioQueueEnqueueBuffer failed with OSStatus {status}"
                ))));
                let drop_after = {
                    let mut st = lock_unpoisoned(&slot.state);
                    st.in_call = None;
                    let discard = if st.closed {
                        Some(render)
                    } else {
                        st.render = Some(render);
                        None
                    };
                    slot.done.notify_all();
                    discard
                };
                drop(drop_after);
            }
        }
        snap.clear();
    }
}

impl MixerQueue {
    fn open_once(
        api: QueueApi,
        format: &AudioStreamBasicDescription,
        bytes: u32,
        state: Arc<MixerState>,
    ) -> Result<MixerQueue, (&'static str, OSStatus)> {
        let sample_count = bytes as usize / size_of::<f32>();
        let ctx = Box::into_raw(Box::new(QueueCtx {
            state: state.clone(),
            scratch: UnsafeCell::new(vec![0.0; sample_count]),
            snapshot: UnsafeCell::new(Vec::with_capacity(8)),
            bytes,
            started: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            enqueue: api.enqueue_buffer,
            cadence: std::env::var_os("VICTORY_TRACE_AUDIO")
                .map(|_| UnsafeCell::new(Cadence::new(Instant::now()))),
        }));
        let mut queue: AudioQueueRef = std::ptr::null_mut();
        // SAFETY: a valid format, our callback and its 1-to-1 `QueueCtx`.
        let status = unsafe {
            (api.new_output)(
                format,
                refill,
                ctx.cast(),
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                &mut queue,
            )
        };
        let cleanup = |queue: AudioQueueRef| {
            // SAFETY: `ctx` belongs to this attempt alone; dispose stops callbacks before free.
            unsafe {
                (*ctx).closing.store(true, Ordering::Release);
                if !queue.is_null() {
                    (api.dispose)(queue, 1);
                }
                drop(Box::from_raw(ctx));
            }
        };
        if status != 0 {
            cleanup(std::ptr::null_mut());
            return Err(("AudioQueueNewOutput", status));
        }
        for _ in 0..BUFFERS {
            let mut buffer: *mut AudioQueueBuffer = std::ptr::null_mut();
            // SAFETY: the queue just made.
            let status = unsafe { (api.allocate_buffer)(queue, bytes, &mut buffer) };
            if status != 0 {
                cleanup(queue);
                return Err(("AudioQueueAllocateBuffer", status));
            }
            // Prime with silence. Title callbacks begin once `started` is set.
            let status = unsafe {
                (*buffer).data.cast::<u8>().write_bytes(0, bytes as usize);
                (*buffer).byte_size = bytes;
                (api.enqueue_buffer)(queue, buffer, 0, std::ptr::null())
            };
            if status != 0 {
                cleanup(queue);
                return Err(("AudioQueueEnqueueBuffer", status));
            }
        }
        // SAFETY: the queue just primed.
        let status = unsafe { (api.start)(queue, std::ptr::null()) };
        if status != 0 {
            cleanup(queue);
            return Err(("AudioQueueStart", status));
        }
        // SAFETY: `ctx` stays alive until `MixerQueue::drop` disposes `queue`.
        unsafe { (*ctx).started.store(true, Ordering::Release) };
        Ok(MixerQueue {
            queue,
            ctx,
            state,
            api,
        })
    }

    fn open(api: QueueApi, rate: u32, channels: u32) -> io::Result<Arc<MixerQueue>> {
        if rate == 0 || channels == 0 {
            return Err(io::Error::other(format!(
                "invalid CoreAudio stream format: {rate} Hz, {channels} channels"
            )));
        }
        let bytes = quantum_frames(rate) * channels * 4;
        let format = AudioStreamBasicDescription {
            sample_rate: f64::from(rate),
            format_id: FORMAT_LINEAR_PCM,
            format_flags: FLAGS_FLOAT_PACKED,
            bytes_per_packet: channels * 4,
            frames_per_packet: 1,
            bytes_per_frame: channels * 4,
            channels_per_frame: channels,
            bits_per_channel: 32,
            reserved: 0,
        };
        let state = Arc::new(MixerState {
            slots: Mutex::new(MixerSlots::default()),
            failed: AtomicBool::new(false),
        });
        // What the title's sound goes out through decides a lot about how it behaves (a Bluetooth
        // speaker runs at 44.1 kHz with a long delay and glitches when the Mac is busy), so a log
        // that reaches a report should say.
        if let Some(device) = default_output_device() {
            tracing::info!(%device, "CoreAudio: default output device");
        }
        // `AudioQueueStart` can fail transiently with OSStatus 'what' (0x77686174, #140 / #336)
        // when the output HAL is reconfiguring. Dispose the failed queue handle and open a fresh
        // one on each retry instead of calling `AudioQueueStart` again on the broken handle.
        let mut last = ("AudioQueueStart", 0);
        for attempt in 0..RETRIES {
            match Self::open_once(api, &format, bytes, state.clone()) {
                Ok(q) => return Ok(Arc::new(q)),
                Err((what, status)) => {
                    last = (what, status);
                    if what != "AudioQueueStart" || attempt + 1 == RETRIES {
                        break;
                    }
                    tracing::warn!(
                        attempt,
                        status,
                        "AudioQueueStart failed; disposing queue and retrying"
                    );
                    if !api.retry_delay.is_zero() {
                        std::thread::sleep(api.retry_delay);
                    }
                }
            }
        }
        Err(io::Error::other(format!(
            "{} failed with OSStatus {}",
            last.0, last.1
        )))
    }

    fn attach(self: &Arc<Self>, render: Render) -> CoreAudio {
        let mut slots = lock_unpoisoned(&self.state.slots);
        let id = slots.next_id;
        slots.next_id += 1;
        let slot = Arc::new(Slot {
            id,
            state: Mutex::new(SlotState {
                render: Some(render),
                closed: false,
                in_call: None,
            }),
            done: Condvar::new(),
        });
        slots.active.push(slot.clone());
        drop(slots);
        CoreAudio {
            queue: self.clone(),
            slot,
        }
    }
}

impl Hub {
    const fn new(api: QueueApi) -> Self {
        Self {
            api,
            queues: Mutex::new(BTreeMap::new()),
        }
    }

    fn open(&self, rate: u32, channels: u32, render: Render) -> Result<CoreAudio, (io::Error, Render)> {
        let key = (rate, channels);
        if let Some(existing) = lock_unpoisoned(&self.queues)
            .get(&key)
            .filter(|q| !q.state.failed.load(Ordering::Acquire))
            .cloned()
        {
            return Ok(existing.attach(render));
        }
        let created = match MixerQueue::open(self.api, rate, channels) {
            Ok(q) => q,
            Err(e) => return Err((e, render)),
        };
        let mut queues = lock_unpoisoned(&self.queues);
        let queue = match queues
            .get(&key)
            .filter(|q| !q.state.failed.load(Ordering::Acquire))
            .cloned()
        {
            Some(winner) => winner,
            None => {
                queues.insert(key, created.clone());
                created
            }
        };
        drop(queues);
        Ok(queue.attach(render))
    }
}

pub struct CoreAudio {
    queue: Arc<MixerQueue>,
    slot: Arc<Slot>,
}

impl Output for CoreAudio {}

impl CoreAudio {
    fn open(rate: u32, channels: u32, render: Render) -> Result<CoreAudio, (io::Error, Render)> {
        DEFAULT_HUB.open(rate, channels, render)
    }
}

impl Drop for CoreAudio {
    fn drop(&mut self) {
        lock_unpoisoned(&self.queue.state.slots)
            .active
            .retain(|s| s.id != self.slot.id);
        let me = std::thread::current().id();
        let dropped = {
            let mut st = lock_unpoisoned(&self.slot.state);
            st.closed = true;
            let r = st.render.take();
            while st.in_call.is_some_and(|tid| tid != me) {
                st = self.slot.done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            r
        };
        drop(dropped);
    }
}

/// No device: frames are pulled at the pace of the clock and dropped, so the
/// title's voices still advance and its callbacks still come.
pub struct Silent {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Output for Silent {}

impl Silent {
    pub fn open(rate: u32, channels: u32, mut render: Render) -> Silent {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let chunk = quantum_frames(rate) as usize;
        let period = Duration::from_secs_f64(chunk as f64 / f64::from(rate));
        let thread = std::thread::spawn(move || {
            let mut buffer = vec![0.0f32; chunk * channels as usize];
            let mut next = Instant::now();
            while !flag.load(Ordering::Acquire) {
                render(Ok(&mut buffer));
                next += period;
                std::thread::sleep(next.saturating_duration_since(Instant::now()));
            }
        });
        Silent {
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for Silent {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn a_late_callback_is_counted_and_a_regular_one_is_not() {
        let t0 = Instant::now();
        let mut cadence = Cadence::new(t0);
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        // A second of callbacks every 10 ms, and one 12 ms apart: none is late.
        let mut report = None;
        for i in 0..=100 {
            let ms = if i < 50 { i * 10 } else { i * 10 + 2 };
            report = cadence.record(at(ms)).or(report);
        }
        let report = report.expect("a second has passed");
        assert_eq!(report.late, 0);
        assert_eq!(report.longest_ms, 12.0);
        assert!((100..=101).contains(&report.calls), "{}", report.calls);
        // The next second has one callback 40 ms after the one before, and the three that follow
        // it come at once, as a device that was starved asks to be refilled.
        let mut report = None;
        let mut ms = 1002;
        for i in 0..100 {
            ms += match i {
                30 => 40,
                31..=33 => 0,
                _ => 10,
            };
            report = cadence.record(at(ms)).or(report);
        }
        let report = report.expect("another second has passed");
        assert_eq!(report.late, 1);
        assert_eq!(report.longest_ms, 40.0);
        assert_eq!(report.calls, 100);
    }

    #[test]
    fn the_callback_thread_is_made_real_time_and_other_threads_are_not() {
        let (before, priority, after) = std::thread::spawn(|| {
            let before = is_real_time();
            (before, raise_current_thread(), is_real_time())
        })
        .join()
        .unwrap();
        assert!(!before, "an ordinary thread is not real-time");
        assert_eq!(priority, Priority::RealTime);
        assert!(after);
        // The thread that ran the test was not touched.
        assert!(!is_real_time());
    }

    #[test]
    fn the_transports_have_names_and_the_device_describes_itself() {
        assert_eq!(transport_name(four(b"blue")), "bluetooth");
        assert_eq!(transport_name(four(b"bltn")), "built-in");
        assert_eq!(transport_name(four(b"usb ")), "usb");
        assert_eq!(transport_name(0), "other");
        // A Mac without an output device (CI) says nothing; any other says the rate it runs at.
        match default_output_device() {
            Some(line) => {
                eprintln!("default output device: {line}");
                assert!(line.contains(" Hz, IO cycle "), "{line}");
            }
            None => eprintln!("no default output device here"),
        }
    }

    /// How the default output device pulls from the queue: the rhythm and size of its bursts of
    /// callbacks (a callback means one buffer was played), and how the thread that runs them is
    /// scheduled once the host has raised it. Silent; opens the device for four seconds. Run by
    /// hand: `cargo test --target x86_64-apple-darwin -p victory-hle --lib -- --ignored
    /// --nocapture how_the_default_device_pulls`. On the 27 November Mac (a Bluetooth speaker at
    /// 44.1 kHz) the device asked for a buffer every 11.6 ms, never more than 11.8 ms apart, and
    /// the callback thread was an ordinary one (QoS default, not real-time) before the raise.
    #[test]
    #[ignore = "opens the default output for four seconds, silently, and prints how it pulls"]
    fn how_the_default_device_pulls() {
        use std::sync::Mutex;
        #[repr(C)]
        #[derive(Default)]
        struct TimeConstraint {
            period: u32,
            computation: u32,
            constraint: u32,
            preemptible: i32,
        }
        unsafe extern "C" {
            fn pthread_self() -> *mut c_void;
            fn pthread_get_qos_class_np(t: *mut c_void, qos: *mut u32, rel: *mut i32) -> i32;
            fn mach_thread_self() -> u32;
            fn thread_policy_get(t: u32, flavor: u32, policy: *mut c_void, count: *mut u32, default: *mut i32) -> i32;
        }
        let times = Arc::new(Mutex::new(Vec::<Instant>::new()));
        let log = times.clone();
        let described = Arc::new(AtomicBool::new(false));
        let render: Render = Box::new(move |out| {
            if let Ok(out) = out {
                out.fill(0.0);
            }
            if !described.swap(true, Ordering::Relaxed) {
                let (mut qos, mut rel, mut default) = (0u32, 0i32, 0i32);
                let mut rt = TimeConstraint::default();
                let mut count = 4u32;
                // SAFETY: plain queries about the calling thread, into locals of the right size.
                let (q, p) = unsafe {
                    (
                        pthread_get_qos_class_np(pthread_self(), &mut qos, &mut rel),
                        thread_policy_get(mach_thread_self(), 2, (&raw mut rt).cast(), &mut count, &mut default),
                    )
                };
                // Asking again from the callback thread says why the raise did not hold.
                let mut timebase = TimebaseInfo { numer: 0, denom: 0 };
                // SAFETY: as above.
                let again = unsafe {
                    mach_timebase_info(&mut timebase);
                    let ms = |n: u64| (n * 1_000_000 * u64::from(timebase.denom) / u64::from(timebase.numer)) as u32;
                    let policy = TimeConstraint { period: ms(10), computation: ms(2), constraint: ms(8), preemptible: 1 };
                    thread_policy_set(mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY, (&raw const policy).cast(), 4)
                };
                eprintln!(
                    "callback thread: qos {qos:#x} (status {q}); time-constraint policy: {} (status {p}, period {} computation {} constraint {}); asking again returns {again}",
                    if default == 0 { "SET (real-time)" } else { "default (not real-time)" },
                    rt.period, rt.computation, rt.constraint
                );
            }
            log.lock().unwrap().push(Instant::now());
        });
        let Ok(device) = CoreAudio::open(48_000, 2, render) else {
            eprintln!("no CoreAudio output here");
            return;
        };
        std::thread::sleep(Duration::from_secs(4));
        drop(device);
        let all = times.lock().unwrap().clone();
        // The first callbacks are the queue asking for its priming buffers.
        let t: Vec<Instant> = all.iter().copied().skip(all.len().min(20)).collect();
        let ms = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1000.0;
        let gaps: Vec<f64> = t.windows(2).map(|w| ms(w[0], w[1])).collect();
        let mut sizes = vec![1usize];
        let mut starts = vec![t[0]];
        for (i, &g) in gaps.iter().enumerate() {
            if g < 2.0 {
                *sizes.last_mut().unwrap() += 1;
            } else {
                sizes.push(1);
                starts.push(t[i + 1]);
            }
        }
        let periods: Vec<f64> = starts.windows(2).map(|w| ms(w[0], w[1])).collect();
        let median = |v: &[f64]| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let mut sorted = sizes.clone();
        sorted.sort_unstable();
        eprintln!(
            "callbacks {} in {:.2} s; bursts {} of {}..{} callbacks (median {}); \
             a burst every {:.1} ms (longest {:.1} ms); longest gap between callbacks {:.1} ms",
            t.len(),
            ms(t[0], *t.last().unwrap()) / 1000.0,
            sizes.len(),
            sorted[0],
            sorted[sorted.len() - 1],
            sorted[sorted.len() / 2],
            median(&periods),
            periods.iter().copied().fold(0.0, f64::max),
            gaps.iter().copied().fold(0.0, f64::max),
        );
    }

    #[test]
    fn the_device_opens_pulls_frames_and_closes() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let count = pulled.clone();
        let render: Render = Box::new(move |out| {
            let out = out.unwrap();
            // A 440 Hz tone, as a title's mixer would give it.
            for (i, frame) in out.chunks_exact_mut(2).enumerate() {
                let x = (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.01;
                frame.fill(x);
            }
            count.fetch_add(out.len() / 2, Ordering::Relaxed);
        });
        match CoreAudio::open(48_000, 2, render) {
            Ok(device) => {
                std::thread::sleep(Duration::from_millis(200));
                assert!(pulled.load(Ordering::Relaxed) >= 480);
                drop(device);
                let after = pulled.load(Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(100));
                // Closed: nothing pulls any more.
                assert_eq!(pulled.load(Ordering::Relaxed), after);
            }
            // A machine with no output device (CI) says so; the silent
            // clock takes over, and that is tested next.
            Err((e, _)) => eprintln!("no CoreAudio output here: {e}"),
        }
    }

    #[test]
    fn the_silent_output_keeps_time() {
        let pulled = Arc::new(AtomicUsize::new(0));
        let count = pulled.clone();
        let silent = Silent::open(
            48_000,
            2,
            Box::new(move |out| {
                count.fetch_add(out.unwrap().len() / 2, Ordering::Relaxed);
            }),
        );
        std::thread::sleep(Duration::from_millis(300));
        drop(silent);
        let frames = pulled.load(Ordering::Relaxed);
        // About 14,400 frames in 300 ms.
        assert!((7_000..30_000).contains(&frames), "pulled {frames} frames");
    }

    /// Mock AudioQueue state so multi-stream mixing, 32 spatial stream re-activations,
    /// `'what'` (`0x77686174`) start retries, runtime enqueue errors, and re-entrant drops
    /// are tested deterministically even on headless runners with no audio hardware.
    struct MockDriver {
        next_handle: usize,
        new_calls: usize,
        start_calls: usize,
        stop_calls: usize,
        dispose_calls: Vec<usize>,
        fail_starts_left: usize,
        enqueue_fail_status: OSStatus,
        active_queue: usize,
        active_cb: Option<(OutputCallback, *mut c_void)>,
        buffers: Vec<(*mut AudioQueueBuffer, Vec<u8>)>,
    }

    // SAFETY: test-only mock guarded by `MOCK`'s `Mutex`.
    unsafe impl Send for MockDriver {}

    static MOCK: Mutex<MockDriver> = Mutex::new(MockDriver {
        next_handle: 0x1000,
        new_calls: 0,
        start_calls: 0,
        stop_calls: 0,
        dispose_calls: Vec::new(),
        fail_starts_left: 0,
        enqueue_fail_status: 0,
        active_queue: 0,
        active_cb: None,
        buffers: Vec::new(),
    });
    static MOCK_TEST_LOCK: Mutex<()> = Mutex::new(());

    impl MockDriver {
        fn reset(&mut self) {
            for (hdr, _) in self.buffers.drain(..) {
                // SAFETY: allocated by `mock_alloc_buf`.
                unsafe { drop(Box::from_raw(hdr)) };
            }
            self.next_handle = 0x1000;
            self.new_calls = 0;
            self.start_calls = 0;
            self.stop_calls = 0;
            self.dispose_calls.clear();
            self.fail_starts_left = 0;
            self.enqueue_fail_status = 0;
            self.active_queue = 0;
            self.active_cb = None;
        }
    }

    unsafe extern "C" fn mock_new(
        _format: *const AudioStreamBasicDescription,
        callback: OutputCallback,
        user: *mut c_void,
        _run_loop: *mut c_void,
        _mode: *const c_void,
        _flags: u32,
        out: *mut AudioQueueRef,
    ) -> OSStatus {
        let mut m = lock_unpoisoned(&MOCK);
        m.next_handle += 1;
        let q = m.next_handle;
        m.new_calls += 1;
        m.active_queue = q;
        m.active_cb = Some((callback, user));
        // SAFETY: caller's out pointer.
        unsafe { out.write(q as AudioQueueRef) };
        0
    }

    unsafe extern "C" fn mock_alloc_buf(
        _queue: AudioQueueRef,
        bytes: u32,
        out: *mut *mut AudioQueueBuffer,
    ) -> OSStatus {
        let mut m = lock_unpoisoned(&MOCK);
        let mut backing = vec![0u8; bytes as usize];
        let hdr = Box::into_raw(Box::new(AudioQueueBuffer {
            capacity: bytes,
            data: backing.as_mut_ptr().cast(),
            byte_size: 0,
            user_data: std::ptr::null_mut(),
            packet_description_capacity: 0,
            packet_descriptions: std::ptr::null_mut(),
            packet_description_count: 0,
        }));
        m.buffers.push((hdr, backing));
        // SAFETY: caller's out pointer.
        unsafe { out.write(hdr) };
        0
    }

    unsafe extern "C" fn mock_enqueue(
        _queue: AudioQueueRef,
        _buffer: *mut AudioQueueBuffer,
        _packets: u32,
        _desc: *const c_void,
    ) -> OSStatus {
        lock_unpoisoned(&MOCK).enqueue_fail_status
    }

    unsafe extern "C" fn mock_start(_queue: AudioQueueRef, _time: *const c_void) -> OSStatus {
        let mut m = lock_unpoisoned(&MOCK);
        m.start_calls += 1;
        if m.fail_starts_left > 0 {
            m.fail_starts_left -= 1;
            return 0x7768_6174; // 'what' (2003329396)
        }
        0
    }

    unsafe extern "C" fn mock_stop(_queue: AudioQueueRef, _immediate: u8) -> OSStatus {
        lock_unpoisoned(&MOCK).stop_calls += 1;
        0
    }

    unsafe extern "C" fn mock_dispose(queue: AudioQueueRef, _immediate: u8) -> OSStatus {
        let mut m = lock_unpoisoned(&MOCK);
        let q = queue as usize;
        m.dispose_calls.push(q);
        if m.active_queue == q {
            m.active_queue = 0;
            m.active_cb = None;
        }
        0
    }

    const MOCK_API: QueueApi = QueueApi {
        new_output: mock_new,
        allocate_buffer: mock_alloc_buf,
        enqueue_buffer: mock_enqueue,
        start: mock_start,
        stop: mock_stop,
        dispose: mock_dispose,
        retry_delay: Duration::ZERO,
    };

    fn pump_once() -> Vec<f32> {
        let (cb, user, q, buf, len) = {
            let m = lock_unpoisoned(&MOCK);
            let (cb, user) = m.active_cb.expect("active mock queue");
            let &(buf, ref bytes) = m.buffers.last().expect("allocated buffer");
            (cb, user, m.active_queue as AudioQueueRef, buf, bytes.len() / 4)
        };
        cb(user, q, buf);
        // SAFETY: `buf` points into `m.buffers`'s `Vec<u8>` of `len * 4` bytes.
        unsafe { std::slice::from_raw_parts((*buf).data.cast::<f32>(), len).to_vec() }
    }

    #[test]
    fn streams_share_one_queue_mix_and_survive_repeated_reactivations() {
        let _guard = lock_unpoisoned(&MOCK_TEST_LOCK);
        lock_unpoisoned(&MOCK).reset();
        let hub = Hub::new(MOCK_API);

        let a = hub
            .open(48_000, 2, Box::new(|out| out.unwrap().fill(0.25)))
            .ok()
            .unwrap();
        let b = hub
            .open(48_000, 2, Box::new(|out| out.unwrap().fill(0.5)))
            .ok()
            .unwrap();
        {
            let m = lock_unpoisoned(&MOCK);
            assert_eq!(m.new_calls, 1, "both streams share one AudioQueue");
            assert_eq!(m.start_calls, 1);
        }
        let mixed = pump_once();
        assert!(mixed.iter().all(|&s| (s - 0.75).abs() < 1e-6));

        drop(a);
        let b_only = pump_once();
        assert!(b_only.iter().all(|&s| (s - 0.5).abs() < 1e-6));

        drop(b);
        let idle = pump_once();
        assert!(idle.iter().all(|&s| s == 0.0));
        assert!(lock_unpoisoned(&MOCK).dispose_calls.is_empty());

        // Simulate 32 mid-run spatial audio stream tear-downs and re-activations (#8, #258, #336):
        // zero additional `AudioQueueNewOutput` / `AudioQueueStart` calls occur.
        for step in 1..=32 {
            let val = step as f32 * 0.01;
            let s = hub
                .open(48_000, 2, Box::new(move |out| out.unwrap().fill(val)))
                .ok()
                .unwrap();
            let got = pump_once();
            assert!((got[0] - val).abs() < 1e-6, "step {step}: got {}", got[0]);
            drop(s);
        }
        {
            let m = lock_unpoisoned(&MOCK);
            assert_eq!(m.new_calls, 1);
            assert_eq!(m.start_calls, 1);
        }
        drop(hub);
        assert_eq!(lock_unpoisoned(&MOCK).dispose_calls, vec![0x1001]);
    }

    #[test]
    fn start_retry_disposes_failed_queue_and_recovers_after_runtime_error() {
        let _guard = lock_unpoisoned(&MOCK_TEST_LOCK);
        {
            let mut m = lock_unpoisoned(&MOCK);
            m.reset();
            // Fail attempt 0 with 'what' (2003329396); attempt 1 must dispose 0x1001 and start 0x1002.
            m.fail_starts_left = 1;
        }
        let hub = Hub::new(MOCK_API);
        let errors = Arc::new(AtomicUsize::new(0));
        let err_count = errors.clone();
        let s1 = hub
            .open(
                48_000,
                2,
                Box::new(move |res| match res {
                    Ok(out) => out.fill(0.125),
                    Err(_) => {
                        err_count.fetch_add(1, Ordering::Relaxed);
                    }
                }),
            )
            .ok()
            .unwrap();
        {
            let m = lock_unpoisoned(&MOCK);
            assert_eq!(m.new_calls, 2, "failed start recreated a fresh AudioQueue");
            assert_eq!(m.start_calls, 2);
            assert_eq!(m.dispose_calls, vec![0x1001], "broken handle 0x1001 was disposed");
            assert_eq!(m.active_queue, 0x1002);
        }
        assert!(pump_once().iter().all(|&s| (s - 0.125).abs() < 1e-6));

        // Inject a runtime `AudioQueueEnqueueBuffer` error: active streams get `Err(...)` and
        // the next `open` replaces the failed queue with `0x1003`.
        lock_unpoisoned(&MOCK).enqueue_fail_status = -50;
        let _ = pump_once();
        assert_eq!(errors.load(Ordering::Relaxed), 1);
        lock_unpoisoned(&MOCK).enqueue_fail_status = 0;

        let s2 = hub
            .open(48_000, 2, Box::new(|out| out.unwrap().fill(0.375)))
            .ok()
            .unwrap();
        drop(s1);
        assert_eq!(lock_unpoisoned(&MOCK).active_queue, 0x1003);
        assert!(pump_once().iter().all(|&s| (s - 0.375).abs() < 1e-6));
        drop(s2);
        drop(hub);
    }

    #[test]
    fn reentrant_drop_inside_render_callback_does_not_deadlock() {
        let _guard = lock_unpoisoned(&MOCK_TEST_LOCK);
        lock_unpoisoned(&MOCK).reset();
        let hub = Hub::new(MOCK_API);
        let self_handle: Arc<Mutex<Option<CoreAudio>>> = Arc::new(Mutex::new(None));
        let inside = self_handle.clone();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_in = calls.clone();
        let out = hub
            .open(
                48_000,
                2,
                Box::new(move |buf| {
                    calls_in.fetch_add(1, Ordering::Relaxed);
                    buf.unwrap().fill(0.5);
                    // Drop our own `CoreAudio` handle from inside the callback thread.
                    let _ = lock_unpoisoned(&inside).take();
                }),
            )
            .ok()
            .unwrap();
        *lock_unpoisoned(&self_handle) = Some(out);
        let first = pump_once();
        assert!(first.iter().all(|&s| (s - 0.5).abs() < 1e-6));
        let second = pump_once();
        assert!(second.iter().all(|&s| s == 0.0), "dropped stream is not called again");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        drop(hub);
    }
}
