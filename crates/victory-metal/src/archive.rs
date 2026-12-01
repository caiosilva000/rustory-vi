//! Compiled pipeline states kept across runs in an `MTLBinaryArchive` (one file in the library
//! cache's folder, `disk::use_dir`). A pipeline is looked up in the archive first (failing on a
//! miss); a miss is compiled as before and added. The archive is written back every few seconds
//! while pipelines are being added (on a thread of its own: a write takes about half a second
//! and the frame's thread used to wait for it), and when the backend is dropped, so a run that
//! is killed loses at most the last few seconds' pipelines. A file Metal refuses (another GPU or
//! OS) is replaced by an empty archive.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::*;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

const SAVE_EVERY: Duration = Duration::from_secs(10);
/// Minimum quiet period after the last archive lookup or compile before background checkpointing
/// runs `serializeToURL`, preventing `serializeToURL` from stalling active draw/compute PSO lookups.
const IDLE_QUIET: Duration = Duration::from_secs(4);
/// Maximum time dirty pipelines wait for an idle compiler window before checkpointing anyway so a
/// continuous world-entry compile burst never loses minutes of compiled binaries.
const MAX_SAVE_DEFER: Duration = Duration::from_secs(20);
/// Multi-hundred-MB slots (`> MAX_SHUTDOWN_SAVE_BYTES`, e.g. compute archives) take `4–5+ s` in
/// `serializeToURL` and freeze concurrent `FailOnBinaryArchiveMiss` calls, so defer them longer
/// during active frame bursts before forcing a checkpoint.
const MAX_LARGE_SAVE_DEFER: Duration = Duration::from_secs(120);

static ARCHIVES: Mutex<Vec<Weak<Archive>>> = Mutex::new(Vec::new());
/// Archiving and pipeline compilation call the same Metal compiler service. Keep compilation
/// parallel, and use an idle window to serialize so the archiver sees a stable set of stages.
static COMPILER: RwLock<()> = RwLock::new(());

/// Maximum existing on-disk archive size flushed synchronously during process shutdown. Larger
/// archives (e.g. `100–275 MiB` compute archives) take `16–30+ s` in `serializeToURL` and can trip
/// the title's 30 s watchdog if awaited at exit; runtime `MAX_SAVE_DEFER` checkpoints keep them warm.
const MAX_SHUTDOWN_SAVE_BYTES: u64 = 16 * 1024 * 1024;

fn live_archives() -> Vec<Arc<Archive>> {
    let mut list = ARCHIVES.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    list.retain(|w| match w.upgrade() {
        Some(a) => {
            out.push(a);
            true
        }
        None => false,
    });
    out
}

/// Flushes any dirty live pipeline archives to disk (for explicit flushes in tests).
#[cfg(test)]
pub fn flush_all() {
    for a in live_archives() {
        a.save_now();
    }
}

/// Flushes small dirty pipeline archives at shutdown without blocking behind an active background
/// write or a multi-hundred-MB `serializeToURL` that would trip the title's 30 s watchdog.
pub fn flush_for_shutdown() {
    for a in live_archives() {
        a.save_for_shutdown(MAX_SHUTDOWN_SAVE_BYTES);
    }
}

#[derive(Clone)]
enum StagedPipeline {
    Render(Retained<MTLRenderPipelineDescriptor>),
    Mesh(Retained<MTLMeshRenderPipelineDescriptor>),
    Compute(Retained<MTLComputePipelineDescriptor>),
}

// SAFETY: staged descriptors are deep copies (`NSCopying::copy`) touched only under the slot's write lock.
unsafe impl Send for StagedPipeline {}
// SAFETY: same as above.
unsafe impl Sync for StagedPipeline {}

impl StagedPipeline {
    fn add_to(&self, archive: &ProtocolObject<dyn MTLBinaryArchive>) -> bool {
        match self {
            StagedPipeline::Render(d) => archive.addRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
            StagedPipeline::Mesh(d) => archive.addMeshRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
            StagedPipeline::Compute(d) => archive.addComputePipelineFunctionsWithDescriptor_error(d).is_ok(),
        }
    }
}

struct SlotInner {
    archive: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    list: Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>>,
    staged: Vec<StagedPipeline>,
}

struct ArchiveSlot {
    dev: Dev,
    inner: RwLock<SlotInner>,
    path: std::path::PathBuf,
    added: AtomicU32,
    /// Additions already serialized to the temporary file (`tmp`) awaiting rename (`(added, staged_len)`).
    serialized: AtomicU32,
    serialized_staged: AtomicUsize,
    /// Dedicated writer lock so each archive file serializes independently under `archive.save`.
    writing: Mutex<()>,
    dirty_since: Mutex<Option<Instant>>,
}

// SAFETY: Metal's devices, descriptors, and binary archives are thread-safe under our slot lock.
unsafe impl Send for ArchiveSlot {}
// SAFETY: same as above.
unsafe impl Sync for ArchiveSlot {}

impl ArchiveSlot {
    fn open(dev: &Dev, path: std::path::PathBuf) -> Option<ArchiveSlot> {
        let archive = open_archive_file(dev, &path)?;
        let list = NSArray::from_retained_slice(&[archive.clone()]);
        Some(ArchiveSlot {
            dev: dev.clone(),
            inner: RwLock::new(SlotInner { archive, list, staged: Vec::new() }),
            path,
            added: AtomicU32::new(0),
            serialized: AtomicU32::new(0),
            serialized_staged: AtomicUsize::new(0),
            writing: Mutex::new(()),
            dirty_since: Mutex::new(None),
        })
    }

    fn save_defer(&self) -> Duration {
        let disk_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        Self::save_defer_for_bytes(disk_bytes)
    }

    fn save_defer_for_bytes(disk_bytes: u64) -> Duration {
        if disk_bytes > MAX_SHUTDOWN_SAVE_BYTES {
            MAX_LARGE_SAVE_DEFER
        } else {
            MAX_SAVE_DEFER
        }
    }

    fn lookup<T>(&self, lookup: impl FnOnce(&NSArray<ProtocolObject<dyn MTLBinaryArchive>>) -> T) -> T {
        let _compiler = COMPILER.read().unwrap_or_else(|e| e.into_inner());
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        lookup(&inner.list)
    }

    fn add(
        &self,
        what: &str,
        stage: impl FnOnce() -> StagedPipeline,
        add: impl FnOnce(&ProtocolObject<dyn MTLBinaryArchive>) -> bool,
    ) {
        let started = Instant::now();
        let _compiler = COMPILER.read().unwrap_or_else(|e| e.into_inner());
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if add(&inner.archive) {
            inner.staged.push(stage());
            self.added.fetch_add(1, Ordering::Relaxed);
        }
        note(started, what);
    }

    fn save(&self) {
        self.save_with(|archive, tmp| {
            archive
                .serializeToURL_error(&url(tmp))
                .map_err(|e| e.localizedDescription().to_string())
        });
    }

    fn save_for_shutdown(&self, max_bytes: u64) {
        if self.added.load(Ordering::Relaxed) == 0 {
            return;
        }
        // Non-blocking check: if `pipeline-archive` is already writing or the backing archive on
        // disk exceeds `max_bytes`, return so shutdown stays clear of the title's 30 s watchdog.
        let Ok(guard) = self.writing.try_lock() else {
            return;
        };
        let disk_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if disk_bytes > max_bytes {
            return;
        }
        drop(guard);
        self.save();
    }

    /// Writes this slot's archive back (to a temporary file, then renamed) without holding
    /// `self.inner` across disk serialization so concurrent `lookup`/`add` never stall behind a
    /// multi-second archive write. If Metal's archiver rejects an added descriptor during
    /// serialization (e.g. `expecting 'fragment' stage`), isolates and drops the offending staged
    /// descriptor instead of failing every future save.
    fn save_with<F>(&self, serialize: F)
    where
        F: Fn(&ProtocolObject<dyn MTLBinaryArchive>, &std::path::Path) -> Result<(), String>,
    {
        let _writing = self.writing.lock().unwrap_or_else(|e| e.into_inner());
        if self.added.load(Ordering::Relaxed) == 0 {
            return;
        }
        let started = Instant::now();
        let tmp = self.path.with_extension(format!("{}.tmp", std::process::id()));
        loop {
            let added = self.added.load(Ordering::Relaxed);
            let mut serialized = self.serialized.load(Ordering::Relaxed);
            let mut staged_count = self.serialized_staged.load(Ordering::Relaxed);
            if serialized == 0 {
                let staged_snap = {
                    let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
                    inner.staged.clone()
                };
                staged_count = staged_snap.len();
                let Some(writer) = open_archive_file(&self.dev, &self.path) else {
                    return;
                };
                for p in &staged_snap {
                    let _ = p.add_to(&writer);
                }
                if let Err(error) = serialize(&writer, &tmp) {
                    let _ = std::fs::remove_file(&tmp);
                    tracing::warn!(
                        %error,
                        path = %self.path.display(),
                        staged = staged_snap.len(),
                        "metal: pipeline archive could not be serialized; recovering valid pipelines"
                    );
                    if self.recover_staged(&staged_snap, &serialize) {
                        note(started, "pipeline archive recovered and written");
                    }
                    return;
                }
                serialized = added;
                self.serialized.store(serialized, Ordering::Relaxed);
                self.serialized_staged.store(staged_count, Ordering::Relaxed);
            }
            if let Err(error) = std::fs::rename(&tmp, &self.path) {
                // Metal can use this file as its serialized backing. Keep it to publish on retry.
                tracing::warn!(%error, path = %self.path.display(), "metal: pipeline archive could not be saved");
                return;
            }
            let remaining_added = {
                let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
                let drain = staged_count.min(inner.staged.len());
                inner.staged.drain(..drain);
                let cur_added = self.added.load(Ordering::Relaxed);
                cur_added.saturating_sub(serialized)
            };
            self.serialized.store(0, Ordering::Relaxed);
            self.serialized_staged.store(0, Ordering::Relaxed);
            self.added.store(remaining_added, Ordering::Relaxed);
            if remaining_added == 0 || crate::run_guard::stopping() {
                break;
            }
        }
        note(started, "pipeline archive written");
    }

    fn recover_staged<F>(&self, staged: &[StagedPipeline], serialize: &F) -> bool
    where
        F: Fn(&ProtocolObject<dyn MTLBinaryArchive>, &std::path::Path) -> Result<(), String>,
    {
        let base_tmp = self.path.with_extension(format!("{}.base.tmp", std::process::id()));
        let trial_tmp = self.path.with_extension(format!("{}.trial.tmp", std::process::id()));
        let _ = std::fs::remove_file(&base_tmp);
        let _ = std::fs::remove_file(&trial_tmp);

        let initial_from_disk = self.path.exists()
            && std::fs::copy(&self.path, &base_tmp).is_ok()
            && load_archive_checked(&self.dev, &base_tmp, &trial_tmp, serialize).is_some();
        if self.path.exists() && !initial_from_disk {
            tracing::warn!(
                path = %self.path.display(),
                "metal: existing pipeline archive failed serialize validation during recovery; rebuilding from staged pipelines"
            );
        }
        let mut good = if initial_from_disk {
            load_raw_archive(&self.dev, &base_tmp)
        } else {
            let _ = std::fs::remove_file(&base_tmp);
            let Some(empty) = new_empty_archive(&self.dev) else {
                let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
                let drain = staged.len().min(inner.staged.len());
                inner.staged.drain(..drain);
                self.serialized.store(0, Ordering::Relaxed);
                self.serialized_staged.store(0, Ordering::Relaxed);
                self.added.store(inner.staged.len() as u32, Ordering::Relaxed);
                return false;
            };
            Some(empty)
        };

        let mut skipped = 0usize;
        if !staged.is_empty() {
            recover_chunk(
                &self.dev,
                &mut good,
                staged,
                &base_tmp,
                &trial_tmp,
                serialize,
                &mut skipped,
            );
        }
        let _ = std::fs::remove_file(&trial_tmp);

        let Some(good) = good else {
            let _ = std::fs::remove_file(&base_tmp);
            let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let drain = staged.len().min(inner.staged.len());
            inner.staged.drain(..drain);
            self.serialized.store(0, Ordering::Relaxed);
            self.serialized_staged.store(0, Ordering::Relaxed);
            self.added.store(inner.staged.len() as u32, Ordering::Relaxed);
            return false;
        };
        let saved = if base_tmp.exists() || serialize(&good, &base_tmp).is_ok() {
            std::fs::rename(&base_tmp, &self.path).is_ok()
        } else {
            false
        };
        if !saved {
            let _ = std::fs::remove_file(&base_tmp);
        }

        {
            let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let drain = staged.len().min(inner.staged.len());
            let rest = inner.staged.split_off(drain);
            for p in &rest {
                let _ = p.add_to(&good);
            }
            inner.staged = rest;
            inner.list = NSArray::from_retained_slice(&[good.clone()]);
            inner.archive = good;
            self.serialized.store(0, Ordering::Relaxed);
            self.serialized_staged.store(0, Ordering::Relaxed);
            self.added.store(inner.staged.len() as u32, Ordering::Relaxed);
        }
        if skipped > 0 {
            tracing::warn!(
                skipped,
                path = %self.path.display(),
                "metal: skipped broken pipeline descriptor(s) so remaining pipelines persist"
            );
        }
        saved
    }
}

fn new_empty_archive(dev: &Dev) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    let d = MTLBinaryArchiveDescriptor::new();
    dev.newBinaryArchiveWithDescriptor_error(&d).ok()
}

fn load_raw_archive(dev: &Dev, path: &std::path::Path) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    let d = MTLBinaryArchiveDescriptor::new();
    d.setUrl(Some(&url(path)));
    dev.newBinaryArchiveWithDescriptor_error(&d).ok()
}

fn load_archive_checked<F>(
    dev: &Dev,
    path: &std::path::Path,
    trial_tmp: &std::path::Path,
    serialize: &F,
) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>>
where
    F: Fn(&ProtocolObject<dyn MTLBinaryArchive>, &std::path::Path) -> Result<(), String>,
{
    let a = load_raw_archive(dev, path)?;
    if serialize(&a, trial_tmp).is_ok() {
        let _ = std::fs::remove_file(trial_tmp);
        Some(a)
    } else {
        let _ = std::fs::remove_file(trial_tmp);
        None
    }
}

fn open_archive_file(dev: &Dev, path: &std::path::Path) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    match path.exists().then(|| load_raw_archive(dev, path)) {
        Some(Some(a)) => Some(a),
        _ => {
            let _ = std::fs::remove_file(path);
            new_empty_archive(dev)
        }
    }
}

fn recover_chunk<F>(
    dev: &Dev,
    good: &mut Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
    chunk: &[StagedPipeline],
    base_tmp: &std::path::Path,
    trial_tmp: &std::path::Path,
    serialize: &F,
    skipped: &mut usize,
) where
    F: Fn(&ProtocolObject<dyn MTLBinaryArchive>, &std::path::Path) -> Result<(), String>,
{
    if chunk.is_empty() {
        return;
    }
    let trial = if base_tmp.exists() {
        load_raw_archive(dev, base_tmp)
    } else {
        new_empty_archive(dev)
    };
    let Some(trial) = trial else {
        *skipped += chunk.len();
        return;
    };
    for p in chunk {
        let _ = p.add_to(&trial);
    }
    if serialize(&trial, trial_tmp).is_ok() && std::fs::rename(trial_tmp, base_tmp).is_ok() {
        *good = Some(trial);
        return;
    }
    let _ = std::fs::remove_file(trial_tmp);
    if chunk.len() == 1 {
        *skipped += 1;
        return;
    }
    let mid = chunk.len() / 2;
    recover_chunk(dev, good, &chunk[..mid], base_tmp, trial_tmp, serialize, skipped);
    recover_chunk(dev, good, &chunk[mid..], base_tmp, trial_tmp, serialize, skipped);
}

pub(crate) struct Archive {
    render: ArchiveSlot,
    mesh: ArchiveSlot,
    compute: ArchiveSlot,
    epoch: Instant,
    last_active_ms: AtomicU64,
}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

impl Archive {
    fn slots(&self) -> [&ArchiveSlot; 3] {
        [&self.render, &self.mesh, &self.compute]
    }

    fn note_activity(&self) {
        self.last_active_ms.store(self.epoch.elapsed().as_millis() as u64, Ordering::Relaxed);
    }

    fn activity_quiet_at(&self, now: Instant) -> bool {
        let now_ms = now.saturating_duration_since(self.epoch).as_millis() as u64;
        let last_ms = self.last_active_ms.load(Ordering::Relaxed);
        now_ms.saturating_sub(last_ms) >= IDLE_QUIET.as_millis() as u64
    }

    fn any_dirty(&self) -> bool {
        self.slots().iter().any(|s| s.added.load(Ordering::Relaxed) != 0)
    }

    /// The archive for this GPU, if libraries are kept on disk.
    pub(crate) fn open(dev: &Dev) -> Option<Arc<Archive>> {
        Self::open_in(dev, crate::disk::archive_dir().or_else(crate::disk::dir)?)
    }

    fn open_in(dev: &Dev, dir: &std::path::Path) -> Option<Arc<Archive>> {
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let render = ArchiveSlot::open(dev, dir.join(format!("pipelines-{}.metalarchive", &gpu[..8])))?;
        let mesh = ArchiveSlot::open(dev, dir.join(format!("mesh-{}.metalarchive", &gpu[..8])))?;
        let compute = ArchiveSlot::open(dev, dir.join(format!("compute-{}.metalarchive", &gpu[..8])))?;
        let archive = Arc::new(Archive {
            render,
            mesh,
            compute,
            epoch: Instant::now(),
            last_active_ms: AtomicU64::new(0),
        });
        {
            let mut all = ARCHIVES.lock().unwrap_or_else(|e| e.into_inner());
            all.retain(|w| w.strong_count() > 0);
            all.push(Arc::downgrade(&archive));
        }
        let weak = Arc::downgrade(&archive);
        let _ = std::thread::Builder::new().name("pipeline-archive".into()).spawn(move || {
            let mut delay = SAVE_EVERY;
            loop {
                std::thread::sleep(delay);
                let Some(a) = weak.upgrade() else { return };
                delay = if a.save_if_idle() { SAVE_EVERY } else { Duration::from_secs(1) };
            }
        });
        Some(archive)
    }

    /// The pipeline of `d`: from the archive, else compiled and added.
    pub(crate) fn render(
        &self,
        dev: &Dev,
        d: &MTLRenderPipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        use objc2_foundation::NSCopying;
        self.note_activity();
        let started = Instant::now();
        let hit = self.render.lookup(|list| {
            d.setBinaryArchives(Some(list));
            dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok()
        });
        if let Some(p) = hit {
            note(started, "render pipeline from the archive");
            return Ok(p);
        }
        // No archive to look in this time: the miss is known, and the compile would read the
        // archive without holding the slot lock.
        d.setBinaryArchives(None);
        let p = compile_render(dev, d, crash_key)?;
        // Depth-only or non-rasterized render descriptors have no active fragment stage and are
        // rejected by Metal's archiver during `serializeToURL`, so skip staging them.
        if d.isRasterizationEnabled() && d.fragmentFunction().is_some() {
            let staged = d.copy();
            self.render.add(
                "render pipeline added to the archive",
                move || StagedPipeline::Render(staged),
                |a| a.addRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
            );
        }
        Ok(p)
    }

    /// As [`Self::render`], for a mesh pipeline. Stored in a dedicated mesh archive because Metal's
    /// archiver rejects archives that mix vertex-render and mesh descriptors (`expecting 'mesh'`),
    /// while falling back to the legacy shared archive on read.
    pub(crate) fn mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
        use objc2_foundation::NSCopying;
        self.note_activity();
        let started = Instant::now();
        if let Some(p) = self.archived_mesh(dev, d) {
            note(started, "mesh pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_mesh(dev, d, crash_key)?;
        if d.fragmentFunction().is_some() {
            let staged = d.copy();
            self.mesh.add(
                "mesh pipeline added to the archive",
                move || StagedPipeline::Mesh(staged),
                |a| a.addMeshRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
            );
        }
        Ok(p)
    }

    fn archived_mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor) -> Option<RenderPso> {
        let lookup_in = |slot: &ArchiveSlot| {
            slot.lookup(|list| {
                d.setBinaryArchives(Some(list));
                dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                    d,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                )
                .ok()
            })
        };
        lookup_in(&self.mesh).or_else(|| lookup_in(&self.render))
    }

    /// As [`Self::render`], for a compute function. Stored in a dedicated compute archive so any
    /// render/mesh serializer issue never blocks multi-second compute pipelines from persisting,
    /// while falling back to the legacy shared archive on read.
    pub(crate) fn compute(
        &self,
        dev: &Dev,
        d: &MTLComputePipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        use objc2_foundation::NSCopying;
        self.note_activity();
        let started = Instant::now();
        let hit = self.compute.lookup(|list| {
            d.setBinaryArchives(Some(list));
            dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok()
        });
        if let Some(p) = hit {
            note(started, "compute pipeline from the archive");
            return Ok(p);
        }
        let legacy_hit = self.render.lookup(|list| {
            d.setBinaryArchives(Some(list));
            dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                d,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok()
        });
        if let Some(p) = legacy_hit {
            note(started, "compute pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_compute(dev, d, crash_key)?;
        let staged = d.copy();
        self.compute.add(
            "compute pipeline added to the archive",
            move || StagedPipeline::Compute(staged),
            |a| a.addComputePipelineFunctionsWithDescriptor_error(d).is_ok(),
        );
        Ok(p)
    }

    /// Returns false when there's a pending save that has not waited past `MAX_SAVE_DEFER` and the
    /// compiler is still busy.
    fn save_if_idle(&self) -> bool {
        self.save_if_idle_at(Instant::now())
    }

    fn save_if_idle_at(&self, now: Instant) -> bool {
        if crate::run_guard::stopping() || !self.any_dirty() {
            for slot in self.slots() {
                *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            return true;
        }
        let idle = COMPILER.try_write().is_ok() && self.activity_quiet_at(now);
        let mut deferred = false;
        for slot in self.slots() {
            if slot.added.load(Ordering::Relaxed) == 0 {
                *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
                continue;
            }
            let due = if idle {
                true
            } else {
                let mut since = slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner());
                let start = *since.get_or_insert(now);
                now.duration_since(start) >= slot.save_defer()
            };
            if !due {
                deferred = true;
                continue;
            }
            slot.save();
            *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) =
                (slot.added.load(Ordering::Relaxed) != 0).then_some(now);
        }
        !deferred
    }

    /// Writes dirty slots immediately without waiting for `COMPILER.try_write()`.
    #[cfg(test)]
    fn save_now(&self) {
        if crate::run_guard::tripped() || !self.any_dirty() {
            for slot in self.slots() {
                *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            return;
        }
        for slot in self.slots() {
            slot.save();
            *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    /// Writes dirty slots without waiting on active writes or oversized archives during shutdown.
    fn save_for_shutdown(&self, max_bytes: u64) {
        if crate::run_guard::tripped() {
            for slot in self.slots() {
                *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            return;
        }
        for slot in self.slots() {
            slot.save_for_shutdown(max_bytes);
            if slot.added.load(Ordering::Relaxed) == 0 {
                *slot.dirty_since.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
    }

    /// Writes all archives back with the compiler idle.
    #[cfg(test)]
    fn save(&self) {
        for slot in self.slots() {
            slot.save();
        }
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        self.save_for_shutdown(MAX_SHUTDOWN_SAVE_BYTES);
    }
}

/// How long a pipeline may compile before it is refused for this run. Metal's compiler service
/// crashes on some pipelines and retries before reporting the crash (~30 s per pipeline on
/// macOS 15); healthy cold compiles take up to ~15 s. 25 s avoids starving `pipeline-compile`
/// workers for a full minute while still logging late crashes via `remember_crash`.
const COMPILE_DEADLINE: Duration = Duration::from_secs(25);

type RenderPso = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type ComputePso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Metal objects handed to the compile thread: Metal's devices, descriptors and pipeline states
/// may be used from any thread.
pub(crate) struct Sendable<T>(pub(crate) T);
// SAFETY: as above; only the compile thread uses them once moved.
unsafe impl<T> Send for Sendable<T> {}

fn compile_with_deadline<P: 'static>(
    what: &str,
    crash_key: &str,
    mut compile: impl FnMut() -> Result<P, String> + Send + 'static,
) -> Result<P, String> {
    let job = move || {
        let _compiler = COMPILER.read().unwrap_or_else(|e| e.into_inner());
        // An unrelated concurrent compile crashing `MTLCompilerService` drops every XPC flight on
        // the shared service; retry once before attributing the crash to this pipeline.
        let first = compile();
        let res = match &first {
            Err(e) if is_compiler_crash(e) => compile(),
            _ => first,
        };
        Sendable(res)
    };
    let late_key = crash_key.to_owned();
    let started = Instant::now();
    let made = with_deadline(COMPILE_DEADLINE, job, move |r| remember_crash(&r.0, &late_key));
    note(started, what);
    let Some(Sendable(r)) = made else {
        return Err(format!(
            "Metal's compiler took over {} s (refused for this run; a crash is remembered when it ends)",
            COMPILE_DEADLINE.as_secs()
        ));
    };
    remember_crash(&r, crash_key);
    r
}

/// Compiles the render pipeline `d` on a thread of its own, waiting at most `COMPILE_DEADLINE`.
/// A compile that ends in a compiler crash, in time or after, is remembered under `crash_key`
/// ([`crate::disk::remember_crash`]), so later runs refuse it at once.
pub(crate) fn compile_render(dev: &Dev, d: &MTLRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("render pipeline compiled", crash_key, move || {
        let job = &job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithDescriptor_error(d)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a mesh render pipeline descriptor.
pub(crate) fn compile_mesh(dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("mesh pipeline compiled", crash_key, move || {
        let job = &job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a compute pipeline descriptor.
pub(crate) fn compile_compute(dev: &Dev, d: &MTLComputePipelineDescriptor, crash_key: &str) -> Result<ComputePso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("compute pipeline compiled", crash_key, move || {
        let job = &job;
        let (dev, d) = &job.0;
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// Whether `error`, the text of a pipeline that would not compile, is Metal's compiler dying on
/// the pipeline (its service crashed and the compile was retried, or it reported an internal
/// error) rather than a shader or a pipeline state the host cannot run. The first kind is the
/// pipeline's fault and worth remembering and retrying later; the second is the translation's.
pub fn is_compiler_crash(error: &str) -> bool {
    error.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || error.contains("Compiler encountered an internal error")
}

/// Logs slow pipeline work, as `msc` does a slow conversion: the frame's thread waits for it.
fn note(started: Instant, what: &str) {
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        eprintln!("metal: {what}: {ms} ms");
    }
}

fn remember_crash<T>(r: &Result<T, String>, key: &str) {
    if let Err(e) = r
        && is_compiler_crash(e)
    {
        crate::disk::remember_crash(key.as_bytes());
    }
}

/// `f`'s result if it comes within `deadline`; else `None`, and `late` gets it when it comes.
fn with_deadline<T: Send + 'static>(
    deadline: Duration,
    f: impl FnOnce() -> T + Send + 'static,
    late: impl FnOnce(T) + Send + 'static,
) -> Option<T> {
    use std::sync::{Arc, Mutex, mpsc};
    let gave_up = Arc::new(Mutex::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = gave_up.clone();
    std::thread::spawn(move || {
        let r = f();
        let gave_up = flag.lock().unwrap_or_else(|e| e.into_inner());
        if *gave_up {
            late(r);
        } else {
            let _ = tx.send(r);
        }
    });
    match rx.recv_timeout(deadline) {
        Ok(r) => Some(r),
        Err(_) => {
            *gave_up.lock().unwrap_or_else(|e| e.into_inner()) = true;
            // The result may have been sent between the timeout and the flag.
            rx.try_recv().ok()
        }
    }
}

fn url(p: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2::Message;
    use std::sync::mpsc;

    #[test]
    fn a_result_past_its_deadline_goes_to_the_late_handler() {
        let (tx, rx) = mpsc::channel();
        let quick = with_deadline(Duration::from_secs(5), || 1, |_| panic!("not late"));
        assert_eq!(quick, Some(1));
        let slow = with_deadline(
            Duration::from_millis(10),
            || {
                std::thread::sleep(Duration::from_millis(200));
                2
            },
            move |r| tx.send(r).unwrap(),
        );
        assert_eq!(slow, None);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(2));
    }

    #[test]
    fn recognizes_reported_metal_compiler_failures() {
        assert!(is_compiler_crash("Compiler encountered an internal error"));
        assert!(is_compiler_crash("Compilation failed: Compiler encountered an internal error."));
        assert!(is_compiler_crash(
            "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED"
        ));
        assert!(!is_compiler_crash("Fragment input mismatching vertex shader output type"));
        assert!(!is_compiler_crash("not enough memory to create pipeline"));
    }

    fn mesh_descriptor(dev: &Dev) -> Retained<MTLMeshRenderPipelineDescriptor> {
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Corner { float4 position [[position]]; };
            using Triangle = metal::mesh<Corner, void, 3, 1, metal::topology::triangle>;
            [[mesh]] void test_mesh(Triangle out) {
                out.set_primitive_count(1);
                for (uint i = 0; i < 3; i++) {
                    Corner c;
                    c.position = float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    out.set_vertex(i, c);
                    out.set_index(i, i);
                }
            }
            fragment float4 test_fragment() { return float4(0.0, 1.0, 0.0, 1.0); }
        "#;
        let library = dev.newLibraryWithSource_options_error(&NSString::from_str(source), None).expect("test shaders");
        let d = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: the functions are of the stages they are set as; the descriptor has attachment 0.
        unsafe {
            d.setMeshFunction(library.newFunctionWithName(&NSString::from_str("test_mesh")).as_deref());
            d.setFragmentFunction(library.newFunctionWithName(&NSString::from_str("test_fragment")).as_deref());
            d.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        d
    }

    /// A mesh pipeline is compiled once: a later run finds it in the archive's file.
    #[test]
    fn a_mesh_pipeline_is_kept_in_the_archive() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(first.archived_mesh(&dev, &mesh_descriptor(&dev)).is_none());
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        let busy = COMPILER.read().unwrap();
        assert!(!first.save_if_idle());
        assert!(!first.mesh.path.exists());
        drop(busy);
        // A directory at the destination makes the atomic rename fail. The next save must retry
        // even if no more pipelines are added.
        std::fs::create_dir(&first.mesh.path).unwrap();
        first.save();
        assert_ne!(first.mesh.added.load(Ordering::Relaxed), 0);
        std::fs::remove_dir(&first.mesh.path).unwrap();
        // Written here, not left to the drop: the writing thread may hold the archive just then.
        first.save();
        drop(first);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(second.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
    }

    #[test]
    fn compute_archive_hits_after_flush_across_reloaded_libraries() {
        let Some(m) = crate::metal::Metal::new().ok() else { return };
        let Some(msc) = m.msc().ok() else { return };
        let affine = include_bytes!("../tests/affine.dxil");
        let (_, lib) = msc.convert(affine, None).unwrap();
        let dir = tempfile::tempdir().unwrap();

        let l1 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name1 = l1.functionNames().iter().next().unwrap();
        let f1 = l1.newFunctionWithName(&name1).unwrap();
        let d1 = MTLComputePipelineDescriptor::new();
        d1.setComputeFunction(Some(&f1));

        let a1 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a1.compute(&m.dev, &d1, "affine").unwrap();
        // What the `pipeline-archive` thread does every `SAVE_EVERY`, with no drop (`Title` is in a static).
        a1.save();
        assert_eq!(a1.compute.added.load(Ordering::Relaxed), 0);
        assert!(a1.compute.path.exists());

        // Reload the converted metallib from a fresh temporary URL (as a second run does)
        // and verify FailOnBinaryArchiveMiss hits on the reopened compute archive.
        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name2 = l2.functionNames().iter().next().unwrap();
        let f2 = l2.newFunctionWithName(&name2).unwrap();
        let d2 = MTLComputePipelineDescriptor::new();
        d2.setComputeFunction(Some(&f2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a2.compute
            .lookup(|list| {
                d2.setBinaryArchives(Some(list));
                m.dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                    &d2,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                )
            })
            .expect("reopened compute archive should hit FailOnBinaryArchiveMiss");
    }

    #[test]
    fn fragmentless_render_and_mesh_pipelines_do_not_poison_archive_serialization() {
        let Some(m) = crate::metal::Metal::new().ok() else { return };
        let Some(msc) = m.msc().ok() else { return };
        let affine = include_bytes!("../tests/affine.dxil");
        let (_, lib) = msc.convert(affine, None).unwrap();
        let l1 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let cname = l1.functionNames().iter().next().unwrap();
        let cf = l1.newFunctionWithName(&cname).unwrap();
        let cd = MTLComputePipelineDescriptor::new();
        cd.setComputeFunction(Some(&cf));

        let src = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            vertex VOut depth_vs(uint vid [[vertex_id]]) {
                VOut o;
                o.pos = float4(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0, 0.5, 1.0);
                return o;
            }
            using Triangle = metal::mesh<VOut, void, 3, 1, metal::topology::triangle>;
            [[mesh]] void depth_mesh(Triangle out) {
                out.set_primitive_count(1);
                for (uint i = 0; i < 3; i++) {
                    VOut v;
                    v.pos = float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.5, 1.0);
                    out.set_vertex(i, v);
                    out.set_index(i, i);
                }
            }
        "#;
        let rl = m.dev.newLibraryWithSource_options_error(&NSString::from_str(src), None).unwrap();
        let rd = MTLRenderPipelineDescriptor::new();
        rd.setVertexFunction(rl.newFunctionWithName(&NSString::from_str("depth_vs")).as_deref());
        rd.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);

        let md = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: `depth_mesh` is a mesh shader and the descriptor sets a depth attachment format.
        unsafe {
            md.setMeshFunction(rl.newFunctionWithName(&NSString::from_str("depth_mesh")).as_deref());
            md.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
        }

        let dir = tempfile::tempdir().unwrap();
        let a1 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a1.render(&m.dev, &rd, "depth_vs").unwrap();
        a1.mesh(&m.dev, &md, "depth_mesh").unwrap();
        a1.compute(&m.dev, &cd, "affine").unwrap();
        a1.save();
        assert_eq!(a1.compute.added.load(Ordering::Relaxed), 0);
        assert_eq!(a1.render.added.load(Ordering::Relaxed), 0);
        assert!(a1.compute.path.exists());

        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let cname2 = l2.functionNames().iter().next().unwrap();
        let cf2 = l2.newFunctionWithName(&cname2).unwrap();
        let cd2 = MTLComputePipelineDescriptor::new();
        cd2.setComputeFunction(Some(&cf2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a2.compute
            .lookup(|list| {
                cd2.setBinaryArchives(Some(list));
                m.dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                    &cd2,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                )
            })
            .expect("compute pipeline must persist independently of render/mesh archives");
    }

    #[test]
    fn poison_descriptor_is_isolated_during_archive_save_preserving_other_pipelines() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let src = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct VOut { float4 pos [[position]]; };
            vertex VOut good_vs(uint vid [[vertex_id]]) {
                VOut o;
                o.pos = float4(0.0, 0.0, 0.0, 1.0);
                return o;
            }
            fragment float4 good_fs() { return float4(1.0); }
            fragment float4 bad_fs() { return float4(0.0); }
        "#;
        let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(src), None).unwrap();
        let make_rd = |fs: &str| {
            let rd = MTLRenderPipelineDescriptor::new();
            rd.setVertexFunction(lib.newFunctionWithName(&NSString::from_str("good_vs")).as_deref());
            rd.setFragmentFunction(lib.newFunctionWithName(&NSString::from_str(fs)).as_deref());
            // SAFETY: valid color attachment 0 pixel format.
            unsafe {
                rd.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            }
            rd
        };
        let good_rd = make_rd("good_fs");
        let bad_rd = make_rd("bad_fs");

        let dir = tempfile::tempdir().unwrap();
        let arch = Archive::open_in(&dev, dir.path()).unwrap();
        arch.render(&dev, &good_rd, "good").unwrap();
        arch.render(&dev, &bad_rd, "bad").unwrap();
        arch.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        assert_eq!(arch.render.added.load(Ordering::Relaxed), 2);
        assert_eq!(arch.mesh.added.load(Ordering::Relaxed), 1);

        // Simulate Metal's archiver rejecting an archive that contains `bad_rd` (`bad_fs`), while
        // every other descriptor serializes normally and mesh persists in its separate slot.
        arch.mesh.save();
        arch.render.save_with(|archive, tmp| {
            let probes = NSArray::from_retained_slice(&[ProtocolObject::from_ref(archive).retain()]);
            bad_rd.setBinaryArchives(Some(&probes));
            let has_poison = dev
                .newRenderPipelineStateWithDescriptor_options_reflection_error(
                    &bad_rd,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                )
                .is_ok();
            bad_rd.setBinaryArchives(None);
            if has_poison {
                return Err("expecting 'fragment' stage in pipeline no. '1'".into());
            }
            archive
                .serializeToURL_error(&url(tmp))
                .map_err(|e| e.localizedDescription().to_string())
        });
        assert_eq!(arch.render.added.load(Ordering::Relaxed), 0);
        assert!(arch.render.path.exists());

        let reopened = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(reopened.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
        reopened
            .render
            .lookup(|list| {
                good_rd.setBinaryArchives(Some(list));
                dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
                    &good_rd,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                )
            })
            .expect("good render pipeline must persist after isolating poisoned sibling");
        assert!(
            reopened
                .render
                .lookup(|list| {
                    bad_rd.setBinaryArchives(Some(list));
                    dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
                        &bad_rd,
                        MTLPipelineOption::FailOnBinaryArchiveMiss,
                        None,
                    )
                })
                .is_err(),
            "poisoned pipeline must not remain in recovered archive"
        );
    }

    #[test]
    fn continuous_compile_burst_and_shutdown_flush_do_not_starve_archive_save() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let arch = Archive::open_in(&dev, dir.path()).unwrap();
        arch.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();

        let t0 = Instant::now();
        let _busy = COMPILER.read().unwrap();
        assert!(!arch.save_if_idle_at(t0), "first busy poll defers cleanly");
        assert!(
            !arch.save_if_idle_at(t0 + MAX_SAVE_DEFER - Duration::from_secs(1)),
            "still defers before MAX_SAVE_DEFER"
        );
        assert!(!arch.mesh.path.exists());

        assert!(
            arch.save_if_idle_at(t0 + MAX_SAVE_DEFER),
            "sustained compile burst past MAX_SAVE_DEFER must still persist archive"
        );
        assert!(arch.mesh.path.exists());
        assert_eq!(arch.mesh.added.load(Ordering::Relaxed), 0);

        // Also verify `flush_all` (`save_now`) persists a dirty archive while compilers hold `COMPILER`.
        let dir2 = tempfile::tempdir().unwrap();
        let arch2 = Archive::open_in(&dev, dir2.path()).unwrap();
        arch2.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        flush_all();
        assert!(arch2.mesh.path.exists(), "flush_all must persist even while COMPILER.read is held");
        assert_eq!(arch2.mesh.added.load(Ordering::Relaxed), 0);

        // Verify `save_for_shutdown` skips an archive whose on-disk size exceeds `max_bytes`
        // or whose writer mutex is already held by a background checkpoint.
        let dir3 = tempfile::tempdir().unwrap();
        let arch3 = Archive::open_in(&dev, dir3.path()).unwrap();
        arch3.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        arch3.save();
        let disk_len = std::fs::metadata(&arch3.mesh.path).unwrap().len();
        assert!(disk_len > 0);
        arch3.mesh.added.fetch_add(1, Ordering::Relaxed);
        {
            let _writing = arch3.mesh.writing.lock().unwrap();
            arch3.save_for_shutdown(u64::MAX);
            assert_eq!(
                arch3.mesh.added.load(Ordering::Relaxed),
                1,
                "active background write must skip shutdown flush"
            );
        }
        arch3.save_for_shutdown(disk_len.saturating_sub(1));
        assert_eq!(
            arch3.mesh.added.load(Ordering::Relaxed),
            1,
            "oversized archive on disk must be skipped at shutdown"
        );
        arch3.mesh.added.store(0, Ordering::Relaxed);

        // Active archive activity (even without COMPILER held) waits for IDLE_QUIET.
        drop(_busy);
        let dir4 = tempfile::tempdir().unwrap();
        let arch4 = Archive::open_in(&dev, dir4.path()).unwrap();
        arch4.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        assert!(
            !arch4.save_if_idle_at(arch4.epoch + Duration::from_millis(arch4.last_active_ms.load(Ordering::Relaxed))),
            "recent archive lookup/compile must wait for IDLE_QUIET"
        );
        assert!(
            arch4.save_if_idle_at(
                arch4.epoch
                    + Duration::from_millis(arch4.last_active_ms.load(Ordering::Relaxed))
                    + IDLE_QUIET
            ),
            "must save once quiet past IDLE_QUIET"
        );
        assert_eq!(ArchiveSlot::save_defer_for_bytes(MAX_SHUTDOWN_SAVE_BYTES + 1), MAX_LARGE_SAVE_DEFER);
    }
}
