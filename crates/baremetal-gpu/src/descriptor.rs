//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
// Also built for tests, which run where `host` cannot.
pub(crate) mod paged;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// A shader-visible heap in the title's memory, tracked: the title also
    /// copies descriptors into it itself, as bytes (`sync_heaps`).
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        // Submissions held off while a view heap is made and filled
        // (`Host::quiet`), from before `pending` is taken: `mirror` waits
        // for that with `SHADER_HEAPS` read-held.
        let _quiet = (self.desc.kind == VIEWS_KIND)
            .then(|| crate::host::host()?.quiet())
            .flatten();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap. Read-locked by everything but making and dropping a
/// heap: title threads writing views (`mirror`) no longer wait for a
/// submission's heap sync or the views it makes (45-140 ms a frame in the
/// world); the host heaps serialize their slots themselves.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    #[cfg(feature = "diagnostics")]
    let waited = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MirrorWaitUs);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    drop(waited);
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors what the title wrote into its shader-visible heaps without a
/// call: the title copies descriptors (our records) into its heap
/// as bytes, so only a change of its memory shows them. Each slot of a page
/// written since the last sync is made again if its record changed (in the
/// world 1,300-14,400 slots a frame, against a few hundred views made by
/// calls). Called before each submission: shaders take descriptors from the
/// heap at indices in their data, where a slot never mirrored reads nothing.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    // Held throughout: a heap is not dropped while its slots are made.
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        for (from, to) in written.take(start as usize, usize::MAX) {
            // By page: one with nothing mapped (the title unmaps heap pages
            // too) holds no records.
            let page_size = crate::watch::PAGE;
            for page in (from & !(page_size - 1)..to).step_by(page_size) {
                let (page, end) = (page.max(from), (page + page_size).min(to));
                if !crate::host::read_into(page as *const u8, &mut [0u8; 4]) {
                    continue;
                }
                let (first, last) = ((page as u64 - start) / step, (end as u64 - start).div_ceil(step));
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::SyncSlots,
                    last.min(u64::from(heap.desc.count)).saturating_sub(first),
                );
                host.sync_slots(first as u32, last.min(u64::from(heap.desc.count)) as u32, start, step);
            }
        }
    }
}

/// Makes the views of slots `slots` that were left null (textures the title
/// placed itself, textures given up) in every shader-visible view heap, now
/// that shaders read them (`crate::shadow::take_reads`), and stamps what
/// they view as used (`crate::resource::evict`).
#[cfg(windows)]
pub(crate) fn make_read(slots: &[u32]) {
    // The placed textures those slots view are made first, without the
    // heaps' lock, which every title thread writing a view waits on (making
    // a texture takes up to milliseconds; title threads waited 1-6 s a frame,
    // runs evict2, noevict1). They are never released, so they outlive it;
    // the lock is held only to look the slots up and to make the views.
    let placed: Vec<View> = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            // SAFETY: registered heaps are live (removed when dropped).
            .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
            .filter(|heap| heap.desc.kind == VIEWS_KIND)
            .filter_map(|heap| heap.host.get()?.as_ref().map(|host| (heap, host)))
            .flat_map(|(heap, host)| slots.iter().filter(|&&i| i < heap.desc.count).filter_map(|&i| host.unmade_placed(i)))
            .collect()
    };
    #[cfg(test)]
    tests::while_making(slots);
    // Several at a time (each a committed texture; hundreds in a new shot,
    // 7 % of the submitting thread when made one by one, run evict5).
    crate::texture::in_parallel(placed.len(), |i| {
        let _ = host::placed_texture(&placed[i]);
    });
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        for &i in slots.iter().filter(|&&i| i < heap.desc.count) {
            host.mirror(i, start + u64::from(i) * u64::from(step), true);
            host.stamp_read(i);
        }
    }
}

/// The host textures (raw pointers) that slots `slots` of the
/// shader-visible view heaps view.
#[cfg(windows)]
pub(crate) fn read_textures(slots: &[u32]) -> std::collections::HashSet<usize> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut textures = std::collections::HashSet::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            textures.extend(host.textures_at(slots));
        }
    }
    textures
}

/// Every shader-visible view heap's slots viewing one of the host textures
/// `textures` (raw pointers) are left null, made again when read
/// (`crate::resource::evict` gives those textures up).
#[cfg(windows)]
pub(crate) fn evict(textures: &std::collections::HashSet<usize>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            host.evict(textures);
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the host heap behind the title heap at `heap` while that
/// heap cannot be released; None if it is gone or has no host heap.
#[cfg(windows)]
pub(crate) fn with_host<R>(heap: usize, f: impl FnOnce(&host::HostHeap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == heap) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped, which waits
    // for the lock we hold).
    let host = unsafe { &*(heap as *const Heap) }.host.get()?.as_ref()?;
    Some(f(host))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
pub(crate) fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The native clear command addresses mip 0 of a single-sampled 1D or 2D texture.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_dsv_base_view(&self) -> bool {
        self.described == 0 || (matches!(self.desc[1], 1 | 3) && self.desc[3] == 0)
    }

    /// The mip and array range named by a single-sampled depth attachment.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_dsv_subresource(
        &self,
        dimension: baremetal_formats::texture::Dimension,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize, usize)> {
        use baremetal_formats::texture::Dimension::{Tex1d, Tex2d};
        if samples != 1 || !matches!(dimension, Tex1d | Tex2d) {
            return None;
        }
        if self.described == 0 {
            return Some((0, 0, 1));
        }
        let (mip, first, count) = match (dimension, self.desc) {
            (Tex1d, [_, 1, _, mip, ..]) | (Tex2d, [_, 3, _, mip, ..]) => (mip, 0, 1),
            (Tex1d, [_, 2, _, mip, first, count]) | (Tex2d, [_, 4, _, mip, first, count]) => (mip, first, count),
            _ => return None,
        };
        let available = layers.checked_sub(first)?;
        let count = if count == u32::MAX { available } else { count };
        (count > 0 && count <= available && (mip as usize) < mips)
            .then_some((mip as usize, first as usize, count as usize))
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn writable_dsv_planes(&self) -> u32 {
        if self.described == 0 { 3 } else { !self.desc[2] & 3 }
    }

    /// The format the view names (0: the resource's own).
    #[cfg(target_os = "macos")]
    pub(crate) fn format(&self) -> u32 {
        if self.described == 0 { 0 } else { self.desc[0] }
    }

    /// The mip and slice range a native color attachment can represent. A null description keeps
    /// the existing base attachment. Explicit views must select supported subresources.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_rtv_subresource(
        &self,
        dimension: baremetal_formats::texture::Dimension,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize, usize)> {
        use baremetal_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        if self.described == 0 {
            return Some((0, 0, 1));
        }
        if samples != 1 {
            return None;
        }
        let (mip, slice, count) = match self.desc {
            // D3D12_RTV_DIMENSION_TEXTURE1D / TEXTURE1DARRAY.
            [_, 2, mip, ..] if dimension == Tex1d => (mip, 0, 1),
            [_, 3, mip, slice, 1, _] if dimension == Tex1d => (mip, slice, 1),
            // TEXTURE2D / TEXTURE2DARRAY. The native attachment uses plane zero.
            [_, 4, mip, 0, ..] if dimension == Tex2d => (mip, 0, 1),
            [_, 5, mip, slice, 1, 0] if dimension == Tex2d => (mip, slice, 1),
            [_, 5, mip, slice, count, 0]
                if dimension == Tex2d && baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS) =>
            {
                let available = layers.checked_sub(slice)?;
                let count = if count == u32::MAX { available } else { count };
                if count == 0 || count > available {
                    return None;
                }
                (mip, slice, count)
            }
            // A 3D RTV based at mip 0 and W slice 0 keeps the existing base-plane attachment.
            [_, 8, 0, 0, size, _]
                if dimension == Tex3d && (size == u32::MAX || (1..=layers).contains(&size)) =>
            {
                (0, 0, 1)
            }
            _ => return None,
        };
        (slice < layers && (mip as usize) < mips).then_some((mip as usize, slice as usize, count as usize))
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        words[0] = crate::resource::pc_format(words[0]);
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is [`VIEW_TAG`] and two words, `i` and `generation` (kept by the host as one 64-bit
/// key per slot). The top two bits of `generation` name the payload kind of the remaining 62 bits:
/// - `0`: entry `i` of [`Views`] at `generation`;
/// - [`CONSTANT`]: an inline constant buffer view (address and size);
/// - [`PLACED`]: a view of placed memory (its 40-bit title address and 22-bit interned [`Shape`]).
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits and above 0.
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record (47-bit VA); the 15 bits above them
/// encode its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record (below 1 TiB); the 22 bits above them name its
/// interned [`Shape`].
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A placed view without its address: `(unordered, resource_desc, view_words_without_address)`.
type Shape = (bool, [u32; 14], [u32; 14]);

fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// Inline record words for `View::Constant(address, size)`, or `None` when the address exceeds 47
/// bits or `size >= 16 KiB` is either unaligned to 256 bytes or `>= 4 MiB` (falling back to a
/// table entry).
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

fn constant_of(i: u32, generation: u32) -> View {
    let bits = payload(i, generation);
    let code = (bits >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 {
        code
    } else {
        (code & 0x3fff) << 8
    };
    View::Constant(bits & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

const HASH_K0: u64 = 0xa076_1d64_78bd_642f;
const HASH_K1: u64 = 0xe703_7ed1_a0b4_28db;
const HASH_K2: u64 = 0x8ebc_6af0_9c88_c6e3;
const HASH_K3: u64 = 0x5899_65cc_7537_4cc3;

#[inline]
fn fold_mul(a: u64, b: u64) -> u64 {
    let wide = u128::from(a) * u128::from(b);
    (wide as u64) ^ ((wide >> 64) as u64)
}

/// Precomputed 64-bit word-level hash of a placed view's [`Shape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ShapeKey(u64);

impl ShapeKey {
    /// Hashes `shape` field-by-field (`shape.0`, `shape.1`, `shape.2`) without reading padding bytes.
    #[inline]
    fn of(shape: &Shape) -> Self {
        let mut acc = fold_mul(u64::from(shape.0) ^ HASH_K0, HASH_K1);
        for &[lo, hi] in shape.1.as_chunks::<2>().0 {
            let word = u64::from(lo) | (u64::from(hi) << 32);
            acc = fold_mul(acc ^ word, HASH_K2);
        }
        for &[lo, hi] in shape.2.as_chunks::<2>().0 {
            let word = u64::from(lo) | (u64::from(hi) << 32);
            acc = fold_mul(acc ^ word, HASH_K3);
        }
        Self(fold_mul(acc ^ HASH_K0, HASH_K1))
    }
}

/// Pass-through hasher for already-mixed 64-bit keys ([`ShapeKey`]).
#[derive(Default)]
struct IdentityHash(u64);

impl std::hash::Hasher for IdentityHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = ViewHash(self.0);
        h.write(bytes);
        self.0 = h.finish();
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

/// Word-level hasher for [`View`] and resource-pointer keys.
#[derive(Default)]
struct ViewHash(u64);

impl ViewHash {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = fold_mul(self.0 ^ word ^ HASH_K1, HASH_K2);
    }
}

impl std::hash::Hasher for ViewHash {
    #[inline]
    fn finish(&self) -> u64 {
        fold_mul(self.0 ^ HASH_K0, HASH_K3)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut state = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            let word = u64::from_le_bytes(chunk);
            state = fold_mul(state ^ word ^ HASH_K1, HASH_K2);
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (shift, &byte) in rem.iter().enumerate() {
                tail |= u64::from(byte) << (shift * 8);
            }
            state = fold_mul(state ^ tail ^ HASH_K1, HASH_K3);
        }
        self.0 = fold_mul(state ^ (bytes.len() as u64).wrapping_add(HASH_K1), HASH_K0);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type ShapeMap<V> =
    std::collections::HashMap<ShapeKey, V, std::hash::BuildHasherDefault<IdentityHash>>;
type ViewMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<ViewHash>>;

#[repr(align(64))]
struct CacheAlignedU32(std::sync::atomic::AtomicU32);

type ShapeSlab<const SLAB_LEN: usize> =
    [std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>; SLAB_LEN];

fn alloc_slab<const SLAB_LEN: usize>() -> *mut ShapeSlab<SLAB_LEN> {
    let mut vec = Vec::with_capacity(SLAB_LEN);
    vec.resize_with(SLAB_LEN, || {
        std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit())
    });
    let boxed: Box<ShapeSlab<SLAB_LEN>> = vec
        .into_boxed_slice()
        .try_into()
        .expect("slab length matches SLAB_LEN");
    Box::into_raw(boxed)
}

/// Wait-free append-only segmented arena of placed-view [`Shape`]s.
///
/// Readers load `published` with `Acquire` and index directly into fixed-size heap slabs without
/// taking any lock or performing atomic writes.
struct ShapeArenaCore<const SLAB_BITS: u32, const SLAB_LEN: usize, const MAX_SLABS: usize> {
    published: CacheAlignedU32,
    slabs: [std::sync::atomic::AtomicPtr<ShapeSlab<SLAB_LEN>>; MAX_SLABS],
}

impl<const SLAB_BITS: u32, const SLAB_LEN: usize, const MAX_SLABS: usize>
    ShapeArenaCore<SLAB_BITS, SLAB_LEN, MAX_SLABS>
{
    const CAPACITY: usize = SLAB_LEN * MAX_SLABS;
    const SLAB_MASK: usize = SLAB_LEN - 1;

    const fn new() -> Self {
        assert!(SLAB_BITS < usize::BITS);
        assert!(SLAB_LEN > 0 && SLAB_LEN == (1usize << SLAB_BITS));
        assert!(MAX_SLABS > 0);
        assert!(matches!(
            SLAB_LEN.checked_mul(MAX_SLABS),
            Some(c) if c <= u32::MAX as usize
        ));
        Self {
            published: CacheAlignedU32(std::sync::atomic::AtomicU32::new(0)),
            slabs: [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; MAX_SLABS],
        }
    }

    #[inline]
    fn published(&self) -> u32 {
        self.published.0.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    fn get(&self, idx: u32) -> Option<Shape> {
        if idx >= self.published() {
            return None;
        }
        let slab_idx = (idx as usize) >> SLAB_BITS;
        let slot_idx = (idx as usize) & Self::SLAB_MASK;
        let ptr = self.slabs[slab_idx].load(std::sync::atomic::Ordering::Acquire);
        debug_assert!(!ptr.is_null());
        // SAFETY: `idx < published` (`Acquire`, paired with `Release` in `push_exclusive`)
        // guarantees `slabs[slab_idx]` was allocated and stored before `published` advanced, and
        // `slot_idx` was initialized and stays immutable for the lifetime of `self`. Raw slot
        // projection avoids creating a slice reference overlapping concurrent writes at slots
        // `>= published`.
        Some(unsafe {
            let cell = ptr
                .cast::<std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>>()
                .add(slot_idx);
            std::cell::UnsafeCell::raw_get(cell).read().assume_init()
        })
    }

    /// Appends `shape` and publishes it to wait-free readers.
    ///
    /// # Safety
    /// The caller must hold exclusive writer access to this arena.
    unsafe fn push_exclusive(&self, shape: Shape) -> Option<u32> {
        let at = self.published.0.load(std::sync::atomic::Ordering::Relaxed);
        if at as usize >= Self::CAPACITY {
            return None;
        }
        let slab_idx = (at as usize) >> SLAB_BITS;
        let slot_idx = (at as usize) & Self::SLAB_MASK;
        let mut ptr = self.slabs[slab_idx].load(std::sync::atomic::Ordering::Relaxed);
        if ptr.is_null() {
            ptr = alloc_slab::<SLAB_LEN>();
            self.slabs[slab_idx].store(ptr, std::sync::atomic::Ordering::Release);
        }
        // SAFETY: `ptr` points to a live `ShapeSlab<SLAB_LEN>`, `slot_idx < SLAB_LEN`, the caller
        // holds exclusive write access, and readers only ever read slots `< published` (`<= at`).
        unsafe {
            let cell = ptr
                .cast::<std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>>()
                .add(slot_idx);
            std::cell::UnsafeCell::raw_get(cell).write(std::mem::MaybeUninit::new(shape));
        }
        self.published
            .0
            .store(at + 1, std::sync::atomic::Ordering::Release);
        Some(at)
    }
}

impl<const SLAB_BITS: u32, const SLAB_LEN: usize, const MAX_SLABS: usize> Drop
    for ShapeArenaCore<SLAB_BITS, SLAB_LEN, MAX_SLABS>
{
    fn drop(&mut self) {
        for slab in &mut self.slabs {
            let ptr = *slab.get_mut();
            if !ptr.is_null() {
                // SAFETY: every non-null slab pointer came from `Box::into_raw` in `alloc_slab`,
                // and `&mut self` guarantees exclusive access.
                drop(unsafe { Box::from_raw(ptr) });
            }
        }
    }
}

type ShapeArena = ShapeArenaCore<11, 2048, 2048>;
const _: () = assert!(ShapeArena::CAPACITY == SHAPES);

/// Every distinct table-backed view in use; resource-backed views live as long as their resource
/// and advance their generation within `1..=GENERATIONS` when freed, while most constant buffer
/// and placed-memory views are encoded inline via [`constant_words`] and [`placed_words`].
/// Resource-less table entries idle past [`IDLE`] frames once above [`KEEP`] are swept by
/// [`Views::sweep`] (#668).
struct Views {
    /// Each entry's view.
    list: Vec<View>,
    /// Each entry's generation, kept separate from `list` so batch liveness scans touch packed
    /// 4-byte generations instead of full [`View`] records.
    current: Vec<u32>,
    index: ViewMap<View, u32>,
    /// Entries naming each resource.
    by_resource: ViewMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Each entry's last frame recorded or looked up ([`FREED`]: freed by [`Views::sweep`]).
    used: Vec<std::sync::atomic::AtomicU64>,
    /// The frame of the last [`Views::sweep`].
    swept: u64,
    /// Primary arena index by 64-bit [`ShapeKey`].
    shape_index: ShapeMap<u32>,
    /// Overflow chain for distinct shapes sharing a 64-bit [`ShapeKey`].
    shape_collisions: ShapeMap<Vec<u32>>,
}

/// Entries kept before idle views without a resource are freed: a title with fewer never loses one.
const KEEP: usize = 1 << 16;
/// Frames a view without a resource may go unseen (not recorded, looked up or held by a heap
/// slot) before it is freed (#668).
const IDLE: u64 = 8;
const FREED: u64 = u64::MAX;
/// The frame [`record`] last offered a sweep in.
static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Approximate count of live table-backed entries so inline records skip sweep work cleanly.
static LIVE_TABLE_ENTRIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn next_generation(generation: u32) -> u32 {
    if generation >= GENERATIONS {
        1
    } else {
        generation + 1
    }
}

impl Views {
    const fn new() -> Self {
        Self {
            list: Vec::new(),
            current: Vec::new(),
            index: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            by_resource: std::collections::HashMap::with_hasher(
                std::hash::BuildHasherDefault::new(),
            ),
            free: Vec::new(),
            used: Vec::new(),
            swept: 0,
            shape_index: std::collections::HashMap::with_hasher(
                std::hash::BuildHasherDefault::new(),
            ),
            shape_collisions: std::collections::HashMap::with_hasher(
                std::hash::BuildHasherDefault::new(),
            ),
        }
    }

    /// Entry `i` was recorded or looked up in this frame.
    fn touch(&self, i: u32) {
        if let Some(used) = self.used.get(i as usize) {
            used.store(crate::frame::current(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn known_shape<const SLAB_BITS: u32, const SLAB_LEN: usize, const MAX_SLABS: usize>(
        &self,
        shapes: &ShapeArenaCore<SLAB_BITS, SLAB_LEN, MAX_SLABS>,
        key: ShapeKey,
        shape: &Shape,
    ) -> Option<u32> {
        let &first = self.shape_index.get(&key)?;
        if shapes.get(first).as_ref() == Some(shape) {
            return Some(first);
        }
        let extra = self.shape_collisions.get(&key)?;
        extra
            .iter()
            .copied()
            .find(|&at| shapes.get(at).as_ref() == Some(shape))
    }

    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        self.touch(i);
        Some([i, self.current[i as usize]])
    }

    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize] = view.clone();
                        i
                    }
                    None => {
                        self.list.push(view.clone());
                        self.current.push(1);
                        self.used.push(std::sync::atomic::AtomicU64::new(0));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        self.touch(i);
        LIVE_TABLE_ENTRIES.store(
            self.list.len() - self.free.len(),
            std::sync::atomic::Ordering::Relaxed,
        );
        [i, self.current[i as usize]]
    }

    /// Frees the entries of views without a resource object idle for [`IDLE`] frames, once a
    /// frame, when the table holds more than [`KEEP`]. First marks every table-backed entry whose
    /// current record a slot of `heaps` holds as seen now; frees nothing if a heap can't be read.
    fn sweep(&mut self, now: u64, heaps: &[(u64, u64, bool, usize, bool)]) {
        if now == self.swept || self.list.len() - self.free.len() <= KEEP {
            return;
        }
        self.swept = now;
        for &(start, end, samplers, ..) in heaps {
            #[cfg(target_os = "macos")]
            if !crate::native::readable(start, end - start) {
                return;
            }
            let step = if samplers { 16 } else { 32 };
            for slot in (start..end).step_by(step) {
                // SAFETY: the heap's memory is readable, and held (not released) by the caller.
                let [tag, i, generation] = unsafe { (slot as *const [u32; 3]).read_unaligned() };
                if tag == VIEW_TAG
                    && (generation >> KIND_SHIFT) == 0
                    && self.current.get(i as usize) == Some(&generation)
                {
                    self.used[i as usize].store(now, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let before = self.free.len();
        for (i, view) in self.list.iter().enumerate() {
            let used = self.used[i].load(std::sync::atomic::Ordering::Relaxed);
            if used == FREED || now.saturating_sub(used) < IDLE || view.resources() != [0, 0] {
                continue;
            }
            self.index.remove(view);
            self.current[i] = next_generation(self.current[i]);
            self.used[i].store(FREED, std::sync::atomic::Ordering::Relaxed);
            self.free.push(i as u32);
        }
        LIVE_TABLE_ENTRIES.store(
            self.list.len() - self.free.len(),
            std::sync::atomic::Ordering::Relaxed,
        );
        if now.is_multiple_of(64) {
            let (entries, live) = (self.list.len(), self.list.len() - self.free.len());
            let freed = self.free.len() - before;
            tracing::info!(target: "baremetal_gpu::views", entries, live, freed, "view table swept");
        }
    }
}

struct ViewRegistryCore<const SLAB_BITS: u32, const SLAB_LEN: usize, const MAX_SLABS: usize> {
    shapes: ShapeArenaCore<SLAB_BITS, SLAB_LEN, MAX_SLABS>,
    state: std::sync::RwLock<Views>,
}

type ViewRegistry = ViewRegistryCore<11, 2048, 2048>;

static VIEWS: ViewRegistry = ViewRegistry::new();

impl<const SLAB_BITS: u32, const SLAB_LEN: usize, const MAX_SLABS: usize>
    ViewRegistryCore<SLAB_BITS, SLAB_LEN, MAX_SLABS>
{
    const fn new() -> Self {
        assert!(ShapeArenaCore::<SLAB_BITS, SLAB_LEN, MAX_SLABS>::CAPACITY <= SHAPES);
        Self {
            shapes: ShapeArenaCore::new(),
            state: std::sync::RwLock::new(Views::new()),
        }
    }

    #[inline]
    fn read_state(&self) -> std::sync::RwLockReadGuard<'_, Views> {
        self.state.read().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn write_state(&self) -> std::sync::RwLockWriteGuard<'_, Views> {
        self.state.write().unwrap_or_else(|e| e.into_inner())
    }

    fn intern_shape(&self, shape: Shape) -> Option<u32> {
        let key = ShapeKey::of(&shape);
        self.intern_shape_with_key(shape, key)
    }

    fn intern_shape_with_key(&self, shape: Shape, key: ShapeKey) -> Option<u32> {
        if let Some(at) = self.read_state().known_shape(&self.shapes, key, &shape) {
            return Some(at);
        }
        let mut views = self.write_state();
        if let Some(at) = views.known_shape(&self.shapes, key, &shape) {
            return Some(at);
        }
        // SAFETY: `self.state`'s exclusive write lock serializes all writers to `self.shapes`.
        let at = unsafe { self.shapes.push_exclusive(shape) }?;
        match views.shape_index.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(at);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                views.shape_collisions.entry(key).or_default().push(at);
            }
        }
        Some(at)
    }

    #[inline]
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let bits = payload(i, generation);
        let address = bits & ((1 << PLACED_ADDRESS_BITS) - 1);
        let (unordered, resource, rest) = self.shapes.get((bits >> PLACED_ADDRESS_BITS) as u32)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    #[inline]
    fn view_at(&self, i: u32, generation: u32) -> Option<View> {
        match generation >> KIND_SHIFT {
            0 => {
                let views = self.read_state();
                if views.current.get(i as usize) != Some(&generation) {
                    return None;
                }
                views.touch(i);
                views.list.get(i as usize).cloned()
            }
            CONSTANT => Some(constant_of(i, generation)),
            PLACED => self.placed_of(i, generation),
            _ => None,
        }
    }

    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    fn views_current(&self, records: &[[u32; 3]]) -> Vec<bool> {
        let published = self.shapes.published();
        let needs_table = records
            .iter()
            .any(|&[tag, _, generation]| tag == VIEW_TAG && (generation >> KIND_SHIFT) == 0);
        if !needs_table {
            return records
                .iter()
                .map(|&[tag, i, generation]| {
                    tag == VIEW_TAG
                        && match generation >> KIND_SHIFT {
                            CONSTANT => true,
                            PLACED => {
                                ((payload(i, generation) >> PLACED_ADDRESS_BITS) as u32) < published
                            }
                            _ => false,
                        }
                })
                .collect();
        }
        let views = self.read_state();
        let published = self.shapes.published();
        records
            .iter()
            .map(|&[tag, i, generation]| {
                tag == VIEW_TAG
                    && match generation >> KIND_SHIFT {
                        0 => {
                            let current = views.current.get(i as usize) == Some(&generation);
                            if current {
                                views.touch(i);
                            }
                            current
                        }
                        CONSTANT => true,
                        PLACED => {
                            ((payload(i, generation) >> PLACED_ADDRESS_BITS) as u32) < published
                        }
                        _ => false,
                    }
            })
            .collect()
    }

    fn views_of(&self, records: &[[u32; 3]]) -> Vec<Option<View>> {
        let needs_table = records
            .iter()
            .any(|&[tag, _, generation]| tag == VIEW_TAG && (generation >> KIND_SHIFT) == 0);
        if !needs_table {
            return records
                .iter()
                .map(|&[tag, i, generation]| {
                    (tag == VIEW_TAG).then(|| match generation >> KIND_SHIFT {
                        CONSTANT => Some(constant_of(i, generation)),
                        PLACED => self.placed_of(i, generation),
                        _ => None,
                    })?
                })
                .collect();
        }
        let views = self.read_state();
        records
            .iter()
            .map(|&[tag, i, generation]| {
                if tag != VIEW_TAG {
                    return None;
                }
                match generation >> KIND_SHIFT {
                    0 => {
                        if views.current.get(i as usize) != Some(&generation) {
                            return None;
                        }
                        views.touch(i);
                        views.list.get(i as usize).cloned()
                    }
                    CONSTANT => Some(constant_of(i, generation)),
                    PLACED => self.placed_of(i, generation),
                    _ => None,
                }
            })
            .collect()
    }

    fn inline_words_for(&self, view: &View) -> Option<[u32; 2]> {
        match view {
            View::Constant(address, size) => constant_words(*address, *size),
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0
                    && let Some(at) = self.intern_shape(shape)
                {
                    return Some(placed_words(at, address));
                }
                None
            }
            _ => None,
        }
    }

    #[cfg(test)]
    fn words_for(&self, view: View) -> [u32; 2] {
        if let Some(words) = self.inline_words_for(&view) {
            return words;
        }
        if let Some(words) = self.read_state().entry_of(&view) {
            return words;
        }
        self.write_state().entry(view)
    }

    fn forget(&self, resource: usize) {
        let mut views = self.write_state();
        let Some(entries) = views.by_resource.remove(&resource) else {
            return;
        };
        for i in entries {
            let view = views.list[i as usize].clone();
            let generation = views.current[i as usize];
            // Entries freed through a view's other resource may hold another view by now.
            if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
                continue;
            }
            views.index.remove(&view);
            // Wrap within `1..=GENERATIONS` so a recycled entry never sets `0` or spills into the
            // top two kind bits.
            views.current[i as usize] = next_generation(generation);
            views.used[i as usize].store(FREED, std::sync::atomic::Ordering::Relaxed);
            // The view's other resource (a counter) keeps a stale entry, which `forget` of that
            // resource skips.
            views.free.push(i);
        }
        LIVE_TABLE_ENTRIES.store(
            views.list.len() - views.free.len(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }
}

/// What [`record`] captured of a newly created view for the native host to realize before
/// mirroring it, without re-reading the descriptor slot (which the title may reuse as a staging
/// slot before a deferred queue is drained).
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(crate) enum CreatedRealize {
    Nothing,
    Placed(u64, [u32; 14]),
    Object(usize),
}

#[cfg(target_os = "macos")]
pub(crate) fn view_realize(view: &View) -> CreatedRealize {
    match view {
        View::Placed(_, res, d) if res[0] > 1 => {
            CreatedRealize::Placed(u64::from(d[10]) | u64::from(d[11]) << 32, *res)
        }
        View::Shader(r, _) | View::Unordered(r, ..) => CreatedRealize::Object(*r),
        _ => CreatedRealize::Nothing,
    }
}

pub(crate) fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    if crate::kit::on() {
        kit_view(&view);
    }
    #[cfg(target_os = "macos")]
    let realize = view_realize(&view);
    let words = if let Some([i, generation]) = VIEWS.inline_words_for(&view) {
        [VIEW_TAG, i, generation]
    } else {
        let now = crate::frame::current();
        let need_sweep = LIVE_TABLE_ENTRIES.load(std::sync::atomic::Ordering::Relaxed) > KEEP
            && SWEPT.swap(now, std::sync::atomic::Ordering::Relaxed) != now;
        let [i, generation] = if !need_sweep
            && let Some(existing) = VIEWS.read_state().entry_of(&view)
        {
            existing
        } else {
            // The heaps' lock before the view table's: releasing a heap takes them in that order.
            #[cfg(target_os = "macos")]
            let heaps = need_sweep.then(crate::native::glue::shader_heaps);
            let mut views = VIEWS.write_state();
            if need_sweep {
                #[cfg(target_os = "macos")]
                if let Some(heaps) = heaps {
                    views.sweep(now, &heaps);
                }
                #[cfg(not(target_os = "macos"))]
                views.sweep(now, &[]);
            }
            views.entry(view)
        };
        [VIEW_TAG, i, generation]
    };
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
    #[cfg(windows)]
    mirror(handle);
    #[cfg(target_os = "macos")]
    {
        let mut record = [0u8; 12];
        record[..4].copy_from_slice(&words[0].to_ne_bytes());
        record[4..8].copy_from_slice(&words[1].to_ne_bytes());
        record[8..12].copy_from_slice(&words[2].to_ne_bytes());
        crate::native::glue::mirror_created(handle, record, realize);
    }
}

/// A shader-visible heap's descriptor memory: its start, whether it holds samplers, and its
/// descriptor count (`None` for other heap types).
#[cfg(target_os = "macos")]
pub(crate) fn span(this: This) -> Option<(u64, bool, usize)> {
    let h = heap(this);
    matches!(h.desc.kind, VIEWS_KIND | SAMPLERS).then(|| (h.start, h.samplers(), h.desc.count as usize))
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    VIEWS.forget(resource);
}

/// `f` over the view table's entries, its free count, and inline placed shapes under its lock
/// (the memory trace, `native::textures::memory_trace`).
#[cfg(target_os = "macos")]
pub(crate) fn with_views<R>(f: impl FnOnce(&[View], usize, usize) -> R) -> R {
    let views = VIEWS.read_state();
    f(&views.list, views.free.len(), VIEWS.shapes.published() as usize)
}

/// The view the record words `i` and `generation` name, if `generation` is still current.
#[cfg(windows)]
fn view_at(i: u32, generation: u32) -> Option<View> {
    VIEWS.view_at(i, generation)
}

/// For each record (tag, index, generation): whether it names a view that
/// is current, as [`view_at`] would find it (one shared lock at most).
#[cfg(windows)]
fn views_current(records: &[[u32; 3]]) -> Vec<bool> {
    VIEWS.views_current(records)
}

/// For each record (tag, index, generation): the view it names if that is current, as [`view`]
/// would find it at the record's slot (one shared lock at most).
pub(crate) fn views_of(records: &[[u32; 3]]) -> Vec<Option<View>> {
    VIEWS.views_of(records)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
    view_record(record)
}

/// [`view`] without a copy of table-backed views: `f` reads them in place under the view table's
/// read lock, and decodes inline CBV/placed records without locking.
#[cfg(target_os = "macos")]
pub(crate) fn with_view<R>(handle: u64, f: impl FnOnce(Option<&View>) -> R) -> R {
    if handle == 0 {
        return f(None);
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
    let [tag, i, generation] = std::array::from_fn(|n| {
        u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
    });
    if tag != VIEW_TAG {
        return f(None);
    }
    match generation >> KIND_SHIFT {
        CONSTANT => {
            let v = constant_of(i, generation);
            f(Some(&v))
        }
        PLACED => f(VIEWS.placed_of(i, generation).as_ref()),
        0 => f(view_records().get(record).ok().as_deref()),
        _ => f(None),
    }
}

/// The view table, read-locked: the views of many records (a bound table's) are read in place under
/// one shared lock. Dropped before anything that can record or forget a view.
pub(crate) struct ViewRecords(std::sync::RwLockReadGuard<'static, Views>);

/// Why a record names no view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordError {
    /// Twelve zero bytes.
    Empty,
    /// Not a view record.
    Foreign,
    /// A record of a view whose resource was released since.
    Stale,
}

pub(crate) fn view_records() -> ViewRecords {
    #[cfg(test)]
    VIEW_LOCKS.with(|n| n.set(n.get() + 1));
    ViewRecords(VIEWS.read_state())
}

#[cfg(test)]
thread_local! {
    /// Locks of the view table this thread took to decode records ([`view_records`]).
    pub(crate) static VIEW_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl ViewRecords {
    /// The view `record` (tag, index, generation) names, if it is current.
    pub(crate) fn get(&self, record: [u8; 12]) -> Result<std::borrow::Cow<'_, View>, RecordError> {
        let [tag, i, generation] = std::array::from_fn(|n| {
            u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
        });
        if tag != VIEW_TAG {
            return Err(if record == [0; 12] { RecordError::Empty } else { RecordError::Foreign });
        }
        match generation >> KIND_SHIFT {
            0 => {
                let view = self.0.list.get(i as usize).ok_or(RecordError::Stale)?;
                if self.0.current.get(i as usize) != Some(&generation) {
                    return Err(RecordError::Stale);
                }
                self.0.touch(i);
                Ok(std::borrow::Cow::Borrowed(view))
            }
            CONSTANT => Ok(std::borrow::Cow::Owned(constant_of(i, generation))),
            PLACED => VIEWS
                .placed_of(i, generation)
                .map(std::borrow::Cow::Owned)
                .ok_or(RecordError::Stale),
            _ => Err(RecordError::Stale),
        }
    }
}

/// Decode the exact record already read by a native table scan. Re-reading the title's slot
/// here could pair a newer view with the older bytes saved in its mirror stamp.
pub(crate) fn view_record(record: [u8; 12]) -> Option<View> {
    let [tag, i, generation] = std::array::from_fn(|n| {
        u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
    });
    (tag == VIEW_TAG).then(|| VIEWS.view_at(i, generation)).flatten()
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// `BAREMETAL_TRACE_KIT`: a buffer view with the console's strided-typed flag (2), whose element
/// count the kit says is a byte offset there; a placed shader-resource view with an image format
/// (word 12) of its own.
fn kit_view(view: &View) {
    const BUFFER: u32 = 1;
    const STRIDED_TYPED: u32 = 2;
    // Format, first element, count, stride, flags.
    let srv = |d: &[u32]| (d[0], u64::from(d[4]) | u64::from(d[5]) << 32, d[6], d[7], d[8]);
    let uav = |d: &[u32]| (d[0], u64::from(d[2]) | u64::from(d[3]) << 32, d[4], d[5], d[8]);
    let buffer = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => Some(srv(d)),
        View::Placed(false, _, d) if d[1] == BUFFER => Some(srv(d)),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => Some(uav(d)),
        View::Placed(true, _, d) if d[1] == BUFFER => Some(uav(d)),
        _ => None,
    };
    if let Some((format, first, count, stride, flags)) = buffer
        && flags & STRIDED_TYPED != 0
    {
        let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        crate::kit::note("strided typed buffer view:", || {
            format!("uav {unordered} format {format} stride {stride} elements {count} first {first} flags {flags:#x}")
        });
    }
    if let View::Placed(false, _, d) = view
        && d[12] != 0
    {
        crate::kit::note("placed view image format:", || format!("format {} dimension {} image format {:#x}", d[0], d[1], d[12]));
    }
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    if let Some(range) = copy_range(count, dst, src, kind) {
        #[cfg(target_os = "macos")]
        if matches!(kind, VIEWS_KIND | SAMPLERS) {
            crate::native::glue::mirror_copied_ranges(&[range]);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = range;
    }
}

/// Copy title bytes immediately; callers batch native mirrors after all their ranges are copied.
fn copy_range(count: u32, dst: u64, src: u64, kind: u32) -> Option<(u64, u32, u64)> {
    let step = increment(kind).map(u64::from)?;
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return Some((dst, count, step));
    }
    None
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    let mut mirrored = Vec::new();
    'ranges: for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { break 'ranges };
                (to, room) = next;
            }
            let n = left.min(room);
            if let Some(range) = copy_range(n, to, from, kind) { mirrored.push(range); }
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
    #[cfg(target_os = "macos")]
    if matches!(kind, VIEWS_KIND | SAMPLERS) {
        crate::native::glue::mirror_copied_ranges(&mirrored);
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(target_os = "macos")]
    if visible {
        crate::native::glue::heap_created(start, desc.kind == SAMPLERS, desc.count as usize, !placed);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

/// A shader-visible view (or sampler) heap of `count` descriptors the heap allocates.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_heap(samplers: bool, count: u32) -> This {
    /// What newer titles pass: the description, then (no) memory of their own.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let extended = Extended(
        HeapDesc {
            kind: u32::from(samplers),
            count,
            flags: SHADER_VISIBLE,
            nodes: 0,
        },
        Placement {
            address: 0,
            size: 0,
        },
    );
    let mut out = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut out),
        crate::object::S_OK
    );
    out
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_with::<Heap>(this, |_| {
        #[cfg(target_os = "macos")]
        if let Some((start, ..)) = span(this) {
            crate::native::glue::heap_released(start);
        }
    })
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table::new("descriptor_heap", f)
};

/// A texture view's console image descriptor dwords 0-3 as far as its size
/// goes: width - 1 and height - 1 of the resource's level 0 (dword 1 bits
/// 30-31, dword 2 bits 0-13 and 14-29), dword 3 an identity swizzle, the
/// view's first and last level (bits 12-15, 16-19) and the image type (bits
/// 28-31). `None` for buffers and samplers.
// shortcut: the format and tiling fields read 0 (no translated shader
// reads them: the shader refuses such reads where it can tell), the address
// is the view's in title memory, and the swizzle is the identity whatever
// the view's component mapping.
pub(crate) fn texture_words(view: &View) -> Option<[u32; 8]> {
    let (resource, desc, unordered, at) = match view {
        View::Shader(r, desc) => (
            crate::resource::texture_desc(*r as crate::object::This)?,
            *desc,
            false,
            texture_memory(*r as crate::object::This)?,
        ),
        View::Unordered(r, _, desc) => (
            crate::resource::texture_desc(*r as crate::object::This)?,
            *desc,
            true,
            texture_memory(*r as crate::object::This)?,
        ),
        View::Placed(unordered, resource, desc) if resource[0] != 1 => (
            *resource,
            desc[..10].try_into().ok(),
            *unordered,
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
        ),
        _ => return None,
    };
    Some(image_words(&resource, desc.as_ref(), unordered, at))
}

/// A texture's title address: where the view's bytes are.
pub(crate) fn texture_memory(at: crate::object::This) -> Option<u64> {
    Some(crate::resource::texture_memory(at)?.0 as u64)
}

/// [`texture_words`] of a texture of resource description `resource` (as
/// words) at title address `at` through a view of description `desc` (none:
/// the resource's own).
pub(crate) fn image_words(
    resource: &[u32; 14],
    desc: Option<&[u32; 10]>,
    unordered: bool,
    at: u64,
) -> [u32; 8] {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let height = resource[6];
    let (depth, mips) = (resource[7] & 0xFFFF, resource[7] >> 16);
    let (samples, dimension) = (resource[9], resource[0]);
    // Mip count 0: the whole chain.
    let deepest = if dimension == 4 { depth } else { 1 };
    let chain = 64 - (width.max(u64::from(height)).max(u64::from(deepest)) | 1).leading_zeros();
    let mips = if mips == 0 { chain } else { mips };
    // Image types: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    // 14 2D MSAA, 15 2D MSAA array.
    let (ty, first, count) = match desc {
        // Shader and unordered view dimensions number alike up to 3D (8).
        Some(d) => {
            let ty = [0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11].get(d[1] as usize).copied().unwrap_or(0);
            match (unordered, d[1]) {
                (_, 6 | 7) => (ty, 0, 1),
                // In `D3D12_UNORDERED_ACCESS_VIEW_DESC`, `MipSlice` is at word 2 (`d[4]` holds
                // `ArraySize` / `WSize` / 0).
                (true, _) => (ty, d[2], 1),
                (false, _) => (ty, d[4], if d[5] == u32::MAX { mips.saturating_sub(d[4]) } else { d[5] }),
            }
        }
        None => {
            let array = depth > 1;
            let ty = match dimension {
                2 if array => 12,
                2 => 8,
                3 if samples > 1 => 14 + u32::from(array),
                3 => 9 + 4 * u32::from(array),
                _ => 10,
            };
            (ty, 0, if unordered { 1 } else { mips })
        }
    };
    let (w, h) = (width.saturating_sub(1) as u32, height.saturating_sub(1));
    let last = first + count.max(1) - 1;
    [
        at as u32,
        // A host encoding, not the console's word (see the translator's "View addresses"): bit 0
        // says the entry holds a texture, the address high starts one bit up, and bits 30-31 keep
        // the low two bits of the width less one, which the size queries read out of dword 1.
        ((at >> 32) as u32 & 0x7FFF) << 1 | 1 | (w & 3) << 30,
        (w >> 2 & 0x3FFF) | (h & 0xFFFF) << 14,
        0xFAC | (first & 0xF) << 12 | (last & 0xF) << 16 | ty << 28,
        // The array's fields (the translator's "View addresses"): a writable view's array
        // pitch, the last level relative to the first (MAX_MIP) and the tuning value 4.
        0,
        u32::from(unordered) | (count.max(1) - 1) << 4 | 4 << 20,
        0,
        0,
    ]
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{IDLE, VIEWS, View};

    /// A slot's record, as a title copying it as plain bytes would keep it.
    fn record_of(slot: &[u64; 4]) -> [u8; 12] {
        // SAFETY: the slot is 32 bytes.
        unsafe { (slot.as_ptr() as *const [u8; 12]).read_unaligned() }
    }

    /// `frames` frames of 10k new fallback (unaligned > 16 KiB) constant-buffer views each, at
    /// addresses no other test uses; `each` runs at the start of every frame.
    fn churn(frames: u64, mut each: impl FnMut()) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x7a00_0000_0000);
        let mut slot = [0u64; 4];
        for _ in 0..frames {
            crate::frame::advance_for_test();
            each();
            for _ in 0..10_000 {
                let address = NEXT.fetch_add(256, std::sync::atomic::Ordering::Relaxed);
                super::record(slot.as_mut_ptr() as u64, View::Constant(address, 16_385));
            }
        }
    }

    #[test]
    fn views_without_a_resource_stay_bounded_under_churn() {
        churn(30, || ());
        let views = VIEWS.read_state();
        // 300k distinct views were made; only the last IDLE frames' and the kept ones stay.
        assert!(views.list.len() - views.free.len() < 150_000, "{} live entries", views.list.len() - views.free.len());
        assert!(views.list.len() < 200_000, "{} entries", views.list.len());
    }

    #[test]
    fn a_copied_record_of_a_freed_and_reused_entry_reads_null() {
        let mut slot = [0u64; 4];
        let view = View::Constant(0x7900_0000_0000, 16_385);
        super::record(slot.as_mut_ptr() as u64, view.clone());
        let copied = record_of(&slot);
        let i = u32::from_le_bytes(copied[4..8].try_into().unwrap());
        assert_eq!(super::view_record(copied), Some(view.clone()));
        churn(IDLE + 2, || ());
        // Make new views until the freed entry holds one of them.
        let mut other = [0u64; 4];
        let mut address = 0x7800_0000_0000;
        loop {
            address += 256;
            super::record(other.as_mut_ptr() as u64, View::Constant(address, 16_385));
            if !VIEWS.read_state().free.contains(&i) {
                break;
            }
        }
        assert_ne!(VIEWS.read_state().list[i as usize], view, "entry reused");
        assert_eq!(super::view_record(copied), None, "a stale record names no view");
        assert_eq!(super::view(other.as_ptr() as u64), Some(View::Constant(address, 16_385)));
    }

    /// A slot bound every frame through the host's cache-hit path: its record stays in a
    /// shader-visible heap, but nothing records or decodes it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_view_held_by_a_heap_slot_but_never_looked_up_is_never_freed() {
        let heap = super::test_heap(false, 64);
        let (start, ..) = super::span(heap).expect("a shader-visible heap");
        let slot = start + 5 * 32;
        let view = View::Constant(0x7600_0000_0000, 16_385);
        super::record(slot, view.clone());
        // SAFETY: the heap's slot, 32 bytes.
        let held = unsafe { (slot as *const [u8; 12]).read_unaligned() };
        churn(4 * IDLE, || ());
        assert_eq!(super::view_record(held), Some(view));
    }

    #[test]
    fn a_view_looked_up_every_frame_is_never_freed() {
        let mut slot = [0u64; 4];
        let view = View::Constant(0x7700_0000_0000, 16_385);
        super::record(slot.as_mut_ptr() as u64, view.clone());
        let handle = slot.as_ptr() as u64;
        churn(4 * IDLE, || assert_eq!(super::view(handle), Some(view.clone())));
        assert_eq!(super::view(handle), Some(view));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_rtv_preserves_base_3d_views_and_checks_explicit_shapes() {
        use super::{RTV_TAG, RtvRecord};
        use baremetal_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        let explicit = |desc| RtvRecord {
            tag: RTV_TAG,
            described: 1,
            resource: std::ptr::null(),
            desc,
        };
        let whole_volume = explicit([28, 8, 0, 0, u32::MAX, 0]);
        assert_eq!(whole_volume.native_rtv_subresource(Tex3d, 4, 2, 1), Some((0, 0, 1)));
        let base_volume = explicit([28, 8, 0, 0, 4, 0]);
        assert_eq!(base_volume.native_rtv_subresource(Tex3d, 4, 2, 1), Some((0, 0, 1)));
        assert_eq!(base_volume.native_rtv_subresource(Tex3d, 3, 2, 1), None);
        let nonbase_volume = explicit([28, 8, 0, 1, 1, 0]);
        assert_eq!(nonbase_volume.native_rtv_subresource(Tex3d, 4, 2, 1), None);
        let array_1d = explicit([28, 3, 1, 1, 1, 0]);
        assert_eq!(array_1d.native_rtv_subresource(Tex1d, 2, 2, 1), Some((1, 1, 1)));
        assert_eq!(array_1d.native_rtv_subresource(Tex2d, 2, 2, 1), None);
        let texture_2d = explicit([28, 4, 1, 0, 0, 0]);
        assert_eq!(texture_2d.native_rtv_subresource(Tex2d, 1, 2, 4), None);
        assert_eq!(texture_2d.native_rtv_subresource(Tex2d, 2, 2, 1), Some((1, 0, 1)));
    }

    /// Work to run while `make_read` makes the textures of a read slot (the
    /// slot), outside the heaps' lock.
    pub(crate) static WHILE_MAKING: std::sync::Mutex<Option<(u32, Work)>> = std::sync::Mutex::new(None);

    /// The work [`WHILE_MAKING`] runs.
    pub(crate) type Work = Box<dyn FnOnce() + Send>;

    pub(crate) fn while_making(slots: &[u32]) {
        let mut hook = WHILE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
        if hook.as_ref().is_some_and(|(slot, _)| slots.contains(slot))
            && let Some((_, work)) = hook.take()
        {
            drop(hook);
            work();
        }
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// A record the title copies into its shader-visible heap as bytes (no
    /// call) is made on the host at the next sync, and only then.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        let memory = crate::watch::tests::pool(1);
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            // Our record, written where no heap sees it, then copied in.
            let mut elsewhere = [0u64; 2];
            let at = elsewhere.as_mut_ptr() as u64;
            create_sampler(std::ptr::null(), &[21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0], at);
            let slot = memory as u64 + 5 * 16;
            // SAFETY: 16 bytes of each, ours; the heap's page is guarded
            // (our handler opens it).
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, slot as *mut u8, 16) };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5), "made at the sync");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Unregister the placed heap while its backing memory is still live.
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);

        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
    }

    #[test]
    fn image_words_encode_uav_mip_slice_from_word_two() {
        let mut res2d = [0u32; 14];
        res2d[0] = 3; // TEXTURE2D
        res2d[4] = 64;
        res2d[6] = 64;
        res2d[7] = 6 | (7 << 16);

        // RWTexture2D: d[2] = MipSlice (3), d[3] = PlaneSlice (0), d[4] = 0.
        let mut uav2d = [0u32; 10];
        (uav2d[0], uav2d[1], uav2d[2]) = (28, 4, 3);
        let w2d = super::image_words(&res2d, Some(&uav2d), true, 0);
        assert_eq!(((w2d[3] >> 12) & 0xF, (w2d[3] >> 16) & 0xF), (3, 3));

        // RWTexture2DArray: d[2] = MipSlice (2), d[3] = FirstArraySlice (0), d[4] = ArraySize (6).
        let mut uav2d_arr = [0u32; 10];
        (uav2d_arr[0], uav2d_arr[1], uav2d_arr[2], uav2d_arr[4]) = (28, 5, 2, 6);
        let w_arr = super::image_words(&res2d, Some(&uav2d_arr), true, 0);
        assert_eq!(((w_arr[3] >> 12) & 0xF, (w_arr[3] >> 16) & 0xF), (2, 2));

        // RWTexture3D: d[2] = MipSlice (1), d[3] = FirstWSlice (0), d[4] = WSize (u32::MAX).
        let mut res3d = res2d;
        res3d[0] = 4; // TEXTURE3D
        let mut uav3d = [0u32; 10];
        (uav3d[0], uav3d[1], uav3d[2], uav3d[4]) = (28, 8, 1, u32::MAX);
        let w3d = super::image_words(&res3d, Some(&uav3d), true, 0);
        assert_eq!(((w3d[3] >> 12) & 0xF, (w3d[3] >> 16) & 0xF), (1, 1));
    }

    #[test]
    fn inline_constant_and_placed_records_avoid_table_growth() {
        use super::{
            CONSTANT, GENERATIONS, KIND_SHIFT, PLACED, ShapeKey, VIEW_TAG, ViewRegistryCore,
            constant_words, placed_words, record, view,
        };
        let reg = ViewRegistryCore::<4, 16, 4>::new();

        // Small CBV (< 16 KiB) and 256-byte-aligned large CBV (< 4 MiB) stay inline.
        let w_small = reg.words_for(View::Constant(0x12_0000_4080, 16_383));
        let w_aligned = reg.words_for(View::Constant(0x34_0000_9000, 65_536));
        assert_eq!(w_small[1] >> KIND_SHIFT, CONSTANT);
        assert_eq!(w_aligned[1] >> KIND_SHIFT, CONSTANT);
        assert_eq!(reg.view_at(w_small[0], w_small[1]), Some(View::Constant(0x12_0000_4080, 16_383)));
        assert_eq!(reg.view_at(w_aligned[0], w_aligned[1]), Some(View::Constant(0x34_0000_9000, 65_536)));
        assert_eq!(reg.read_state().list.len(), 0);

        // Unaligned >= 16 KiB CBV falls back to a table entry cleanly.
        let w_fallback = reg.words_for(View::Constant(0x1000, 16_385));
        assert_eq!(w_fallback[1] >> KIND_SHIFT, 0);
        assert_eq!(reg.view_at(w_fallback[0], w_fallback[1]), Some(View::Constant(0x1000, 16_385)));
        assert_eq!(reg.read_state().list.len(), 1);

        // Placed views sharing a shape at distinct addresses intern one shape without table growth.
        let res = [3, 0, 0, 0, 64, 0, 64, 1, 28, 0, 0, 0, 0, 0];
        let mut d0 = [0u32; 16];
        (d0[0], d0[10], d0[11]) = (28, 0x2000_0000, 0x10);
        let mut d1 = d0;
        (d1[10], d1[11]) = (0x4000_0000, 0x20);
        let p0 = reg.words_for(View::Placed(false, res, d0));
        let p1 = reg.words_for(View::Placed(false, res, d1));
        assert_eq!(p0[1] >> KIND_SHIFT, PLACED);
        assert_eq!(p1[1] >> KIND_SHIFT, PLACED);
        assert_eq!(reg.shapes.published(), 1);
        assert_eq!(reg.read_state().list.len(), 1);
        assert_eq!(reg.view_at(p0[0], p0[1]), Some(View::Placed(false, res, d0)));
        assert_eq!(reg.view_at(p1[0], p1[1]), Some(View::Placed(false, res, d1)));

        // Unused imports kept cleanly in test scope:
        let _ = (GENERATIONS, ShapeKey::of, VIEW_TAG, constant_words, placed_words, record, view);
    }

    #[test]
    fn recycled_table_generations_wrap_below_kind_bits() {
        use super::{GENERATIONS, VIEWS, forget, record, view};
        let mut slot_mem = [0u64; 4];
        let at = slot_mem.as_mut_ptr() as u64;
        let resource = 0x7788_9900usize;
        record(at, View::Shader(resource, None));
        // SAFETY: `at` points to `slot_mem`.
        let [_, i, _] = unsafe { *(at as *const [u32; 3]) };
        VIEWS.write_state().current[i as usize] = GENERATIONS;

        record(at, View::Shader(resource, None));
        assert_eq!(view(at), Some(View::Shader(resource, None)));
        forget(resource);
        assert_eq!(view(at), None);
        assert_eq!(
            VIEWS.read_state().current[i as usize],
            1,
            "generation wrapped to 1 without entering KIND_SHIFT"
        );
    }

    #[test]
    fn shape_key_collisions_and_views_current_resolve_accurately() {
        use super::{Shape, ShapeKey, VIEW_TAG, ViewRegistryCore, constant_words, placed_words};
        let reg = ViewRegistryCore::<4, 16, 4>::new();
        let shape_a: Shape = (false, [1; 14], [2; 14]);
        let shape_b: Shape = (true, [3; 14], [4; 14]);
        let forced_key = ShapeKey(0x1234_5678_9abc_def0);

        let idx_a = reg.intern_shape_with_key(shape_a, forced_key).unwrap();
        let idx_b = reg.intern_shape_with_key(shape_b, forced_key).unwrap();
        assert_ne!(idx_a, idx_b);
        assert_eq!(reg.intern_shape_with_key(shape_a, forced_key), Some(idx_a));
        assert_eq!(reg.intern_shape_with_key(shape_b, forced_key), Some(idx_b));

        let cbv = constant_words(0x4000, 256).unwrap();
        let placed_ok = placed_words(idx_b, 0x10_0000);
        let placed_oob = placed_words(99, 0x10_0000);
        let table = reg.words_for(View::Shader(0x4242, None));
        let records = [
            [VIEW_TAG, cbv[0], cbv[1]],
            [VIEW_TAG, placed_ok[0], placed_ok[1]],
            [VIEW_TAG, placed_oob[0], placed_oob[1]],
            [VIEW_TAG, table[0], table[1]],
            [0, cbv[0], cbv[1]],
        ];
        assert_eq!(reg.views_current(&records), vec![true, true, false, true, false]);
        assert_eq!(
            reg.views_of(&records).iter().map(Option::is_some).collect::<Vec<_>>(),
            vec![true, true, false, true, false]
        );
        reg.forget(0x4242);
        assert_eq!(reg.views_current(&records), vec![true, true, false, false, false]);
    }

    #[test]
    fn shape_arena_wait_free_reads_across_slab_boundaries() {
        use super::{Shape, ViewRegistryCore};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        const SLAB_LEN: usize = 16;
        const TOTAL: u32 = 80;
        let reg = Arc::new(ViewRegistryCore::<4, SLAB_LEN, 8>::new());
        let start = Arc::new(Barrier::new(3));
        let done = Arc::new(AtomicBool::new(false));

        let make_shape = |id: u32| -> Shape {
            let mut r = [0u32; 14];
            (r[0], r[13]) = (id, !id);
            let mut d = [0u32; 14];
            (d[0], d[13]) = (id.wrapping_mul(0x9e37_79b9), id ^ 0x5a5a_a5a5);
            ((id & 1) != 0, r, d)
        };

        let w_reg = Arc::clone(&reg);
        let w_start = Arc::clone(&start);
        let writer = std::thread::spawn(move || {
            w_start.wait();
            for id in 0..TOTAL {
                assert_eq!(w_reg.intern_shape(make_shape(id)), Some(id));
            }
        });

        let mut readers = Vec::new();
        for _ in 0..2 {
            let r_reg = Arc::clone(&reg);
            let r_start = Arc::clone(&start);
            let r_done = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                r_start.wait();
                while !r_done.load(Ordering::Acquire) {
                    let len = r_reg.shapes.published();
                    for idx in [0, len.saturating_sub(1)] {
                        if idx < len {
                            assert_eq!(r_reg.shapes.get(idx), Some(make_shape(idx)));
                        }
                    }
                }
            }));
        }

        writer.join().unwrap();
        done.store(true, Ordering::Release);
        for reader in readers {
            reader.join().unwrap();
        }
        assert_eq!(reg.shapes.published(), TOTAL);
    }
}
