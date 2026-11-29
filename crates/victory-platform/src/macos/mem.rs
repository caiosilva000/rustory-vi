//! Mach VM implementation of `mem`.

use std::io;

type KernReturn = i32;
type MachPort = u32;

const KERN_SUCCESS: KernReturn = 0;
const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_ANYWHERE: i32 = 1;
const VM_FLAGS_OVERWRITE: i32 = 0x4000;
const VM_INHERIT_NONE: u32 = 2;
const MAP_MEM_NAMED_CREATE: i32 = 0x2_0000;
const VM_REGION_BASIC_INFO_64: i32 = 9;
const VM_REGION_BASIC_INFO_COUNT_64: u32 = 9;

const VM_PROT_READ: i32 = 1;
const VM_PROT_WRITE: i32 = 2;
const VM_PROT_EXECUTE: i32 = 4;

#[repr(C)]
#[derive(Default)]
struct RegionBasicInfo64 {
    protection: i32,
    max_protection: i32,
    inheritance: u32,
    shared: u32,
    reserved: u32,
    offset: u64,
    behavior: i32,
    user_wired_count: u16,
}

unsafe extern "C" {
    static mach_task_self_: MachPort;
    fn mach_vm_allocate(task: MachPort, addr: *mut u64, size: u64, flags: i32) -> KernReturn;
    fn mach_vm_deallocate(task: MachPort, addr: u64, size: u64) -> KernReturn;
    fn mach_vm_protect(task: MachPort, addr: u64, size: u64, max: u32, prot: i32) -> KernReturn;
    #[allow(clippy::too_many_arguments)]
    fn mach_vm_map(
        task: MachPort,
        addr: *mut u64,
        size: u64,
        mask: u64,
        flags: i32,
        object: MachPort,
        offset: u64,
        copy: u32,
        cur: i32,
        max: i32,
        inherit: u32,
    ) -> KernReturn;
    fn mach_make_memory_entry_64(
        task: MachPort,
        size: *mut u64,
        offset: u64,
        permission: i32,
        handle: *mut MachPort,
        parent: MachPort,
    ) -> KernReturn;
    fn mach_vm_region(
        task: MachPort,
        addr: *mut u64,
        size: *mut u64,
        flavor: i32,
        info: *mut RegionBasicInfo64,
        count: *mut u32,
        object: *mut MachPort,
    ) -> KernReturn;
    fn mach_port_deallocate(task: MachPort, name: MachPort) -> KernReturn;
}

fn task() -> MachPort {
    // SAFETY: a process-wide constant set by libSystem at start-up.
    unsafe { mach_task_self_ }
}

fn check(call: &str, kr: KernReturn) -> io::Result<()> {
    if kr == KERN_SUCCESS {
        Ok(())
    } else {
        Err(io::Error::other(format!("{call} failed: kern_return {kr}")))
    }
}

/// Page protection, as the raw `VM_PROT_*` bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Protect(pub u32);

impl Protect {
    pub const NO_ACCESS: Protect = Protect(0);
    pub const READ: Protect = Protect(VM_PROT_READ as u32);
    pub const READ_WRITE: Protect = Protect((VM_PROT_READ | VM_PROT_WRITE) as u32);
    pub const READ_EXECUTE: Protect = Protect((VM_PROT_READ | VM_PROT_EXECUTE) as u32);
    pub const READ_WRITE_EXECUTE: Protect =
        Protect((VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE) as u32);
}

/// The host's VM page size: 4 KiB in an x86-64 process under Rosetta, 16 KiB
/// in a native arm64 one.
pub fn page_size() -> usize {
    // SAFETY: plain libc query.
    unsafe extern "C" {
        fn getpagesize() -> i32;
    }
    // SAFETY: no preconditions.
    unsafe { getpagesize() as usize }
}

/// Alignment of reservations and views: the page size here (Windows: 64 KiB).
pub fn granularity() -> usize {
    page_size()
}

/// Reserves `len` bytes of address space, no access, at `at` exactly if
/// given (failing if anything is mapped there).
///
/// # Safety
/// `at`, if given, must be page aligned; a reservation is the caller's to release.
pub unsafe fn reserve(at: Option<usize>, len: usize) -> io::Result<*mut u8> {
    let mut addr = at.unwrap_or(0) as u64;
    let flags = if at.is_some() {
        VM_FLAGS_FIXED
    } else {
        VM_FLAGS_ANYWHERE
    };
    // SAFETY: allocates fresh address space; FIXED fails rather than overwrites.
    check("mach_vm_allocate", unsafe {
        mach_vm_allocate(task(), &mut addr, len as u64, flags)
    })?;
    // SAFETY: the range was just allocated.
    if let Err(e) = check("mach_vm_protect", unsafe {
        mach_vm_protect(task(), addr, len as u64, 0, 0)
    }) {
        // SAFETY: release the allocation we just made so it does not leak.
        unsafe { mach_vm_deallocate(task(), addr, len as u64) };
        return Err(e);
    }
    Ok(addr as *mut u8)
}

/// Reserves and commits `len` bytes in one step (`at` as for [`reserve`]).
///
/// # Safety
/// As [`reserve`].
pub unsafe fn alloc(at: Option<usize>, len: usize, prot: Protect) -> io::Result<*mut u8> {
    // SAFETY: forwarded from the caller.
    let p = unsafe { reserve(at, len) }?;
    // SAFETY: the reservation just made.
    if let Err(e) = unsafe { commit(p, len, prot) } {
        // SAFETY: as above.
        unsafe { release(p, len) }?;
        return Err(e);
    }
    Ok(p)
}

/// Makes code just written to `[addr, addr + len)` visible to the CPU. Only
/// an arm64 host needs it.
///
/// # Safety
/// The range must be mapped.
pub unsafe fn flush_icache(addr: *mut u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe extern "C" {
            fn sys_icache_invalidate(start: *mut u8, len: usize);
        }
        // SAFETY: forwarded from the caller.
        unsafe { sys_icache_invalidate(addr, len) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (addr, len);
}

/// Makes `[addr, addr + len)` of a reservation usable, zero filled.
///
/// # Safety
/// The range must lie in a reservation of the caller.
pub unsafe fn commit(addr: *mut u8, len: usize, prot: Protect) -> io::Result<()> {
    // SAFETY: forwarded from the caller.
    unsafe { protect(addr, len, prot) }.map(|_| ())
}

/// Sets the protection of a range and returns the first page's previous one.
///
/// # Safety
/// The range must be mapped and owned by the caller.
pub unsafe fn protect(addr: *mut u8, len: usize, prot: Protect) -> io::Result<Protect> {
    let old = query(addr as usize).map_or(Protect::NO_ACCESS, |r| r.protect);
    // The maximum protection is left alone: it only ever shrinks.
    // SAFETY: forwarded from the caller.
    check("mach_vm_protect", unsafe {
        mach_vm_protect(task(), addr as u64, len as u64, 0, prot.0 as i32)
    })?;
    Ok(old)
}

/// Gives the pages back and returns the range to reserved, no access.
///
/// # Safety
/// The range must lie in a reservation of the caller.
pub unsafe fn decommit(addr: *mut u8, len: usize) -> io::Result<()> {
    let mut at = addr as u64;
    // SAFETY: replaces the caller's own pages with fresh no-access ones.
    check("mach_vm_allocate", unsafe {
        mach_vm_allocate(
            task(),
            &mut at,
            len as u64,
            VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
        )
    })?;
    // SAFETY: just allocated.
    check("mach_vm_protect", unsafe {
        mach_vm_protect(task(), at, len as u64, 0, 0)
    })
}

/// Unmaps `[addr, addr + len)`. On Windows the whole reservation starting at
/// `addr` goes, whatever `len`.
///
/// # Safety
/// The range must be the caller's, and not used afterwards.
pub unsafe fn release(addr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: forwarded from the caller.
    check("mach_vm_deallocate", unsafe {
        mach_vm_deallocate(task(), addr as u64, len as u64)
    })
}

/// What is mapped at an address.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub base: usize,
    pub len: usize,
    pub protect: Protect,
}

/// The mapped region containing `addr` (a run of pages with one protection),
/// or `None` if nothing is mapped there.
pub fn query(addr: usize) -> Option<Region> {
    next_region(addr).filter(|r| r.base <= addr)
}

/// Reserves `len` bytes (no access) at the lowest free address that is a
/// multiple of `align` and at or above `lowest`, provided the range ends at
/// or below `highest` (inclusive). First fit from `lowest`, so a miss means
/// no free range of that size below `highest` exists.
///
/// # Safety
/// A reservation is the caller's to release.
pub unsafe fn reserve_in(
    lowest: usize,
    highest: usize,
    len: usize,
    align: usize,
) -> io::Result<*mut u8> {
    let Some(step) = align.max(page_size()).checked_next_power_of_two() else {
        return Err(io::Error::other("alignment overflow"));
    };
    // A gap the walk sees as free may not be (a test binary's page zero is
    // not a region): the next one up then.
    let mut from = lowest;
    while let Some(start) = free_gap(from, highest, len, align) {
        // SAFETY: the gap is free as far as the region walk saw; FIXED fails if not.
        if let Ok(p) = unsafe { reserve(Some(start), len) } {
            return Ok(p);
        }
        let Some(next) = start.checked_add(step) else {
            break;
        };
        from = next;
    }
    Err(io::Error::other("no free address range below the limit"))
}

/// The lowest address at or above `lowest`, a multiple of `align`, where
/// `len` bytes lie free and end at or below `highest`.
fn free_gap(lowest: usize, highest: usize, len: usize, align: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    // Walk the mapped regions for the first gap that fits: the kernel's own
    // "anywhere" placement ignores the hint when the process is full of
    // libraries (a window brings Metal's) and lands above `highest`.
    let align = align.max(page_size()).checked_next_power_of_two()?;
    let up = |a: usize| a.checked_add(align - 1).map(|v| v & !(align - 1));
    let mut at = up(lowest);
    while let Some(start) = at {
        let end = start.checked_add(len).filter(|&e| e - 1 <= highest)?;
        match next_region(start) {
            Some(r) if r.base < end => at = r.base.checked_add(r.len).and_then(up),
            _ => return Some(start),
        }
    }
    None
}

/// Resident bytes in `[addr, addr + len)`, from `mincore`: physical pages
/// actually backed, not the virtual reservation. 0 where the query fails.
pub fn resident(addr: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let page = page_size();
    let start = addr & !(page - 1);
    let end = addr.saturating_add(len).saturating_add(page - 1) & !(page - 1);
    let pages = (end - start) / page;
    if pages == 0 {
        return 0;
    }
    let mut vec = vec![0u8; pages];
    unsafe extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut std::ffi::c_char) -> i32;
    }
    // SAFETY: `start..end` is a readable mapped range owned by the caller;
    // `vec` has one byte per page.
    let rc = unsafe {
        mincore(
            start as *mut std::ffi::c_void,
            end - start,
            vec.as_mut_ptr().cast(),
        )
    };
    if rc == 0 {
        vec.iter().filter(|b| **b & 1 != 0).count() * page
    } else {
        0
    }
}

/// Wires `[addr, addr + len)` into RAM (`mlock`): untouched pages are faulted in zero-filled, and
/// none of it can go to the compressor or to swap until [`unwire`] or the mapping goes. This is
/// what Metal does to a wrapped buffer's pages while a command buffer uses it; doing it ahead of
/// time, from a thread nobody waits for, keeps that cost off the title's own threads and keeps the
/// pages from being compressed between two command buffers. Fails (`ENOMEM`, `EAGAIN`) when the
/// range is not mapped or the system's limit on wired memory is reached.
pub fn wire(addr: usize, len: usize) -> io::Result<()> {
    unsafe extern "C" {
        fn mlock(addr: *const std::ffi::c_void, len: usize) -> i32;
    }
    // SAFETY: wiring does not change what the range holds; an unmapped range is an error.
    if unsafe { mlock(addr as *const std::ffi::c_void, len) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Lets go of what [`wire`] wired.
pub fn unwire(addr: usize, len: usize) {
    unsafe extern "C" {
        fn munlock(addr: *const std::ffi::c_void, len: usize) -> i32;
    }
    // SAFETY: as for `wire`.
    let _ = unsafe { munlock(addr as *const std::ffi::c_void, len) };
}

/// The machine's physical memory in bytes (`hw.memsize`); 0 if the system will not say.
pub fn physical_memory() -> usize {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut bytes = 0u64;
    let mut size = size_of::<u64>();
    // SAFETY: a NUL-terminated name and a u64 to fill.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { bytes as usize } else { 0 }
}

/// The process's memory footprint in bytes (what the system charges it for).
pub fn footprint() -> usize {
    const TASK_VM_INFO: i32 = 22;
    unsafe extern "C" {
        fn task_info(task: MachPort, flavor: i32, info: *mut u64, count: *mut u32) -> KernReturn;
    }
    // `task_vm_info`: `phys_footprint` is the u64 at byte 144.
    let mut info = [0u64; 64];
    let mut count = 128u32;
    // SAFETY: a buffer of `count` 32-bit words.
    let kr = unsafe { task_info(task(), TASK_VM_INFO, info.as_mut_ptr(), &mut count) };
    if kr == KERN_SUCCESS && count >= 38 {
        info[18] as usize
    } else {
        0
    }
}

/// `task_vm_info` fields that separate the process's physical charge from its
/// virtual reservations, guest pools and Metal ledgers.
#[derive(Clone, Copy, Debug, Default)]
pub struct VmStats {
    pub virtual_size: u64,
    pub resident_size: u64,
    pub resident_peak: u64,
    pub device: u64,
    pub internal: u64,
    pub external: u64,
    pub compressed: u64,
    pub phys_footprint: u64,
    /// `ledger_tag_graphics_footprint`: Metal/IOGPU's charged footprint.
    pub graphics: u64,
    pub graphics_compressed: u64,
    pub swapins: i64,
}

/// Read the full `task_vm_info` snapshot. Fields the kernel does not return on
/// this macOS version stay zero.
pub fn vm_stats() -> VmStats {
    const TASK_VM_INFO: i32 = 22;
    unsafe extern "C" {
        fn task_info(task: MachPort, flavor: i32, info: *mut u64, count: *mut u32) -> KernReturn;
    }
    let mut info = [0u64; 64];
    let mut count = 128u32;
    // SAFETY: a buffer of `count` 32-bit words.
    let kr = unsafe { task_info(task(), TASK_VM_INFO, info.as_mut_ptr(), &mut count) };
    if kr != KERN_SUCCESS {
        return VmStats::default();
    }
    VmStats {
        virtual_size: info[0],
        resident_size: info[2],
        resident_peak: info[3],
        device: info[4],
        internal: info[6],
        external: info[8],
        compressed: info[15],
        phys_footprint: info[18],
        graphics: if count >= 36 { info[34] } else { 0 },
        graphics_compressed: if count >= 36 { info[35] } else { 0 },
        swapins: if count >= 45 { info[44] as i64 } else { 0 },
    }
}

/// System-wide compressed memory and paging, from `vm_stat`. Compressor
/// pages are 16 KiB kernel pages; this is separate from `vm.swapusage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemVm {
    pub compressor_pages: u64,
    pub compressor_bytes: u64,
    pub pageins: u64,
    pub pageouts: u64,
    pub swap_used: u64,
    /// Wired pages, in bytes. Memory the GPU uses is wired: the kernel can
    /// neither compress nor swap it, so the more there is, the harder
    /// everything else is squeezed.
    pub wired_bytes: u64,
    /// Free, inactive and speculative pages, in bytes: what the kernel can
    /// hand out before it has to compress or swap.
    pub free_bytes: u64,
    pub inactive_bytes: u64,
    pub speculative_bytes: u64,
    /// `kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4
    /// critical; 0 where the kernel does not report it.
    pub pressure_level: u32,
}

/// System compressor, swap and paging counters for the memory report.
/// `vm_stat` is a small local command; it runs only when the report line is
/// due (every 64 frames), not per submission.
pub fn system_vm() -> SystemVm {
    let text = std::process::Command::new("/usr/bin/vm_stat")
        .env("LC_ALL", "C")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    SystemVm {
        swap_used: swap_used() as u64,
        pressure_level: pressure_level(),
        ..parse_vm_stat(&text)
    }
}

/// The counters in `vm_stat`'s output (pages of 16 KiB), without swap and
/// pressure, which the kernel reports through `sysctl`.
fn parse_vm_stat(text: &str) -> SystemVm {
    const PAGE: u64 = 16 * 1024;
    let number = |line: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.trim_start().starts_with(line))
            .and_then(|l| l.rsplit(':').next())
            .map(|v| v.trim().trim_end_matches('.').replace(',', ""))
            .and_then(|v| v.parse().ok())
    };
    let bytes = |line: &str| number(line).unwrap_or(0).saturating_mul(PAGE);
    let compressor_pages = number("Pages occupied by compressor").unwrap_or(0);
    SystemVm {
        compressor_pages,
        compressor_bytes: compressor_pages.saturating_mul(PAGE),
        pageins: number("Pageins").unwrap_or(0),
        pageouts: number("Pageouts").unwrap_or(0),
        wired_bytes: bytes("Pages wired down"),
        free_bytes: bytes("Pages free"),
        inactive_bytes: bytes("Pages inactive"),
        speculative_bytes: bytes("Pages speculative"),
        ..SystemVm::default()
    }
}

/// `kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical (0
/// where the kernel does not report it).
pub fn pressure_level() -> u32 {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut level = 0u32;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: the name is NUL terminated and `level`/`len` describe a `u32`,
    // the size the kernel documents for this value.
    let ok = unsafe {
        sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&mut level as *mut u32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok == 0 && len == std::mem::size_of::<u32>() {
        level
    } else {
        0
    }
}

#[cfg(test)]
mod vm_stat_tests {
    use super::*;

    /// `vm_stat` on an Apple Silicon Mac (pages of 16 KiB).
    const VM_STAT: &str = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
Pages free:                                   161078.\n\
Pages active:                                 497446.\n\
Pages inactive:                               403913.\n\
Pages speculative:                             97277.\n\
Pages throttled:                                   0.\n\
Pages wired down:                             272878.\n\
Pages purgeable:                               22189.\n\
Pages occupied by compressor:                  81544.\n\
Pageins:                                   188807931.\n\
Pageouts:                                    6656845.\n\
Swapins:                                   168383980.\n\
Swapouts:                                  177961598.\n\
Pages tag-storage free:                         3357.\n";

    #[test]
    fn vm_stat_counters_become_bytes() {
        let vm = parse_vm_stat(VM_STAT);
        assert_eq!(vm.wired_bytes, 272_878 * 16_384);
        // `Pages tag-storage free` is not `Pages free`.
        assert_eq!(vm.free_bytes, 161_078 * 16_384);
        assert_eq!(vm.inactive_bytes, 403_913 * 16_384);
        assert_eq!(vm.speculative_bytes, 97_277 * 16_384);
        assert_eq!(vm.compressor_pages, 81_544);
        assert_eq!(vm.compressor_bytes, 81_544 * 16_384);
        // `Pageouts` is not `Swapouts`, and `Pageins` is not `Swapins`.
        assert_eq!(vm.pageins, 188_807_931);
        assert_eq!(vm.pageouts, 6_656_845);
        assert_eq!(parse_vm_stat(""), SystemVm::default());
    }

    #[test]
    fn pressure_level_is_a_level_the_kernel_defines() {
        assert!(matches!(pressure_level(), 0 | 1 | 2 | 4));
    }

    #[test]
    fn a_pool_can_be_wired_and_let_go() {
        // A pool is zero filled and committed as it is touched: untouched, nothing is resident.
        let pool = PagePool::new(8 << 20).unwrap();
        let base = pool.base().unwrap() as usize;
        assert_eq!(resident(base, pool.len()), 0);
        wire(base, pool.len()).unwrap();
        // Wiring faults the pages in, all of them.
        assert_eq!(resident(base, pool.len()), pool.len());
        unwire(base, pool.len());
    }

    #[test]
    fn the_machines_memory_is_known() {
        // Any Mac that runs the game has more than 4 GiB.
        assert!(physical_memory() > 4 << 30);
    }
}

/// `struct xsw_usage` from `sysctl vm.swapusage`, in bytes.
#[repr(C)]
#[derive(Default)]
struct SwapUsage {
    total: u64,
    avail: u64,
    used: u64,
    pagesize: u32,
    encrypted: u32,
}

/// System swap in use, in bytes: what makes a full-memory run visible
/// outside the process (0 where the kernel does not report it).
pub fn swap_used() -> usize {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut usage = SwapUsage::default();
    let mut len = std::mem::size_of::<SwapUsage>();
    // SAFETY: the name is NUL terminated and `usage`/`len` describe a buffer
    // of the kernel's documented size.
    let ok = unsafe {
        sysctlbyname(
            c"vm.swapusage".as_ptr(),
            (&mut usage as *mut SwapUsage).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok == 0 && len >= std::mem::size_of::<SwapUsage>() {
        usage.used as usize
    } else {
        0
    }
}

/// The first mapped region that ends above `addr`: the one containing it, or
/// the next one up. `None` if nothing is mapped from there on.
pub fn next_region(addr: usize) -> Option<Region> {
    let mut at = addr as u64;
    let mut size = 0u64;
    let mut info = RegionBasicInfo64::default();
    let mut count = VM_REGION_BASIC_INFO_COUNT_64;
    let mut object = 0;
    // SAFETY: out-pointers to locals of the sizes the flavour documents.
    let kr = unsafe {
        mach_vm_region(
            task(),
            &mut at,
            &mut size,
            VM_REGION_BASIC_INFO_64,
            &mut info,
            &mut count,
            &mut object,
        )
    };
    (kr == KERN_SUCCESS).then_some(Region {
        base: at as usize,
        len: size as usize,
        protect: Protect(info.protection as u32),
    })
}

/// A pool of pages that can be mapped, at once, at many addresses. One
/// Mach memory entry stands behind it, so writes through any mapping are
/// seen through all, and `mach_vm_protect` over a range spanning many
/// mappings is one call.
///
/// Every pool also has one mapping of the whole of it, read-write, at
/// [`base`](PagePool::base): never moved, protected or unmapped while the
/// pool lives, so a GPU backend can wrap it once (`newBufferWithBytesNoCopy`).
/// Other mappings come and go at the caller's addresses.
#[derive(Debug)]
pub struct PagePool {
    mapping: PoolMapping<MachCleanup>,
}

#[derive(Debug)]
struct PoolMapping<C: PoolCleanup> {
    entry: MachPort,
    len: usize,
    base: usize,
    cleanup: C,
}

trait PoolCleanup {
    fn unmap(&self, base: usize, len: usize);
    fn release_entry(&self, entry: MachPort);
}

#[derive(Debug)]
struct MachCleanup;

impl PoolCleanup for MachCleanup {
    fn unmap(&self, base: usize, len: usize) {
        // SAFETY: PoolMapping owns the mapping until drop.
        unsafe { mach_vm_deallocate(task(), base as u64, len as u64) };
    }

    fn release_entry(&self, entry: MachPort) {
        // SAFETY: this is the send right acquired for the pool.
        unsafe { mach_port_deallocate(task(), entry) };
    }
}

impl<C: PoolCleanup> PoolMapping<C> {
    fn new(
        entry: MachPort,
        len: usize,
        cleanup: C,
        map: impl FnOnce(MachPort, usize) -> io::Result<*mut u8>,
    ) -> io::Result<Self> {
        let base = map(entry, len).inspect_err(|_| cleanup.release_entry(entry))?;
        Ok(Self {
            entry,
            len,
            base: base as usize,
            cleanup,
        })
    }
}

impl<C: PoolCleanup> Drop for PoolMapping<C> {
    fn drop(&mut self) {
        self.cleanup.unmap(self.base, self.len);
        self.cleanup.release_entry(self.entry);
    }
}

// SAFETY: a Mach port name is a process-wide integer.
unsafe impl Send for PagePool {}
// SAFETY: as above; the API takes `&self` only.
unsafe impl Sync for PagePool {}

/// The kernel's page size (16 KiB, also in an x86-64 process under Rosetta,
/// where [`page_size`] says 4 KiB): pools and their bases are a multiple of it.
const KERNEL_PAGE: usize = 0x4000;

impl PagePool {
    /// A pool of `len` bytes (rounded up to 16 KiB), zero filled, committed
    /// as it is first touched.
    pub fn new(len: usize) -> io::Result<PagePool> {
        let mut size = len.next_multiple_of(KERNEL_PAGE) as u64;
        let mut entry = 0;
        // SAFETY: creates a new anonymous memory object; out-pointers are locals.
        check("mach_make_memory_entry_64", unsafe {
            mach_make_memory_entry_64(
                task(),
                &mut size,
                0,
                MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE,
                &mut entry,
                0,
            )
        })?;
        let mapping = PoolMapping::new(entry, size as usize, MachCleanup, |entry, len| {
            // SAFETY: map the entire new entry anywhere, without replacing a caller's range.
            unsafe { Self::map_entry(entry, 0, len, None, Protect::READ_WRITE) }
        })?;
        Ok(PagePool { mapping })
    }

    /// As [`new`](PagePool::new). Memory is committed on first touch here
    /// whichever way; Windows must be told.
    pub fn new_lazy(len: usize) -> io::Result<PagePool> {
        PagePool::new(len)
    }

    pub fn len(&self) -> usize {
        self.mapping.len
    }

    pub fn is_empty(&self) -> bool {
        self.mapping.len == 0
    }

    /// The pool's permanent read-write mapping of all of it (always `Some`
    /// here; a Windows host may fail to map a large pool).
    pub fn base(&self) -> Option<*mut u8> {
        Some(self.mapping.base as *mut u8)
    }

    /// The Mach memory entry (a send right the pool keeps): a `mach_vm_map`
    /// of the caller's own maps the same pages.
    pub fn memory_entry(&self) -> u32 {
        self.mapping.entry
    }

    /// Bytes `[offset, offset + len)` through [`base`](PagePool::base): no
    /// mapping of its own here.
    pub fn window(&self, offset: usize, len: usize) -> io::Result<Window> {
        if offset.checked_add(len).is_none_or(|end| end > self.mapping.len) {
            return Err(io::Error::other("range outside the page pool"));
        }
        Ok(Window {
            at: self.mapping.base + offset,
        })
    }

    /// Maps `[offset, offset + len)` of the pool, at `at` if given (over
    /// whatever is there, as `MAP_FIXED` does), else anywhere. Returns the
    /// address.
    ///
    /// # Safety
    /// `at` must be page aligned and, if given, the range the caller's to replace.
    pub unsafe fn map(
        &self,
        offset: usize,
        len: usize,
        at: Option<usize>,
        prot: Protect,
    ) -> io::Result<*mut u8> {
        if offset.checked_add(len).is_none_or(|end| end > self.mapping.len) {
            return Err(io::Error::other("range outside the page pool"));
        }
        // SAFETY: the range is within the entry and the caller owns any fixed address.
        unsafe { Self::map_entry(self.mapping.entry, offset, len, at, prot) }
    }

    unsafe fn map_entry(
        entry: MachPort,
        offset: usize,
        len: usize,
        at: Option<usize>,
        prot: Protect,
    ) -> io::Result<*mut u8> {
        let try_map = |at: u64, flags: i32, mask: u64| -> io::Result<*mut u8> {
            let mut addr = at;
            // SAFETY: maps our own memory entry; FIXED|OVERWRITE replaces the
            // caller's range, which the caller guaranteed.
            check("mach_vm_map", unsafe {
                mach_vm_map(
                    task(),
                    &mut addr,
                    len as u64,
                    mask,
                    flags,
                    entry,
                    offset as u64,
                    0,
                    prot.0 as i32,
                    VM_PROT_READ | VM_PROT_WRITE,
                    VM_INHERIT_NONE,
                )
            })?;
            Ok(addr as *mut u8)
        };
        if let Some(at) = at {
            return try_map(at as u64, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, 0);
        }
        // A mapping of our own goes above 4 GiB, which the kernel does not
        // do by itself: the low 4 GiB is where 32-bit `XMemAlloc` memory
        // must come from, and gigabytes of pool bases would fill it.
        if let Some(high) = free_gap(1 << 32, 1 << 46, len, KERNEL_PAGE)
            && let Ok(p) = try_map(high as u64, VM_FLAGS_FIXED, 0)
        {
            return Ok(p);
        }
        // 16 KiB aligned anywhere, also under Rosetta (4 KiB there).
        try_map(0, VM_FLAGS_ANYWHERE, KERNEL_PAGE as u64 - 1)
    }

    /// Maps `[offset, offset + len)` at `at`, in place of what is there (a
    /// part of a reservation of the caller's). On Windows the range must lie
    /// in a placeholder, which it splits as needed.
    ///
    /// # Safety
    /// As [`map`](PagePool::map).
    pub unsafe fn map_over(
        &self,
        offset: usize,
        len: usize,
        at: usize,
        prot: Protect,
    ) -> io::Result<()> {
        // SAFETY: forwarded from the caller.
        unsafe { self.map(offset, len, Some(at), prot) }.map(|_| ())
    }
}

/// Bytes of a pool, writable in place (see [`PagePool::window`]).
#[derive(Debug)]
pub struct Window {
    at: usize,
}

impl Window {
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.at as *mut u8
    }
}

/// Returns a mapping made by [`PagePool::map_over`] to what a reservation
/// is: no access, nothing behind it. On Windows the whole view that starts
/// at `addr` goes, whatever `len`, and becomes a placeholder.
///
/// # Safety
/// The range must be the caller's, and not used afterwards.
pub unsafe fn unmap_over(addr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: forwarded from the caller.
    unsafe { decommit(addr, len) }
}

/// Unmaps a view made by [`PagePool::map`].
///
/// # Safety
/// The view must not be used afterwards.
pub unsafe fn unmap(addr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: forwarded from the caller.
    unsafe { release(addr, len) }
}

/// One `KERNEL_PAGE`-aligned slice of a [`SparseMapping`], aliasing `len` bytes from Mach
/// memory entry `memory_entry` at `pool_offset` into `alias_offset` of the sparse buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseSpan {
    pub alias_offset: usize,
    pub memory_entry: MachPort,
    pub pool_offset: usize,
    pub len: usize,
}

/// Anonymous read-write virtual range (`KERNEL_PAGE`-aligned) whose mapped `spans` alias existing
/// [`PagePool`] memory entries and whose unmapped gaps read/write as private zero-filled pages.
#[derive(Debug)]
pub struct SparseMapping {
    base: usize,
    len: usize,
}

impl SparseMapping {
    /// Allocates a `len`-byte (`KERNEL_PAGE`-aligned) anonymous read-write virtual range and
    /// overlays each [`SparseSpan`] onto its [`PagePool`] Mach memory entry.
    pub fn new(len: usize, spans: &[SparseSpan]) -> io::Result<Self> {
        if len == 0 || !len.is_multiple_of(KERNEL_PAGE) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sparse mapping length must be non-zero and KERNEL_PAGE-aligned",
            ));
        }
        for &span in spans {
            let valid = span.alias_offset.is_multiple_of(KERNEL_PAGE)
                && span.pool_offset.is_multiple_of(KERNEL_PAGE)
                && span.len.is_multiple_of(KERNEL_PAGE)
                && span
                    .alias_offset
                    .checked_add(span.len)
                    .is_some_and(|end| end <= len);
            if !valid {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "sparse span must be KERNEL_PAGE-aligned and within the sparse mapping",
                ));
            }
        }
        // SAFETY: `alloc(None, len, Protect::READ_WRITE)` creates a fresh anonymous RW allocation
        // owned solely by `mapping`, which releases it on drop (including if a later map fails).
        let base = unsafe { alloc(None, len, Protect::READ_WRITE) }? as usize;
        let mapping = Self { base, len };
        for &span in spans {
            if span.len == 0 {
                continue;
            }
            // SAFETY: `span` is `KERNEL_PAGE`-aligned and within `base..base + len`, owned by `mapping`.
            unsafe {
                PagePool::map_entry(
                    span.memory_entry,
                    span.pool_offset,
                    span.len,
                    Some(base + span.alias_offset),
                    Protect::READ_WRITE,
                )?;
            }
        }
        Ok(mapping)
    }

    /// Base virtual address of the sparse mapping.
    pub fn base(&self) -> *mut u8 {
        self.base as *mut u8
    }

    /// Total byte length of the sparse mapping.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mapping is empty (always false for constructed instances).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for SparseMapping {
    fn drop(&mut self) {
        // SAFETY: `SparseMapping` owns `self.base..self.base + self.len` until drop.
        unsafe { mach_vm_deallocate(task(), self.base as u64, self.len as u64) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum CleanupCall {
        Unmap(usize, usize),
        Release(MachPort),
    }

    #[derive(Default)]
    struct CleanupLog(std::cell::RefCell<Vec<CleanupCall>>);

    impl PoolCleanup for &CleanupLog {
        fn unmap(&self, base: usize, len: usize) {
            self.0.borrow_mut().push(CleanupCall::Unmap(base, len));
        }

        fn release_entry(&self, entry: MachPort) {
            self.0.borrow_mut().push(CleanupCall::Release(entry));
        }
    }

    #[test]
    fn failed_pool_mapping_only_releases_the_entry() {
        let log = CleanupLog::default();
        let result = PoolMapping::new(42, KERNEL_PAGE, &log, |_, _| {
            Err(io::Error::other("mapping failed"))
        });
        assert!(result.is_err());
        assert_eq!(*log.0.borrow(), [CleanupCall::Release(42)]);
    }

    #[test]
    fn pool_drop_unmaps_the_returned_range_then_releases_the_entry() {
        let log = CleanupLog::default();
        let base = 0x1_2345_0000;
        let len = 3 * KERNEL_PAGE;
        let mapping = PoolMapping::new(42, len, &log, |entry, size| {
            assert_eq!((entry, size), (42, len));
            Ok(base as *mut u8)
        })
        .unwrap();
        assert!(log.0.borrow().is_empty());
        drop(mapping);
        assert_eq!(
            *log.0.borrow(),
            [CleanupCall::Unmap(base, len), CleanupCall::Release(42)]
        );
    }

    #[test]
    fn free_gap_rejects_zero_length_and_overflowing_alignment() {
        assert_eq!(free_gap(0, usize::MAX, 0, page_size()), None);
        assert_eq!(free_gap(0x10000, usize::MAX, 0, page_size()), None);
        assert_eq!(free_gap(0, usize::MAX, page_size(), (usize::MAX >> 1) + 2), None);
        assert_eq!(free_gap(usize::MAX, usize::MAX, page_size(), page_size()), None);
    }

    #[test]
    fn sparse_mapping_aliases_pool_spans_and_zeroes_gaps() {
        let pool = PagePool::new(4 * KERNEL_PAGE).unwrap();
        let entry = pool.memory_entry();
        let base = pool.base().unwrap().cast::<u32>();
        // Write distinct markers into pool pages 0 and 2.
        // SAFETY: within `pool` (4 * KERNEL_PAGE bytes).
        unsafe {
            *base = 0xDEAD_BEEF;
            *base.add((2 * KERNEL_PAGE) / 4) = 0xCAFE_BABE;
        }
        let sparse = SparseMapping::new(
            3 * KERNEL_PAGE,
            &[
                SparseSpan {
                    alias_offset: 0,
                    memory_entry: entry,
                    pool_offset: 2 * KERNEL_PAGE,
                    len: KERNEL_PAGE,
                },
                SparseSpan {
                    alias_offset: 2 * KERNEL_PAGE,
                    memory_entry: entry,
                    pool_offset: 0,
                    len: KERNEL_PAGE,
                },
            ],
        )
        .unwrap();
        assert_eq!(sparse.len(), 3 * KERNEL_PAGE);
        assert!(!sparse.is_empty());
        // SAFETY: `sparse` owns 3 * KERNEL_PAGE bytes read-write.
        unsafe {
            let p = sparse.base().cast::<u32>();
            assert_eq!(*p, 0xCAFE_BABE);
            assert_eq!(*p.add(KERNEL_PAGE / 4), 0);
            assert_eq!(*p.add((2 * KERNEL_PAGE) / 4), 0xDEAD_BEEF);
            // Writing through the sparse alias reaches the underlying pool page.
            *p.add(1) = 0x1234_5678;
            assert_eq!(*base.add((2 * KERNEL_PAGE) / 4 + 1), 0x1234_5678);
        }

        // Invalid inputs are rejected cleanly.
        assert!(SparseMapping::new(0, &[]).is_err());
        assert!(SparseMapping::new(KERNEL_PAGE + 4, &[]).is_err());
        assert!(
            SparseMapping::new(
                KERNEL_PAGE,
                &[SparseSpan {
                    alias_offset: KERNEL_PAGE,
                    memory_entry: entry,
                    pool_offset: 0,
                    len: KERNEL_PAGE,
                }]
            )
            .is_err()
        );
    }
}
