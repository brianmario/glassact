//! Minimal, zero-crate Metal compute runtime wrapper for macOS and iPadOS (`Metal.framework` +
//! `Foundation.framework` + `libobjc`).
//!
//! Resolves `MTLCreateSystemDefaultDevice` dynamically via `dlopen` + `dlsym` so the single-object
//! fat-LTO umbrella `libglassact_rust.a` links cleanly into targets without `Metal.framework`
//! (such as `HostNetworkService.xpc`).
//!
//! Automatically skips GPU execution on Intel Macs, Simulator without Apple7+, and CI hosted-runner
//! paravirtual GPUs (`has_capable_gpu()` checks `MTLGPUFamilyApple7` and excludes paravirtual devices).

use core::cell::Cell;
use core::ffi::{CStr, c_char, c_void};
use core::marker::PhantomData;
use core::mem;
use core::ptr;
use std::ffi::CString;
use std::sync::OnceLock;

pub type Id = *mut c_void;
pub type Sel = *const c_void;

/// `MTLGPUFamilyApple7` (M1 / A14 and newer Apple-silicon GPUs).
const MTL_GPU_FAMILY_APPLE7: isize = 1007;
/// `MTLGPUFamilyApple8` (M2 / A15 and newer Apple-silicon GPUs).
const MTL_GPU_FAMILY_APPLE8: isize = 1008;
/// `MTLResourceStorageModeShared` (unified CPU+GPU coherent memory).
const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
/// `MTLLanguageVersion3_1` (macOS 14.4+, iPadOS 27+).
const MTL_LANGUAGE_VERSION_3_1: usize = (3 << 16) | 1;
/// `MTLMathModeSafe` (macOS 15+).
const MTL_MATH_MODE_SAFE: isize = 1;
/// `MTLDispatchTypeConcurrent` (concurrent compute command encoder with explicit barriers).
const MTL_DISPATCH_TYPE_CONCURRENT: usize = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MTLSize {
    #[inline]
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NSRange {
    pub location: usize,
    pub length: usize,
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_fpret();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

const RTLD_LAZY: core::ffi::c_int = 0x1;
const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;

unsafe extern "C" {
    fn getpagesize() -> core::ffi::c_int;
    fn dlopen(path: *const c_char, mode: core::ffi::c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type CreateDefaultDeviceFn = unsafe extern "C" fn() -> Id;

fn resolve_create_default_device() -> Option<CreateDefaultDeviceFn> {
    static FN: OnceLock<Option<CreateDefaultDeviceFn>> = OnceLock::new();
    *FN.get_or_init(|| unsafe {
        let sym_name = c"MTLCreateSystemDefaultDevice".as_ptr();
        let handle = dlopen(
            c"/System/Library/Frameworks/Metal.framework/Metal".as_ptr(),
            RTLD_LAZY,
        );
        let raw = if !handle.is_null() {
            dlsym(handle, sym_name)
        } else {
            dlsym(RTLD_DEFAULT, sym_name)
        };
        if raw.is_null() {
            None
        } else {
            Some(mem::transmute::<*mut c_void, CreateDefaultDeviceFn>(raw))
        }
    })
}

#[inline]
unsafe fn mtl_create_system_default_device() -> Id {
    match resolve_create_default_device() {
        Some(f) => unsafe { f() },
        None => ptr::null_mut(),
    }
}

#[cfg(target_vendor = "apple")]
#[inline]
fn set_compile_worker_qos() {
    // QOS_CLASS_USER_INITIATED (<sys/qos.h>, macOS 10.10+ / iOS 8.0+): matches
    // `GSCRegionEncoder.prepare` so Darwin XPC vouchers run `MTLCompilerService` on P-cores.
    const QOS_CLASS_USER_INITIATED: u32 = 0x19;
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(
            qos_class: u32,
            relative_priority: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    }
}

#[inline]
fn sel(name: &CStr) -> Sel {
    unsafe { sel_registerName(name.as_ptr()) }
}

macro_rules! cached_sel {
    ($cstr:literal) => {{
        use std::sync::atomic::{AtomicPtr, Ordering};
        static CACHE: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
        let p = CACHE.load(Ordering::Relaxed);
        if !p.is_null() {
            p.cast_const()
        } else {
            let s: Sel = sel($cstr);
            CACHE.store(s.cast_mut(), Ordering::Relaxed);
            s
        }
    }};
}

macro_rules! cached_cls {
    ($cstr:literal) => {{
        use std::sync::atomic::{AtomicPtr, Ordering};
        static CACHE: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
        let p = CACHE.load(Ordering::Relaxed);
        if !p.is_null() {
            p
        } else {
            let c: Id = cls($cstr);
            CACHE.store(c, Ordering::Relaxed);
            c
        }
    }};
}

/// Pre-resolved Objective-C selectors for per-frame command-buffer and encoder dispatch (`INV-7`).
struct HotMetalSels {
    release: Sel,
    cmd_buf_unretained: Sel,
    compute_enc: Sel,
    compute_enc_type: Sel,
    blit_enc: Sel,
    commit: Sel,
    wait_completed: Sel,
    error: Sel,
    gpu_start_time: Sel,
    gpu_end_time: Sel,
    set_pso: Sel,
    set_buffer: Sel,
    set_bytes: Sel,
    dispatch_tgs: Sel,
    dispatch_tgs_indirect: Sel,
    dispatch_threads: Sel,
    mem_barrier_resources: Sel,
    fill_buffer: Sel,
    copy_buffer: Sel,
    end_encoding: Sel,
}

// SAFETY: Objective-C `SEL` pointers are process-global immutable interned C-string atoms.
unsafe impl Send for HotMetalSels {}
unsafe impl Sync for HotMetalSels {}

#[inline]
fn hot_sels() -> &'static HotMetalSels {
    static SELS: OnceLock<HotMetalSels> = OnceLock::new();
    SELS.get_or_init(|| HotMetalSels {
        release: sel(c"release"),
        cmd_buf_unretained: sel(c"commandBufferWithUnretainedReferences"),
        compute_enc: sel(c"computeCommandEncoder"),
        compute_enc_type: sel(c"computeCommandEncoderWithDispatchType:"),
        blit_enc: sel(c"blitCommandEncoder"),
        commit: sel(c"commit"),
        wait_completed: sel(c"waitUntilCompleted"),
        error: sel(c"error"),
        gpu_start_time: sel(c"GPUStartTime"),
        gpu_end_time: sel(c"GPUEndTime"),
        set_pso: sel(c"setComputePipelineState:"),
        set_buffer: sel(c"setBuffer:offset:atIndex:"),
        set_bytes: sel(c"setBytes:length:atIndex:"),
        dispatch_tgs: sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
        dispatch_tgs_indirect: sel(
            c"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
        ),
        dispatch_threads: sel(c"dispatchThreads:threadsPerThreadgroup:"),
        mem_barrier_resources: sel(c"memoryBarrierWithResources:count:"),
        fill_buffer: sel(c"fillBuffer:range:value:"),
        copy_buffer: sel(c"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
        end_encoding: sel(c"endEncoding"),
    })
}

#[inline]
fn cls(name: &CStr) -> Id {
    unsafe { objc_getClass(name.as_ptr()) }
}

#[inline]
unsafe fn msg0_id(obj: Id, s: Sel) -> Id {
    let f: unsafe extern "C" fn(Id, Sel) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
unsafe fn msg0_void(obj: Id, s: Sel) {
    let f: unsafe extern "C" fn(Id, Sel) = unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
unsafe fn msg0_ptr(obj: Id, s: Sel) -> *mut c_void {
    let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
unsafe fn msg0_usize(obj: Id, s: Sel) -> usize {
    let f: unsafe extern "C" fn(Id, Sel) -> usize =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
unsafe fn msg0_u64(obj: Id, s: Sel) -> u64 {
    let f: unsafe extern "C" fn(Id, Sel) -> u64 =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s) }
}

#[inline]
unsafe fn msg0_f64(obj: Id, s: Sel) -> f64 {
    #[cfg(target_arch = "x86_64")]
    let raw = objc_msgSend_fpret as *const ();
    #[cfg(not(target_arch = "x86_64"))]
    let raw = objc_msgSend as *const ();
    let f: unsafe extern "C" fn(Id, Sel) -> f64 = unsafe { mem::transmute(raw) };
    unsafe { f(obj, s) }
}

#[inline]
unsafe fn msg1_isize_bool(obj: Id, s: Sel, a: isize) -> bool {
    let f: unsafe extern "C" fn(Id, Sel, isize) -> i8 =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) != 0 }
}

#[inline]
unsafe fn msg1_sel_bool(obj: Id, s: Sel, a: Sel) -> bool {
    let f: unsafe extern "C" fn(Id, Sel, Sel) -> i8 =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) != 0 }
}

#[inline]
unsafe fn msg1_bool_void(obj: Id, s: Sel, a: bool) {
    let f: unsafe extern "C" fn(Id, Sel, i8) = unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, i8::from(a)) }
}

#[inline]
unsafe fn msg1_usize_void(obj: Id, s: Sel, a: usize) {
    let f: unsafe extern "C" fn(Id, Sel, usize) =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) }
}

#[inline]
unsafe fn msg1_isize_void(obj: Id, s: Sel, a: isize) {
    let f: unsafe extern "C" fn(Id, Sel, isize) =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) }
}

#[inline]
unsafe fn msg1_id_void(obj: Id, s: Sel, a: Id) {
    let f: unsafe extern "C" fn(Id, Sel, Id) = unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) }
}

#[inline]
unsafe fn msg1_id_id(obj: Id, s: Sel, a: Id) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) }
}

#[inline]
unsafe fn msg1_cstr_id(obj: Id, s: Sel, a: *const c_char) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) }
}

#[inline]
unsafe fn msg1_usize_id(obj: Id, s: Sel, a: usize) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, usize) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a) }
}

#[inline]
unsafe fn msg2_usize_usize_id(obj: Id, s: Sel, a: usize, b: usize) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a, b) }
}

#[inline]
unsafe fn msg2_id_err_id(obj: Id, s: Sel, a: Id, err: *mut Id) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a, err) }
}

#[inline]
unsafe fn msg3_id_id_err_id(obj: Id, s: Sel, a: Id, b: Id, err: *mut Id) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(obj, s, a, b, err) }
}

#[inline]
unsafe fn ns_string(s: &str) -> Id {
    let cstr = CString::new(s).expect("string contains NUL");
    unsafe {
        msg1_cstr_id(
            cached_cls!(c"NSString"),
            cached_sel!(c"stringWithUTF8String:"),
            cstr.as_ptr(),
        )
    }
}

#[inline]
unsafe fn ns_string_to_rust(ns: Id) -> String {
    if ns.is_null() {
        return String::new();
    }
    let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
        unsafe { mem::transmute(objc_msgSend as *const ()) };
    let cptr = unsafe { f(ns, cached_sel!(c"UTF8String")) };
    if cptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(cptr).to_string_lossy().into_owned() }
    }
}

#[inline]
unsafe fn objc_release(obj: Id) {
    if !obj.is_null() {
        unsafe { msg0_void(obj, hot_sels().release) };
    }
}

#[inline]
unsafe fn error_message(err: Id) -> String {
    if err.is_null() {
        return "unknown Metal error".to_string();
    }
    let desc = unsafe { msg0_id(err, cached_sel!(c"localizedDescription")) };
    unsafe { ns_string_to_rust(desc) }
}

/// RAII Objective-C autorelease pool for per-frame command-buffer hygiene (`INV-7`).
pub struct AutoreleasePool {
    token: *mut c_void,
}

impl AutoreleasePool {
    #[inline]
    pub fn new() -> Self {
        Self {
            token: unsafe { objc_autoreleasePoolPush() },
        }
    }
}

impl Default for AutoreleasePool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.token) };
    }
}

/// Owned handle to the default Apple-silicon `MTLDevice` and one `MTLCommandQueue`.
pub struct MetalContext {
    device: Id,
    queue: Id,
    name: String,
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are thread-safe Metal objects across threads.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Returns `true` when running on a real Apple-silicon GPU (`Apple7+`, excluding
    /// paravirtual CI VM GPUs and Intel GPUs).
    pub fn has_capable_gpu() -> bool {
        let _pool = AutoreleasePool::new();
        let dev = unsafe { mtl_create_system_default_device() };
        if dev.is_null() {
            return false;
        }
        let ok = unsafe { Self::device_is_capable(dev) };
        unsafe { objc_release(dev) };
        ok
    }

    /// Returns `true` on base `Apple7` devices (M1 / A14 with `<= 4` Performance CPU cores and
    /// no `Apple8+` GPU family support), distinguishing 7/8-core `68 GB/s` base M1 GPUs from
    /// higher-bandwidth M1 Pro/Max/Ultra (`6–16` P-cores) and `Apple8+` (M2+) GPUs.
    pub fn is_base_apple7_gpu() -> bool {
        let _pool = AutoreleasePool::new();
        let dev = unsafe { mtl_create_system_default_device() };
        if dev.is_null() {
            return false;
        }
        let is_base = if unsafe { Self::device_is_capable(dev) } {
            let apple8 =
                unsafe { msg1_isize_bool(dev, sel(c"supportsFamily:"), MTL_GPU_FAMILY_APPLE8) };
            !apple8 && crate::codec::performance_parallelism() <= 4
        } else {
            false
        };
        unsafe { objc_release(dev) };
        is_base
    }

    /// Queries `MTLDevice.recommendedMaxWorkingSetSize` (in bytes) on the default capable GPU,
    /// returning `0` when no Apple7+ GPU is present or the selector is unavailable.
    pub fn default_recommended_max_working_set_size() -> u64 {
        let _pool = AutoreleasePool::new();
        let dev = unsafe { mtl_create_system_default_device() };
        if dev.is_null() {
            return 0;
        }
        let bytes = if unsafe { Self::device_is_capable(dev) } {
            unsafe { Self::device_recommended_max_working_set_size(dev) }
        } else {
            0
        };
        unsafe { objc_release(dev) };
        bytes
    }

    /// Queries the default capable GPU's human-readable device name, or `None` if unavailable.
    pub fn default_capable_device_name() -> Option<String> {
        let _pool = AutoreleasePool::new();
        let dev = unsafe { mtl_create_system_default_device() };
        if dev.is_null() {
            return None;
        }
        let out = if unsafe { Self::device_is_capable(dev) } {
            let ns_name = unsafe { msg0_id(dev, sel(c"name")) };
            Some(unsafe { ns_string_to_rust(ns_name) })
        } else {
            None
        };
        unsafe { objc_release(dev) };
        out
    }

    unsafe fn device_recommended_max_working_set_size(dev: Id) -> u64 {
        let s = sel(c"recommendedMaxWorkingSetSize");
        if unsafe { msg1_sel_bool(dev, sel(c"respondsToSelector:"), s) } {
            unsafe { msg0_u64(dev, s) }
        } else {
            0
        }
    }

    unsafe fn device_is_capable(dev: Id) -> bool {
        let apple7 =
            unsafe { msg1_isize_bool(dev, sel(c"supportsFamily:"), MTL_GPU_FAMILY_APPLE7) };
        if !apple7 {
            return false;
        }
        let ns_name = unsafe { msg0_id(dev, sel(c"name")) };
        let name = unsafe { ns_string_to_rust(ns_name) };
        !name.to_ascii_lowercase().contains("paravirtual")
    }

    /// Create a Metal context on a capable Apple-silicon GPU, or return `Err` if unavailable.
    pub fn new() -> Result<Self, String> {
        let _pool = AutoreleasePool::new();
        let device = unsafe { mtl_create_system_default_device() };
        if device.is_null() {
            return Err("MTLCreateSystemDefaultDevice returned null".to_string());
        }
        if !unsafe { Self::device_is_capable(device) } {
            let ns_name = unsafe { msg0_id(device, sel(c"name")) };
            let name = unsafe { ns_string_to_rust(ns_name) };
            unsafe { objc_release(device) };
            return Err(format!(
                "Metal device '{name}' is not an Apple7+ physical GPU"
            ));
        }
        let ns_name = unsafe { msg0_id(device, sel(c"name")) };
        let name = unsafe { ns_string_to_rust(ns_name) };
        let queue = unsafe { msg0_id(device, sel(c"newCommandQueue")) };
        if queue.is_null() {
            unsafe { objc_release(device) };
            return Err("MTLDevice.newCommandQueue returned null".to_string());
        }
        Ok(Self {
            device,
            queue,
            name,
        })
    }

    /// Create a dedicated `MTLCommandQueue` sharing the same retained `MTLDevice` (for fast
    /// per-region encoder/decoder session startup over process-wide precompiled pipelines).
    pub fn clone_with_new_queue(&self) -> Result<Self, String> {
        let _pool = AutoreleasePool::new();
        let queue = unsafe { msg0_id(self.device, sel(c"newCommandQueue")) };
        if queue.is_null() {
            return Err("MTLDevice.newCommandQueue returned null".to_string());
        }
        let retained_dev = unsafe { msg0_id(self.device, sel(c"retain")) };
        Ok(Self {
            device: retained_dev,
            queue,
            name: self.name.clone(),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes (`0` if unsupported).
    pub fn recommended_max_working_set_size(&self) -> u64 {
        unsafe { Self::device_recommended_max_working_set_size(self.device) }
    }

    /// Compile MSL 3.1 source with safe (non-reassociated) math mode.
    pub fn compile_library(&self, source: &str) -> Result<MetalLibrary, String> {
        let _pool = AutoreleasePool::new();
        let opts_alloc = unsafe { msg0_id(cls(c"MTLCompileOptions"), sel(c"alloc")) };
        let opts = unsafe { msg0_id(opts_alloc, sel(c"init")) };
        if opts.is_null() {
            return Err("failed to allocate MTLCompileOptions".to_string());
        }
        unsafe {
            msg1_usize_void(opts, sel(c"setLanguageVersion:"), MTL_LANGUAGE_VERSION_3_1);
            let set_math = sel(c"setMathMode:");
            if msg1_sel_bool(opts, sel(c"respondsToSelector:"), set_math) {
                msg1_isize_void(opts, set_math, MTL_MATH_MODE_SAFE);
            } else {
                msg1_bool_void(opts, sel(c"setFastMathEnabled:"), false);
            }
        }
        let src_ns = unsafe { ns_string(source) };
        let mut err: Id = ptr::null_mut();
        let lib = unsafe {
            msg3_id_id_err_id(
                self.device,
                sel(c"newLibraryWithSource:options:error:"),
                src_ns,
                opts,
                &mut err,
            )
        };
        unsafe { objc_release(opts) };
        if lib.is_null() {
            return Err(unsafe { error_message(err) });
        }
        Ok(MetalLibrary { raw: lib })
    }

    /// Build a compute pipeline state for function `name` in `lib`.
    pub fn make_pipeline(&self, lib: &MetalLibrary, name: &str) -> Result<MetalPipeline, String> {
        let _pool = AutoreleasePool::new();
        let fn_ns = unsafe { ns_string(name) };
        let func = unsafe { msg1_id_id(lib.raw, cached_sel!(c"newFunctionWithName:"), fn_ns) };
        if func.is_null() {
            return Err(format!("missing Metal kernel function '{name}'"));
        }
        let mut err: Id = ptr::null_mut();
        let pso = unsafe {
            msg2_id_err_id(
                self.device,
                cached_sel!(c"newComputePipelineStateWithFunction:error:"),
                func,
                &mut err,
            )
        };
        unsafe { objc_release(func) };
        if pso.is_null() {
            return Err(format!("pipeline '{name}': {}", unsafe {
                error_message(err)
            }));
        }
        let max_threads = unsafe { msg0_usize(pso, cached_sel!(c"maxTotalThreadsPerThreadgroup")) };
        let simd_width = unsafe { msg0_usize(pso, cached_sel!(c"threadExecutionWidth")) };
        Ok(MetalPipeline {
            raw: pso,
            max_threads,
            simd_width,
        })
    }

    /// Build `N` compute pipeline states concurrently across scoped worker threads using dynamic
    /// `AtomicUsize` work-stealing. List heavy R-D / residual kernels first (longest-processing-time
    /// first) so no large kernel straggles at the tail of the queue.
    pub fn make_pipelines<const N: usize>(
        &self,
        lib: &MetalLibrary,
        names: [&str; N],
    ) -> Result<[MetalPipeline; N], String> {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        if N == 0 {
            return Ok(core::array::from_fn(|_| unreachable!()));
        }
        if N == 1 {
            let p = self.make_pipeline(lib, names[0])?;
            let mut opt = Some(p);
            return Ok(core::array::from_fn(|_| {
                opt.take().expect("single pipeline")
            }));
        }

        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .max(1)
            .min(N);
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let slots: [Mutex<Option<MetalPipeline>>; N] = core::array::from_fn(|_| Mutex::new(None));

        let work = || {
            loop {
                if failed.load(Ordering::Acquire) {
                    break;
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= N {
                    break;
                }
                match self.make_pipeline(lib, names[idx]) {
                    Ok(pso) => {
                        *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(pso);
                    }
                    Err(e) => {
                        failed.store(true, Ordering::Release);
                        let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        break;
                    }
                }
            }
        };

        let set_max_comp = sel(c"setShouldMaximizeConcurrentCompilation:");
        let has_max_comp =
            unsafe { msg1_sel_bool(self.device, sel(c"respondsToSelector:"), set_max_comp) };
        if has_max_comp {
            unsafe { msg1_bool_void(self.device, set_max_comp, true) };
        }

        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(|| {
                    #[cfg(target_vendor = "apple")]
                    set_compile_worker_qos();
                    work();
                });
            }
            #[cfg(target_vendor = "apple")]
            set_compile_worker_qos();
            work();
        });

        if has_max_comp {
            unsafe { msg1_bool_void(self.device, set_max_comp, false) };
        }

        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }

        let opts = slots.map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()));
        if opts.iter().any(Option::is_none) {
            return Err("incomplete Metal pipeline compilation".to_string());
        }
        Ok(opts.map(|p| p.expect("checked Some")))
    }

    /// Allocate a unified-memory (`MTLResourceStorageModeShared`) buffer of at least `len_bytes`.
    pub fn alloc_buffer(&self, len_bytes: usize) -> Result<MetalBuffer, String> {
        let actual = len_bytes.max(16);
        let raw = unsafe {
            msg2_usize_usize_id(
                self.device,
                cached_sel!(c"newBufferWithLength:options:"),
                actual,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if raw.is_null() {
            return Err(format!("failed to allocate MetalBuffer ({actual} bytes)"));
        }
        let ptr = unsafe { msg0_ptr(raw, cached_sel!(c"contents")) } as *mut u8;
        if ptr.is_null() {
            unsafe { objc_release(raw) };
            return Err("MetalBuffer.contents returned null".to_string());
        }
        Ok(MetalBuffer {
            raw,
            len_bytes: actual,
            ptr,
        })
    }

    /// Wrap caller-owned page-aligned, page-multiple bytes in a zero-copy `MTLBuffer`
    /// (`newBufferWithBytesNoCopy:length:options:deallocator:nil`).
    ///
    /// Returns `None` if `bytes` is empty, not page-aligned, not a page multiple, or if Metal
    /// declines zero-copy wrapping; callers fall back to copying into a staged `MetalBuffer`.
    ///
    /// # Safety
    /// The caller must keep `bytes` alive, unmoved, and unmodified until the returned
    /// `MetalBuffer` is dropped and all GPU command buffers referencing it have completed.
    pub unsafe fn wrap_bytes_no_copy(&self, bytes: &[u8]) -> Option<MetalBuffer> {
        let page = unsafe { getpagesize() } as usize;
        if page == 0 || bytes.is_empty() {
            return None;
        }
        let addr = bytes.as_ptr() as usize;
        if !addr.is_multiple_of(page) || !bytes.len().is_multiple_of(page) {
            return None;
        }
        let f: unsafe extern "C" fn(Id, Sel, *mut c_void, usize, usize, Id) -> Id =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        let raw = unsafe {
            f(
                self.device,
                cached_sel!(c"newBufferWithBytesNoCopy:length:options:deallocator:"),
                bytes.as_ptr() as *mut c_void,
                bytes.len(),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
                ptr::null_mut(),
            )
        };
        if raw.is_null() {
            return None;
        }
        Some(MetalBuffer {
            raw,
            len_bytes: bytes.len(),
            ptr: bytes.as_ptr() as *mut u8,
        })
    }

    /// Ensure `buf` has capacity for at least `min_bytes` (grow-only, rounds up to 4 KiB).
    pub fn ensure_buffer(&self, buf: &mut MetalBuffer, min_bytes: usize) -> Result<(), String> {
        if buf.len_bytes >= min_bytes {
            return Ok(());
        }
        let grown = min_bytes.next_multiple_of(4096).max(buf.len_bytes * 2);
        *buf = self.alloc_buffer(grown)?;
        Ok(())
    }

    /// Start a new `MTLCommandBuffer` inside an active `AutoreleasePool`.
    ///
    /// Uses `commandBufferWithUnretainedReferences` because all `MetalBuffer`s are owned by the
    /// encoder/decoder session (or caller stack frame) across synchronous `commit_and_wait()`,
    /// avoiding hundreds of per-dispatch Objective-C retain/release operations on every frame.
    pub fn command_buffer<'a>(
        &self,
        _pool: &'a AutoreleasePool,
    ) -> Result<MetalCommandBuffer<'a>, String> {
        let sels = hot_sels();
        let raw = unsafe { msg0_id(self.queue, sels.cmd_buf_unretained) };
        if raw.is_null() {
            return Err(
                "MTLCommandQueue.commandBufferWithUnretainedReferences returned null".to_string(),
            );
        }
        Ok(MetalCommandBuffer {
            raw,
            sels,
            _pool: PhantomData,
        })
    }
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        unsafe {
            objc_release(self.queue);
            objc_release(self.device);
        }
    }
}

pub struct MetalLibrary {
    raw: Id,
}

// SAFETY: `MTLLibrary` is immutable and thread-safe across threads.
unsafe impl Send for MetalLibrary {}
unsafe impl Sync for MetalLibrary {}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw) };
    }
}

pub struct MetalPipeline {
    raw: Id,
    pub max_threads: usize,
    pub simd_width: usize,
}

// SAFETY: `MTLComputePipelineState` is immutable and thread-safe across threads.
unsafe impl Send for MetalPipeline {}
unsafe impl Sync for MetalPipeline {}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw) };
    }
}

/// Grow-only unified-memory GPU+CPU buffer (`MTLResourceStorageModeShared`).
pub struct MetalBuffer {
    raw: Id,
    len_bytes: usize,
    ptr: *mut u8,
}

// SAFETY: `MetalBuffer` owns a retained `MTLBuffer` whose CPU slice access is gated by `&self`/`&mut self`.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len_bytes) }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len_bytes) }
    }

    /// Reinterpret prefix of buffer as `&[T]` (caller ensures GPU is idle on this buffer).
    #[inline]
    pub fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        let bytes = count
            .checked_mul(mem::size_of::<T>())
            .expect("slice overflow");
        assert!(bytes <= self.len_bytes, "MetalBuffer slice out of bounds");
        assert_eq!(
            (self.ptr as usize) % mem::align_of::<T>(),
            0,
            "MetalBuffer alignment mismatch"
        );
        unsafe { core::slice::from_raw_parts(self.ptr as *const T, count) }
    }

    /// Reinterpret prefix of buffer as `&mut [T]` (caller ensures GPU is idle on this buffer).
    #[inline]
    pub fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
        let bytes = count
            .checked_mul(mem::size_of::<T>())
            .expect("slice overflow");
        assert!(bytes <= self.len_bytes, "MetalBuffer slice out of bounds");
        assert_eq!(
            (self.ptr as usize) % mem::align_of::<T>(),
            0,
            "MetalBuffer alignment mismatch"
        );
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut T, count) }
    }

    #[inline]
    pub fn write_slice<T: Copy>(&mut self, src: &[T]) {
        self.as_mut_slice::<T>(src.len()).copy_from_slice(src);
    }

    #[inline]
    pub fn zero_prefix(&mut self, bytes: usize) {
        let n = bytes.min(self.len_bytes);
        unsafe { ptr::write_bytes(self.ptr, 0, n) };
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        unsafe { objc_release(self.raw) };
    }
}

const MAX_TRACKED_BUFFER_SLOTS: usize = 24;

/// Autoreleased `MTLCommandBuffer` scoped to an `AutoreleasePool`.
pub struct MetalCommandBuffer<'a> {
    raw: Id,
    sels: &'static HotMetalSels,
    _pool: PhantomData<&'a AutoreleasePool>,
}

impl<'a> MetalCommandBuffer<'a> {
    pub fn compute_encoder(&self) -> Result<MetalComputeEncoder<'a>, String> {
        let raw = unsafe { msg0_id(self.raw, self.sels.compute_enc) };
        if raw.is_null() {
            return Err("commandBuffer.computeCommandEncoder returned null".to_string());
        }
        Ok(MetalComputeEncoder::new(raw, self.sels))
    }

    pub fn compute_encoder_concurrent(&self) -> Result<MetalComputeEncoder<'a>, String> {
        let raw = unsafe {
            msg1_usize_id(
                self.raw,
                self.sels.compute_enc_type,
                MTL_DISPATCH_TYPE_CONCURRENT,
            )
        };
        if raw.is_null() {
            return Err(
                "commandBuffer.computeCommandEncoderWithDispatchType: returned null".to_string(),
            );
        }
        Ok(MetalComputeEncoder::new(raw, self.sels))
    }

    pub fn blit_encoder(&self) -> Result<MetalBlitEncoder<'a>, String> {
        let raw = unsafe { msg0_id(self.raw, self.sels.blit_enc) };
        if raw.is_null() {
            return Err("commandBuffer.blitCommandEncoder returned null".to_string());
        }
        Ok(MetalBlitEncoder {
            raw,
            sels: self.sels,
            _pool: PhantomData,
        })
    }

    /// Commit and synchronously wait for completion, returning hardware GPU execution time in seconds.
    pub fn commit_and_wait(&self) -> Result<f64, String> {
        unsafe {
            msg0_void(self.raw, self.sels.commit);
            msg0_void(self.raw, self.sels.wait_completed);
            let err = msg0_id(self.raw, self.sels.error);
            if !err.is_null() {
                return Err(error_message(err));
            }
            let t0 = msg0_f64(self.raw, self.sels.gpu_start_time);
            let t1 = msg0_f64(self.raw, self.sels.gpu_end_time);
            Ok((t1 - t0).max(0.0))
        }
    }
}

pub struct MetalComputeEncoder<'a> {
    raw: Id,
    sels: &'static HotMetalSels,
    bound_pso: Cell<Id>,
    bound_bufs: [Cell<(Id, usize)>; MAX_TRACKED_BUFFER_SLOTS],
    _pool: PhantomData<&'a AutoreleasePool>,
}

impl<'a> MetalComputeEncoder<'a> {
    #[inline]
    fn new(raw: Id, sels: &'static HotMetalSels) -> Self {
        Self {
            raw,
            sels,
            bound_pso: Cell::new(ptr::null_mut()),
            bound_bufs: [const { Cell::new((ptr::null_mut(), 0)) }; MAX_TRACKED_BUFFER_SLOTS],
            _pool: PhantomData,
        }
    }

    #[inline]
    pub fn set_pipeline(&self, pso: &MetalPipeline) {
        if self.bound_pso.get() == pso.raw {
            return;
        }
        self.bound_pso.set(pso.raw);
        unsafe { msg1_id_void(self.raw, self.sels.set_pso, pso.raw) };
    }

    #[inline]
    pub fn set_buffer(&self, index: usize, buf: &MetalBuffer, offset: usize) {
        if index < MAX_TRACKED_BUFFER_SLOTS {
            let entry = (buf.raw, offset);
            if self.bound_bufs[index].get() == entry {
                return;
            }
            self.bound_bufs[index].set(entry);
        }
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(self.raw, self.sels.set_buffer, buf.raw, offset, index) };
    }

    #[inline]
    pub fn set_bytes<T: Copy>(&self, index: usize, value: &T) {
        if index < MAX_TRACKED_BUFFER_SLOTS {
            self.bound_bufs[index].set((ptr::null_mut(), 0));
        }
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe {
            f(
                self.raw,
                self.sels.set_bytes,
                (value as *const T).cast::<c_void>(),
                mem::size_of::<T>(),
                index,
            )
        };
    }

    #[inline]
    pub fn dispatch_threadgroups(&self, grid: MTLSize, tpg: MTLSize) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(self.raw, self.sels.dispatch_tgs, grid, tpg) };
    }

    #[inline]
    pub fn dispatch_threadgroups_indirect(
        &self,
        indirect_buf: &MetalBuffer,
        indirect_offset: usize,
        tpg: MTLSize,
    ) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, MTLSize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe {
            f(
                self.raw,
                self.sels.dispatch_tgs_indirect,
                indirect_buf.raw,
                indirect_offset,
                tpg,
            )
        };
    }

    #[inline]
    pub fn dispatch_threads(&self, grid: MTLSize, tpg: MTLSize) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(self.raw, self.sels.dispatch_threads, grid, tpg) };
    }

    #[inline]
    pub fn memory_barrier_resources(&self, buffers: &[&MetalBuffer]) {
        if buffers.is_empty() {
            return;
        }
        let mut ids = [ptr::null_mut(); 8];
        assert!(buffers.len() <= ids.len(), "too many barrier resources");
        for (dst, b) in ids.iter_mut().zip(buffers.iter()) {
            *dst = b.raw;
        }
        let f: unsafe extern "C" fn(Id, Sel, *const Id, usize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe {
            f(
                self.raw,
                self.sels.mem_barrier_resources,
                ids.as_ptr(),
                buffers.len(),
            )
        };
    }

    #[inline]
    pub fn end(self) {
        unsafe { msg0_void(self.raw, self.sels.end_encoding) };
    }
}

pub struct MetalBlitEncoder<'a> {
    raw: Id,
    sels: &'static HotMetalSels,
    _pool: PhantomData<&'a AutoreleasePool>,
}

impl<'a> MetalBlitEncoder<'a> {
    #[inline]
    pub fn fill_buffer(&self, buf: &MetalBuffer, location: usize, length: usize, value: u8) {
        if length == 0 {
            return;
        }
        let f: unsafe extern "C" fn(Id, Sel, Id, NSRange, u8) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe {
            f(
                self.raw,
                self.sels.fill_buffer,
                buf.raw,
                NSRange { location, length },
                value,
            )
        };
    }

    #[inline]
    pub fn copy_buffer(
        &self,
        src: &MetalBuffer,
        src_offset: usize,
        dst: &MetalBuffer,
        dst_offset: usize,
        size: usize,
    ) {
        if size == 0 {
            return;
        }
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, Id, usize, usize) =
            unsafe { mem::transmute(objc_msgSend as *const ()) };
        unsafe {
            f(
                self.raw,
                self.sels.copy_buffer,
                src.raw,
                src_offset,
                dst.raw,
                dst_offset,
                size,
            )
        };
    }

    #[inline]
    pub fn end(self) {
        unsafe { msg0_void(self.raw, self.sels.end_encoding) };
    }
}

/// Assemble an MSL source string by prepending `<metal_stdlib>`, exact `DCT4/8/16/32` tables
/// generated from `crate::transform`, `shaders/gsc4_common.metal`, and `body`.
pub fn assemble_msl(body: &str) -> String {
    let common = include_str!("../shaders/gsc4_common.metal");
    let tables = crate::transform::msl_dct_tables();
    let mut out = String::with_capacity(tables.len() + common.len() + body.len() + 128);
    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    out.push_str(&tables);
    out.push('\n');
    out.push_str(common);
    out.push('\n');
    out.push_str(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{YCoCgFrame, rgb_to_ycocg, ycocg_to_rgb};
    use crate::filter::{FilterMode, apply_postfilter};
    use crate::predict::{
        CheckerBorders, CoarseLayer, IntraPred, mc_block_qpel, predict_checker_nxn,
        predict_coarse_block,
    };
    use crate::transform::{TxType, dequantize_and_inv_tx_2d, forward_tx, inverse_tx};

    const DSP_TEST_KERNEL: &str = r#"
struct DspParams {
    uint w;
    uint h;
    uint x0;
    uint y0;
    uint n;
    int mvx_q;
    int mvy_q;
    uint plane;
    uint mode;
    uint tx;
    int qstep;
    uint cw;
    uint ch;
};

kernel void k_test_ycocg_roundtrip(
    device const uchar* bgra [[buffer(0)]],
    device short* out_y [[buffer(1)]],
    device short* out_co [[buffer(2)]],
    device short* out_cg [[buffer(3)]],
    device uchar* out_bgra [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uchar b = bgra[gid * 4 + 0];
    uchar g = bgra[gid * 4 + 1];
    uchar r = bgra[gid * 4 + 2];
    short3 ycc = rgb_to_ycocg(r, g, b);
    out_y[gid] = ycc.x;
    out_co[gid] = ycc.y;
    out_cg[gid] = ycc.z;
    uchar3 rgb = ycocg_to_rgb(ycc.x, ycc.y, ycc.z);
    out_bgra[gid * 4 + 0] = rgb.z;
    out_bgra[gid * 4 + 1] = rgb.y;
    out_bgra[gid * 4 + 2] = rgb.x;
    out_bgra[gid * 4 + 3] = 255;
}

kernel void k_test_tx_fwd_inv(
    device const short* resid [[buffer(0)]],
    device int* coeffs [[buffer(1)]],
    device short* inv_out [[buffer(2)]],
    constant DspParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup int tg_tmp[1024];
    threadgroup int tg_c[1024];
    threadgroup short tg_r[1024];
    uint cnt = p.n * p.n;
    for (uint i = tid; i < cnt; i += 32) {
        tg_r[i] = resid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_forward_tx(tg_r, p.n, p.tx, tg_c, tg_tmp, tid);
    for (uint i = tid; i < cnt; i += 32) {
        coeffs[i] = tg_c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_inverse_tx(tg_c, p.n, p.tx, tg_r, tg_tmp, tid);
    for (uint i = tid; i < cnt; i += 32) {
        inv_out[i] = tg_r[i];
    }
}

kernel void k_test_dequant_inv(
    device const short* q2d [[buffer(0)]],
    device short* out_res [[buffer(1)]],
    constant DspParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup int tg_tmp[1024];
    threadgroup int tg_dq[1024];
    threadgroup short tg_out[1024];
    tg_dequant_and_inv_tx_2d(q2d, p.n, p.tx, p.qstep, tg_out, tg_dq, tg_tmp, tid);
    uint cnt = p.n * p.n;
    for (uint i = tid; i < cnt; i += 32) {
        out_res[i] = tg_out[i];
    }
}

kernel void k_test_qpel(
    device const short* ref_plane [[buffer(0)]],
    device short* out_blk [[buffer(1)]],
    constant DspParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup int tg_h[39 * 32];
    threadgroup short tg_out[1024];
    tg_mc_block_qpel(ref_plane, p.w, p.h, p.x0, p.y0, p.n, p.mvx_q, p.mvy_q, p.plane, tg_out, tg_h, tid);
    uint cnt = p.n * p.n;
    for (uint i = tid; i < cnt; i += 32) {
        out_blk[i] = tg_out[i];
    }
}

kernel void k_test_coarse_pred(
    device const short* coarse_plane [[buffer(0)]],
    device short* out_blk [[buffer(1)]],
    constant DspParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup short tg_out[1024];
    tg_predict_coarse_block(coarse_plane, p.cw, p.ch, p.plane, p.x0, p.y0, p.n, p.mode, tg_out, tid);
    uint cnt = p.n * p.n;
    for (uint i = tid; i < cnt; i += 32) {
        out_blk[i] = tg_out[i];
    }
}

kernel void k_test_checker_pred(
    device const short* recon_plane [[buffer(0)]],
    device const uchar* ready [[buffer(1)]],
    device short* out_blk [[buffer(2)]],
    constant DspParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup CheckerBordersTG cb;
    threadgroup short tg_out[1024];
    uint bw = (p.w + 7u) / 8u;
    uint bh = (p.h + 7u) / 8u;
    tg_gather_checker_borders(recon_plane, p.w, p.h, ready, bw, bh, p.x0 / 8u, p.y0 / 8u, p.n, short(p.qstep), cb, tid);
    tg_predict_checker_nxn(cb, p.plane, p.mode, tg_out, tid);
    uint cnt = p.n * p.n;
    for (uint i = tid; i < cnt; i += 32) {
        out_blk[i] = tg_out[i];
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DspParams {
        w: u32,
        h: u32,
        x0: u32,
        y0: u32,
        n: u32,
        mvx_q: i32,
        mvy_q: i32,
        plane: u32,
        mode: u32,
        tx: u32,
        qstep: i32,
        cw: u32,
        ch: u32,
    }

    #[test]
    fn metal_dsp_primitives_are_bit_exact_with_cpu() {
        if !MetalContext::has_capable_gpu() {
            eprintln!("skipping Metal DSP test: no Apple7+ GPU available");
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        let src = assemble_msl(DSP_TEST_KERNEL);
        let lib = ctx
            .compile_library(&src)
            .expect("compile MSL DSP test library");

        let pso_ycocg = ctx.make_pipeline(&lib, "k_test_ycocg_roundtrip").unwrap();
        let pso_tx = ctx.make_pipeline(&lib, "k_test_tx_fwd_inv").unwrap();
        let pso_dq = ctx.make_pipeline(&lib, "k_test_dequant_inv").unwrap();
        let pso_qpel = ctx.make_pipeline(&lib, "k_test_qpel").unwrap();
        let pso_coarse = ctx.make_pipeline(&lib, "k_test_coarse_pred").unwrap();
        let pso_checker = ctx.make_pipeline(&lib, "k_test_checker_pred").unwrap();

        // 1. BGRA <-> YCoCg-R exhaustive sample check
        {
            let count = 4096u32;
            let mut bgra = vec![0u8; count as usize * 4];
            let mut rng = 0x1234_5678_9abc_def0u64;
            for px in bgra.as_chunks_mut::<4>().0 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                px[0] = (rng >> 16) as u8;
                px[1] = (rng >> 24) as u8;
                px[2] = (rng >> 32) as u8;
                px[3] = 255;
            }
            let mut b_in = ctx.alloc_buffer(bgra.len()).unwrap();
            b_in.write_slice(&bgra);
            let b_y = ctx.alloc_buffer(count as usize * 2).unwrap();
            let b_co = ctx.alloc_buffer(count as usize * 2).unwrap();
            let b_cg = ctx.alloc_buffer(count as usize * 2).unwrap();
            let b_out = ctx.alloc_buffer(bgra.len()).unwrap();

            let pool = AutoreleasePool::new();
            let cb = ctx.command_buffer(&pool).unwrap();
            let enc = cb.compute_encoder().unwrap();
            enc.set_pipeline(&pso_ycocg);
            enc.set_buffer(0, &b_in, 0);
            enc.set_buffer(1, &b_y, 0);
            enc.set_buffer(2, &b_co, 0);
            enc.set_buffer(3, &b_cg, 0);
            enc.set_buffer(4, &b_out, 0);
            enc.set_bytes(5, &count);
            enc.dispatch_threads(MTLSize::new(count as usize, 1, 1), MTLSize::new(64, 1, 1));
            enc.end();
            cb.commit_and_wait().unwrap();

            let gy = b_y.as_slice::<i16>(count as usize);
            let gco = b_co.as_slice::<i16>(count as usize);
            let gcg = b_cg.as_slice::<i16>(count as usize);
            let gout = b_out.as_slice::<u8>(bgra.len());
            for i in 0..count as usize {
                let (cy, cco, ccg) = rgb_to_ycocg(bgra[i * 4 + 2], bgra[i * 4 + 1], bgra[i * 4]);
                assert_eq!((gy[i], gco[i], gcg[i]), (cy, cco, ccg));
                let (r, g, b) = ycocg_to_rgb(cy, cco, ccg);
                assert_eq!((gout[i * 4 + 2], gout[i * 4 + 1], gout[i * 4]), (r, g, b));
            }
        }

        // 2. Forward & Inverse transforms + dequantize_and_inv_tx_2d for N = 4, 8, 16, 32 x all TxTypes
        {
            let mut b_res = ctx.alloc_buffer(1024 * 2).unwrap();
            let b_coeff = ctx.alloc_buffer(1024 * 4).unwrap();
            let b_inv = ctx.alloc_buffer(1024 * 2).unwrap();
            let mut b_q2d = ctx.alloc_buffer(1024 * 2).unwrap();

            let mut rng = 0xdead_beef_cafe_babeu64;
            for &n in &[4usize, 8, 16, 32] {
                let cnt = n * n;
                let mut resid = vec![0i16; cnt];
                let mut q2d = vec![0i16; cnt];
                for i in 0..cnt {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    resid[i] = ((rng >> 48) as i32 % 511 - 255) as i16;
                    q2d[i] = if (rng & 3) == 0 {
                        (((rng >> 32) as i32 % 31) - 15) as i16
                    } else {
                        0
                    };
                }
                b_res.write_slice(&resid);
                b_q2d.write_slice(&q2d);

                let tx_list: &[TxType] = if n == 32 {
                    &[TxType::DctDct, TxType::HDct, TxType::VDct, TxType::Idtx]
                } else {
                    &TxType::ALL
                };

                for &tx in tx_list {
                    let mut cpu_c = vec![0i32; cnt];
                    let mut cpu_inv = vec![0i16; cnt];
                    forward_tx(&resid, n, tx, &mut cpu_c);
                    inverse_tx(&cpu_c, n, tx, &mut cpu_inv);

                    let params = DspParams {
                        n: n as u32,
                        tx: tx as u32,
                        qstep: 28,
                        ..Default::default()
                    };
                    let pool = AutoreleasePool::new();
                    let cb = ctx.command_buffer(&pool).unwrap();
                    let enc = cb.compute_encoder().unwrap();
                    enc.set_pipeline(&pso_tx);
                    enc.set_buffer(0, &b_res, 0);
                    enc.set_buffer(1, &b_coeff, 0);
                    enc.set_buffer(2, &b_inv, 0);
                    enc.set_bytes(3, &params);
                    enc.dispatch_threadgroups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
                    enc.end();
                    cb.commit_and_wait().unwrap();

                    assert_eq!(
                        b_coeff.as_slice::<i32>(cnt),
                        &cpu_c[..],
                        "fwd_tx mismatch n={n} tx={tx:?}"
                    );
                    assert_eq!(
                        b_inv.as_slice::<i16>(cnt),
                        &cpu_inv[..],
                        "inv_tx mismatch n={n} tx={tx:?}"
                    );

                    // Also check dequantize_and_inv_tx_2d (including DpcmH/DpcmV closed-loop!)
                    let mut cpu_dq = vec![0i16; cnt];
                    dequantize_and_inv_tx_2d(&q2d, n, tx, 28, &mut cpu_dq);
                    let cb2 = ctx.command_buffer(&pool).unwrap();
                    let enc2 = cb2.compute_encoder().unwrap();
                    enc2.set_pipeline(&pso_dq);
                    enc2.set_buffer(0, &b_q2d, 0);
                    enc2.set_buffer(1, &b_inv, 0);
                    enc2.set_bytes(2, &params);
                    enc2.dispatch_threadgroups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
                    enc2.end();
                    cb2.commit_and_wait().unwrap();
                    assert_eq!(
                        b_inv.as_slice::<i16>(cnt),
                        &cpu_dq[..],
                        "dequant_inv mismatch n={n} tx={tx:?}"
                    );
                }
            }
        }

        // 3. 8-tap qpel MC across all 16 sub-pel phases, negative MVs, edge clamping, N = 8, 16, 32
        {
            let w = 67usize;
            let h = 53usize;
            let mut ref_p = vec![0i16; w * h];
            for y in 0..h {
                for x in 0..w {
                    ref_p[y * w + x] = ((x * 7 + y * 13 + (x ^ y) * 3) % 511) as i16 - 255;
                }
            }
            let mut b_ref = ctx.alloc_buffer(ref_p.len() * 2).unwrap();
            b_ref.write_slice(&ref_p);
            let b_out = ctx.alloc_buffer(1024 * 2).unwrap();

            for &n in &[8usize, 16, 32] {
                for &plane in &[0usize, 1] {
                    for fx in 0..4i16 {
                        for fy in 0..4i16 {
                            let mvx = -7 * 4 + fx;
                            let mvy = 5 * 4 + fy;
                            let mut cpu_out = vec![0i16; n * n];
                            mc_block_qpel(&ref_p, w, h, 8, 8, n, mvx, mvy, plane, &mut cpu_out);
                            let params = DspParams {
                                w: w as u32,
                                h: h as u32,
                                x0: 8,
                                y0: 8,
                                n: n as u32,
                                mvx_q: mvx as i32,
                                mvy_q: mvy as i32,
                                plane: plane as u32,
                                ..Default::default()
                            };
                            let pool = AutoreleasePool::new();
                            let cb = ctx.command_buffer(&pool).unwrap();
                            let enc = cb.compute_encoder().unwrap();
                            enc.set_pipeline(&pso_qpel);
                            enc.set_buffer(0, &b_ref, 0);
                            enc.set_buffer(1, &b_out, 0);
                            enc.set_bytes(2, &params);
                            enc.dispatch_threadgroups(
                                MTLSize::new(1, 1, 1),
                                MTLSize::new(32, 1, 1),
                            );
                            enc.end();
                            cb.commit_and_wait().unwrap();
                            assert_eq!(
                                b_out.as_slice::<i16>(n * n),
                                &cpu_out[..],
                                "qpel mismatch n={n} plane={plane} fx={fx} fy={fy}"
                            );
                        }
                    }
                }
            }
        }

        // 4. Coarse-to-fine & Checkerboard intra prediction across all modes and N = 8, 16, 32
        {
            let w = 64usize;
            let h = 64usize;
            let mut frame = YCoCgFrame::new(w, h);
            for i in 0..(w * h) {
                frame.y[i] = ((i * 37 + 19) % 256) as i16;
                frame.co[i] = ((i * 53 + 7) % 511) as i16 - 255;
                frame.cg[i] = ((i * 29 + 3) % 511) as i16 - 255;
            }
            let coarse = CoarseLayer::from_frame(&frame);
            let mut b_cy = ctx.alloc_buffer(coarse.y.len() * 2).unwrap();
            b_cy.write_slice(&coarse.y);
            let mut b_rec = ctx.alloc_buffer(frame.co.len() * 2).unwrap();
            b_rec.write_slice(&frame.co);
            let bw = w.div_ceil(8);
            let bh = h.div_ceil(8);
            let mut ready = vec![false; bw * bh];
            for by in 0..bh {
                for bx in 0..bw {
                    ready[by * bw + bx] = ((bx + by) & 1) == 0;
                }
            }
            let ready_u8: Vec<u8> = ready.iter().map(|&r| u8::from(r)).collect();
            let mut b_ready = ctx.alloc_buffer(ready_u8.len()).unwrap();
            b_ready.write_slice(&ready_u8);
            let b_out = ctx.alloc_buffer(1024 * 2).unwrap();

            for &n in &[8usize, 16, 32] {
                for &mode in &IntraPred::COARSE_MODES {
                    let mut cpu_out = vec![0i16; n * n];
                    predict_coarse_block(&coarse, 0, 16, 16, n, mode, &mut cpu_out);
                    let params = DspParams {
                        x0: 16,
                        y0: 16,
                        n: n as u32,
                        plane: 0,
                        mode: mode as u32,
                        cw: coarse.cw as u32,
                        ch: coarse.ch as u32,
                        ..Default::default()
                    };
                    let pool = AutoreleasePool::new();
                    let cb = ctx.command_buffer(&pool).unwrap();
                    let enc = cb.compute_encoder().unwrap();
                    enc.set_pipeline(&pso_coarse);
                    enc.set_buffer(0, &b_cy, 0);
                    enc.set_buffer(1, &b_out, 0);
                    enc.set_bytes(2, &params);
                    enc.dispatch_threadgroups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
                    enc.end();
                    cb.commit_and_wait().unwrap();
                    assert_eq!(
                        b_out.as_slice::<i16>(n * n),
                        &cpu_out[..],
                        "coarse mismatch n={n} mode={mode:?}"
                    );
                }
            }

            // Checkerboard modes on Odd 8x8 block (bx=3, by=2)
            for &mode in &IntraPred::CHECKER_MODES {
                let mut cpu_out = vec![0i16; 64];
                let cb_cpu =
                    CheckerBorders::gather_nxn(&frame.co, w, h, &ready, bw, bh, 3, 2, 8, -17);
                predict_checker_nxn(&cb_cpu, 1, mode, &mut cpu_out);
                let params = DspParams {
                    w: w as u32,
                    h: h as u32,
                    x0: 24,
                    y0: 16,
                    n: 8,
                    plane: 1,
                    mode: mode as u32,
                    qstep: -17,
                    ..Default::default()
                };
                let pool = AutoreleasePool::new();
                let cb = ctx.command_buffer(&pool).unwrap();
                let enc = cb.compute_encoder().unwrap();
                enc.set_pipeline(&pso_checker);
                enc.set_buffer(0, &b_rec, 0);
                enc.set_buffer(1, &b_ready, 0);
                enc.set_buffer(2, &b_out, 0);
                enc.set_bytes(3, &params);
                enc.dispatch_threadgroups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
                enc.end();
                cb.commit_and_wait().unwrap();
                assert_eq!(
                    b_out.as_slice::<i16>(64),
                    &cpu_out[..],
                    "checker mismatch mode={mode:?}"
                );
            }

            // Keep FilterMode/apply_postfilter used in test module sanity
            let mut f2 = frame.clone();
            apply_postfilter(&mut f2, &ready, 32, FilterMode::DeblockAndDering);
        }
    }

    #[test]
    fn metal_parallel_pipeline_compile_and_error_propagation() {
        if !MetalContext::has_capable_gpu() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        let src = r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void k_par_0(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = gid + 1u; }
            kernel void k_par_1(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = gid + 2u; }
            kernel void k_par_2(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = gid + 3u; }
            kernel void k_par_3(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = gid + 4u; }
        "#;
        let lib = ctx.compile_library(src).expect("compile_library");
        let psos = ctx
            .make_pipelines(&lib, ["k_par_0", "k_par_1", "k_par_2", "k_par_3"])
            .expect("parallel make_pipelines");
        let buf = ctx.alloc_buffer(16).expect("alloc_buffer");
        for (idx, pso) in psos.iter().enumerate() {
            assert!(pso.max_threads >= 32);
            let pool = AutoreleasePool::new();
            let cb = ctx.command_buffer(&pool).unwrap();
            let enc = cb.compute_encoder().unwrap();
            enc.set_pipeline(pso);
            enc.set_buffer(0, &buf, 0);
            enc.dispatch_threads(MTLSize::new(4, 1, 1), MTLSize::new(4, 1, 1));
            enc.end();
            cb.commit_and_wait().unwrap();
            assert_eq!(buf.as_slice::<u32>(4)[0], (idx as u32) + 1);
        }

        let err = match ctx.make_pipelines(&lib, ["k_par_0", "k_missing_fn", "k_par_2"]) {
            Ok(_) => panic!("missing function must fail"),
            Err(e) => e,
        };
        assert!(err.contains("k_missing_fn"), "unexpected error: {err}");

        let compile_err = match ctx.compile_library("kernel void broken( { invalid_type x; }") {
            Ok(_) => panic!("invalid MSL source must fail"),
            Err(e) => e,
        };
        assert!(
            !compile_err.trim().is_empty(),
            "expected non-empty Metal compiler diagnostic"
        );
    }
}
