// The CUDA runtime API, translated into driver API calls.
//
// This exists because stock libcudart cannot run on top of a remoted driver:
// it calls cuGetExportTable immediately after cuInit and refuses to initialise
// without a table of undocumented internal driver function pointers, which
// cannot be forwarded because they are addresses in the server's process. See
// the design document.
//
// So the runtime stops here instead. Everything below is expressed in driver
// API calls, which our libcuda.so.1 remotes. The server stays purely
// driver-level and unchanged.
//
// Definitions here are strong and override the weak, logging ones in
// client/generated/cudart_stubs.cpp.

#include <atomic>
#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "client/rpc.h"
#include "client/muse_arena.h"

#if CUDART_VERSION >= 13000
static_assert(CUDART_VERSION == 13020, "Expected CUDA 13.2 headers");
// The shared driver shim still exports the 12.8 capture ABI.
extern "C" CUresult cuStreamGetCaptureInfo_v2(
    CUstream, CUstreamCaptureStatus*, cuuint64_t*, CUgraph*,
    const CUgraphNode**, size_t*);
#endif

namespace {

// Every global below that a CUDA call can reach is allocated and never
// destroyed. Threads keep calling in while the process exits - a thread's
// late thread-local destructors free device memory, say - and a mutex or
// container that static destruction has already taken down is undefined
// behaviour (on libc++ a destroyed mutex throws, from places that cannot).

// ---------------------------------------------------------------------------
// Error state
// ---------------------------------------------------------------------------
//
// The runtime remembers the last error per thread and clears it on read; the
// driver does not, so we keep that state here.

thread_local cudaError_t t_last_error = cudaSuccess;

cudaError_t from_cu(CUresult r) {
  switch (r) {
    case CUDA_SUCCESS: return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE: return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY: return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NOT_INITIALIZED: return cudaErrorInitializationError;
    case CUDA_ERROR_DEINITIALIZED: return cudaErrorCudartUnloading;
    case CUDA_ERROR_NO_DEVICE: return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE: return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_IMAGE: return cudaErrorInvalidKernelImage;
    case CUDA_ERROR_INVALID_CONTEXT: return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_INVALID_HANDLE: return cudaErrorInvalidResourceHandle;
    case CUDA_ERROR_NOT_FOUND: return cudaErrorSymbolNotFound;
    case CUDA_ERROR_NOT_READY: return cudaErrorNotReady;
    case CUDA_ERROR_ILLEGAL_ADDRESS: return cudaErrorIllegalAddress;
    case CUDA_ERROR_LAUNCH_FAILED: return cudaErrorLaunchFailure;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: return cudaErrorLaunchOutOfResources;
    case CUDA_ERROR_LAUNCH_TIMEOUT: return cudaErrorLaunchTimeout;
    case CUDA_ERROR_NOT_SUPPORTED: return cudaErrorNotSupported;
    case CUDA_ERROR_FILE_NOT_FOUND: return cudaErrorFileNotFound;
    default: return cudaErrorUnknown;
  }
}

// Records the error the runtime should report from cudaGetLastError.
cudaError_t record(cudaError_t e) {
  if (e != cudaSuccess) t_last_error = e;
  return e;
}

cudaError_t record_cu(CUresult r) { return record(from_cu(r)); }

// ---------------------------------------------------------------------------
// Device and context
// ---------------------------------------------------------------------------
//
// The runtime binds a primary context to each device lazily on first use and
// keeps a current device per thread. We reproduce that here.

auto& g_ctx_mu = *new std::mutex();
// device ordinal -> retained context
auto& g_primary = *new std::map<int, CUcontext>();
bool g_inited = false;

thread_local int t_device = 0;

// Whether this thread's context is already current, so a runtime call need
// not send cuCtxSetCurrent first. Every request names the client thread that
// sent it, so that the server can keep each thread's current context apart;
// then nothing another thread does can change this one's - except releasing
// the context itself, which cudaDeviceReset does for every thread at once.
// So instead of a flag, a generation: this thread's selection holds while it
// matches the process's, and a reset moves the process's on. Zero never
// matches.
std::atomic<uint64_t> g_ctx_gen{1};
thread_local uint64_t t_ctx_gen = 0;

CUresult ensure_init() {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  if (g_inited) return CUDA_SUCCESS;
  CUresult r = cuInit(0);
  if (r == CUDA_SUCCESS) g_inited = true;
  return r;
}

// Retains and makes current the primary context for this thread's device.
CUresult ensure_context() {
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return r;
  if (t_ctx_gen == g_ctx_gen.load(std::memory_order_relaxed)) {
    return CUDA_SUCCESS;
  }

  CUcontext ctx = nullptr;
  uint64_t gen = 0;
  {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    // Read with the context it describes: a reset that lands after this
    // leaves the selection below already stale, and the next call selects
    // again.
    gen = g_ctx_gen.load(std::memory_order_relaxed);
    auto it = g_primary.find(t_device);
    if (it != g_primary.end()) {
      ctx = it->second;
    } else {
      CUdevice dev;
      r = cuDeviceGet(&dev, t_device);
      if (r != CUDA_SUCCESS) return r;
      r = cuDevicePrimaryCtxRetain(&ctx, dev);
      if (r != CUDA_SUCCESS) return r;
      g_primary[t_device] = ctx;
    }
  }
  r = cuCtxSetCurrent(ctx);
  if (r == CUDA_SUCCESS) t_ctx_gen = gen;
  return r;
}

// ---------------------------------------------------------------------------
// Allocation tracking
// ---------------------------------------------------------------------------
//
// cudaMemcpyDefault asks us to infer from the pointer whether each side is
// host or device. With remoting we cannot probe a device pointer, since it is
// an address in the server's process, so we remember what we handed out.

auto& g_alloc_mu = *new std::mutex();
auto& g_device_allocs = *new std::map<CUdeviceptr, size_t>();

void note_alloc(CUdeviceptr p, size_t n) {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  g_device_allocs[p] = n;
}

void forget_alloc(CUdeviceptr p) {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  g_device_allocs.erase(p);
}

bool is_device_ptr(const void* p) {
  if (!p) return false;
  auto v = reinterpret_cast<CUdeviceptr>(p);
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  auto it = g_device_allocs.upper_bound(v);
  if (it == g_device_allocs.begin()) return false;
  --it;
  return v >= it->first && v < it->first + it->second;
}

// Resolves cudaMemcpyDefault to a concrete direction.
cudaMemcpyKind resolve_kind(void* dst, const void* src, cudaMemcpyKind kind) {
  if (kind != cudaMemcpyDefault) return kind;
  const bool d = is_device_ptr(dst);
  const bool s = is_device_ptr(src);
  if (d && s) return cudaMemcpyDeviceToDevice;
  if (d) return cudaMemcpyHostToDevice;
  if (s) return cudaMemcpyDeviceToHost;
  return cudaMemcpyHostToHost;
}

CUresult do_memcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind,
                   CUstream stream, bool async) {
  switch (resolve_kind(dst, src, kind)) {
    case cudaMemcpyHostToDevice:
      return async ? cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(dst), src,
                                       n, stream)
                   : cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dst), src, n);
    case cudaMemcpyDeviceToHost:
      return async ? cuMemcpyDtoHAsync(dst, reinterpret_cast<CUdeviceptr>(
                                                const_cast<void*>(src)),
                                       n, stream)
                   : cuMemcpyDtoH(dst, reinterpret_cast<CUdeviceptr>(
                                           const_cast<void*>(src)), n);
    case cudaMemcpyDeviceToDevice:
      return async ? cuMemcpyDtoDAsync(
                         reinterpret_cast<CUdeviceptr>(dst),
                         reinterpret_cast<CUdeviceptr>(const_cast<void*>(src)),
                         n, stream)
                   : cuMemcpyDtoD(
                         reinterpret_cast<CUdeviceptr>(dst),
                         reinterpret_cast<CUdeviceptr>(const_cast<void*>(src)),
                         n);
    case cudaMemcpyHostToHost:
      // Both sides are ours; no reason to involve the GPU at all.
      std::memcpy(dst, src, n);
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

// ---------------------------------------------------------------------------
// Module and kernel registration
// ---------------------------------------------------------------------------
//
// nvcc emits calls to these hidden entry points in every translation unit that
// contains device code. They are how a host function pointer comes to stand
// for a kernel, which is what cudaLaunchKernel is given.
//
// Modules load lazily. PyTorch's device code runs to hundreds of megabytes and
// most of it is never used in a given process, so shipping every fatbin at
// import time would be slow for no benefit.

struct Module {
  const void* image = nullptr;  // owned by the calling library, lives as long
  CUmodule loaded = nullptr;
  bool tried = false;
};

struct Kernel {
  Module* module = nullptr;
  std::string device_name;
  CUfunction fn = nullptr;
  // Answers to cudaOccupancyMaxActiveBlocksPerMultiprocessor, by device, block
  // size, dynamic shared memory and flags. The answer is a property of the
  // kernel and those and of nothing that changes, and llama.cpp asks before
  // nearly every launch: 24 round trips per generated token. Kept here so it
  // goes when the kernel does.
  std::map<std::tuple<int, int, size_t, unsigned int>, int> occupancy;
};

auto& g_reg_mu = *new std::mutex();
auto& g_modules = *new std::vector<Module*>();
// host function pointer -> kernel
auto& g_kernels = *new std::map<const void*, Kernel>();
// host variable -> device symbol
auto& g_vars = *new std::map<const void*, std::string>();

// Loads a module the first time one of its kernels is launched.
CUresult ensure_module(Module* m) {
  if (m->loaded) return CUDA_SUCCESS;
  if (m->tried) return CUDA_ERROR_INVALID_IMAGE;
  m->tried = true;
  // Loading ships the whole image to the server. The math libraries carry very
  // large fatbins, so the size is worth seeing: it is the main cost of the
  // first launch of any kernel from a given library.
  const size_t bytes = rgpu::image_size(m->image);
  if (bytes > (1u << 20)) {
    rgpu::log("shipping a %.1f MiB module image to the server",
              double(bytes) / (1 << 20));
  }
  CUresult r = cuModuleLoadData(&m->loaded, m->image);
  if (r != CUDA_SUCCESS) {
    rgpu::log("cuModuleLoadData failed (%d) while loading a registered fatbin",
              r);
    m->loaded = nullptr;
  }
  return r;
}

CUresult resolve_kernel(const void* host_fn, CUfunction* out) {
  std::lock_guard<std::mutex> lk(g_reg_mu);
  auto it = g_kernels.find(host_fn);
  if (it == g_kernels.end()) {
    rgpu::log("launch of an unregistered host function %p", host_fn);
    return CUDA_ERROR_NOT_FOUND;
  }
  Kernel& k = it->second;
  if (k.fn) {
    *out = k.fn;
    return CUDA_SUCCESS;
  }
  CUresult r = ensure_module(k.module);
  if (r != CUDA_SUCCESS) return r;
  r = cuModuleGetFunction(&k.fn, k.module->loaded, k.device_name.c_str());
  if (r != CUDA_SUCCESS) {
    rgpu::log("cuModuleGetFunction(%s) failed (%d)", k.device_name.c_str(), r);
    return r;
  }
  *out = k.fn;
  return CUDA_SUCCESS;
}

// The wrapper nvcc passes to __cudaRegisterFatBinary. Its `data` field points
// at the fatbin image proper, whose length the shim works out from its header.
struct FatBinWrapper {
  int magic;
  int version;
  const unsigned long long* data;
  void* filename_or_fatbins;
};
constexpr int kFatBinWrapperMagic = 0x466243b1;

// ---------------------------------------------------------------------------
// Launch configuration
// ---------------------------------------------------------------------------
//
// The <<<>>> syntax lowers to a push of the configuration, then a call to the
// kernel's host stub, which pops it back off.

struct CallConfig {
  dim3 grid;
  dim3 block;
  size_t shared;
  cudaStream_t stream;
};
thread_local std::vector<CallConfig> t_configs;

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Version and error reporting
// ---------------------------------------------------------------------------

cudaError_t cudaRuntimeGetVersion(int* runtimeVersion) {
  if (!runtimeVersion) return record(cudaErrorInvalidValue);
  *runtimeVersion = CUDART_VERSION;
  return cudaSuccess;
}

cudaError_t cudaDriverGetVersion(int* driverVersion) {
  if (!driverVersion) return record(cudaErrorInvalidValue);
  return record_cu(cuDriverGetVersion(driverVersion));
}

cudaError_t cudaGetLastError(void) {
  cudaError_t e = t_last_error;
  t_last_error = cudaSuccess;
  return e;
}

cudaError_t cudaPeekAtLastError(void) { return t_last_error; }

const char* cudaGetErrorString(cudaError_t error) {
  switch (error) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInitializationError: return "initialization error";
    case cudaErrorNoDevice: return "no CUDA-capable device is detected";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorNotSupported: return "operation not supported";
    case cudaErrorNotReady: return "device not ready";
    case cudaErrorSymbolNotFound: return "named symbol not found";
    case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    case cudaErrorIllegalAddress: return "an illegal memory access was encountered";
    case cudaErrorLaunchFailure: return "unspecified launch failure";
    default: return "unknown error";
  }
}

const char* cudaGetErrorName(cudaError_t error) {
  switch (error) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError: return "cudaErrorInitializationError";
    case cudaErrorNoDevice: return "cudaErrorNoDevice";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    case cudaErrorNotReady: return "cudaErrorNotReady";
    default: return "cudaErrorUnknown";
  }
}

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

cudaError_t cudaGetDeviceCount(int* count) {
  if (!count) return record(cudaErrorInvalidValue);
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuDeviceGetCount(count));
}

cudaError_t cudaGetDevice(int* device) {
  if (!device) return record(cudaErrorInvalidValue);
  *device = t_device;
  return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return record_cu(r);
  int count = 0;
  r = cuDeviceGetCount(&count);
  if (r != CUDA_SUCCESS) return record_cu(r);
  if (device < 0 || device >= count) return record(cudaErrorInvalidDevice);
  if (device != t_device) {
    t_device = device;
    t_ctx_gen = 0;  // the new device needs its own context made current
  }
  return record_cu(ensure_context());
}

// cudaDeviceAttr and CU_DEVICE_ATTRIBUTE_* share their numeric values by
// design, so the enum passes straight through.
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  if (!value) return record(cudaErrorInvalidValue);
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdevice dev;
  r = cuDeviceGet(&dev, device);
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuDeviceGetAttribute(
      value, static_cast<CUdevice_attribute>(attr), dev));
}

// The id is the server's, as "domain:bus:device.function". It is built from
// three attributes that already cross the wire rather than a call of its own.
cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
  if (!pciBusId || len <= 0) return record(cudaErrorInvalidValue);
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdevice dev;
  r = cuDeviceGet(&dev, device);
  if (r != CUDA_SUCCESS) return record_cu(r);
  int domain = 0, bus = 0, slot = 0;
  if ((r = cuDeviceGetAttribute(&domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, dev)) != CUDA_SUCCESS ||
      (r = cuDeviceGetAttribute(&bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev)) != CUDA_SUCCESS ||
      (r = cuDeviceGetAttribute(&slot, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, dev)) != CUDA_SUCCESS)
    return record_cu(r);
  int n = std::snprintf(pciBusId, len, "%04x:%02x:%02x.0", domain, bus, slot);
  if (n < 0 || n >= len) return record(cudaErrorInvalidValue);
  return record(cudaSuccess);
}

// --- device properties ------------------------------------------------------
//
// cudaDeviceProp is the driver's device attributes laid out as a struct, so it
// is built from a table: which attribute fills which field. Every field the
// driver can answer is in it. Leaving one out is not harmless: a caller reads
// zero as the device's answer and acts on it. llama.cpp chooses how its
// quantized matrix multiplies run from sharedMemPerBlockOptin, and with that
// reported as zero it took a different path and produced different numbers
// from the same GPU.
//
// What is left at zero on purpose is what describes the GPU's host rather than
// the GPU. The server's GPU can use a host pointer for registered memory, read
// pageable host memory, or share an event with another process, but the host
// in question is the server and the caller's memory is here. Advertising those
// would invite calls this library refuses. managedMemory, canMapHostMemory and
// cooperativeLaunch were passed on before this table existed and still are.
struct PropField {
  CUdevice_attribute attr;
  size_t offset;
  bool wide;  // a size_t field; every other one is an int
};
#define RGPU_INT(attr, field) \
  {CU_DEVICE_ATTRIBUTE_##attr, offsetof(cudaDeviceProp, field), false}
#define RGPU_SIZE(attr, field) \
  {CU_DEVICE_ATTRIBUTE_##attr, offsetof(cudaDeviceProp, field), true}
const PropField kPropFields[] = {
#if CUDART_VERSION < 13000
    // CUDA 13 removed these members and changed the offsets of later fields.
    RGPU_INT(CLOCK_RATE, clockRate),
    RGPU_INT(GPU_OVERLAP, deviceOverlap),
    RGPU_INT(KERNEL_EXEC_TIMEOUT, kernelExecTimeoutEnabled),
    RGPU_INT(COMPUTE_MODE, computeMode),
    RGPU_INT(MAXIMUM_TEXTURE1D_LINEAR_WIDTH, maxTexture1DLinear),
    RGPU_INT(MEMORY_CLOCK_RATE, memoryClockRate),
    RGPU_INT(SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
             singleToDoublePrecisionPerfRatio),
#endif
    RGPU_SIZE(MAX_SHARED_MEMORY_PER_BLOCK, sharedMemPerBlock),
    RGPU_INT(MAX_REGISTERS_PER_BLOCK, regsPerBlock),
    RGPU_INT(WARP_SIZE, warpSize),
    RGPU_SIZE(MAX_PITCH, memPitch),
    RGPU_INT(MAX_THREADS_PER_BLOCK, maxThreadsPerBlock),
    RGPU_INT(MAX_BLOCK_DIM_X, maxThreadsDim[0]),
    RGPU_INT(MAX_BLOCK_DIM_Y, maxThreadsDim[1]),
    RGPU_INT(MAX_BLOCK_DIM_Z, maxThreadsDim[2]),
    RGPU_INT(MAX_GRID_DIM_X, maxGridSize[0]),
    RGPU_INT(MAX_GRID_DIM_Y, maxGridSize[1]),
    RGPU_INT(MAX_GRID_DIM_Z, maxGridSize[2]),
    RGPU_SIZE(TOTAL_CONSTANT_MEMORY, totalConstMem),
    RGPU_INT(COMPUTE_CAPABILITY_MAJOR, major),
    RGPU_INT(COMPUTE_CAPABILITY_MINOR, minor),
    RGPU_SIZE(TEXTURE_ALIGNMENT, textureAlignment),
    RGPU_SIZE(TEXTURE_PITCH_ALIGNMENT, texturePitchAlignment),
    RGPU_INT(MULTIPROCESSOR_COUNT, multiProcessorCount),
    RGPU_INT(INTEGRATED, integrated),
    RGPU_INT(CAN_MAP_HOST_MEMORY, canMapHostMemory),
    RGPU_INT(MAXIMUM_TEXTURE1D_WIDTH, maxTexture1D),
    RGPU_INT(MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH, maxTexture1DMipmap),
    RGPU_INT(MAXIMUM_TEXTURE2D_WIDTH, maxTexture2D[0]),
    RGPU_INT(MAXIMUM_TEXTURE2D_HEIGHT, maxTexture2D[1]),
    RGPU_INT(MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH, maxTexture2DMipmap[0]),
    RGPU_INT(MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT, maxTexture2DMipmap[1]),
    RGPU_INT(MAXIMUM_TEXTURE2D_LINEAR_WIDTH, maxTexture2DLinear[0]),
    RGPU_INT(MAXIMUM_TEXTURE2D_LINEAR_HEIGHT, maxTexture2DLinear[1]),
    RGPU_INT(MAXIMUM_TEXTURE2D_LINEAR_PITCH, maxTexture2DLinear[2]),
    RGPU_INT(MAXIMUM_TEXTURE2D_GATHER_WIDTH, maxTexture2DGather[0]),
    RGPU_INT(MAXIMUM_TEXTURE2D_GATHER_HEIGHT, maxTexture2DGather[1]),
    RGPU_INT(MAXIMUM_TEXTURE3D_WIDTH, maxTexture3D[0]),
    RGPU_INT(MAXIMUM_TEXTURE3D_HEIGHT, maxTexture3D[1]),
    RGPU_INT(MAXIMUM_TEXTURE3D_DEPTH, maxTexture3D[2]),
    RGPU_INT(MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE, maxTexture3DAlt[0]),
    RGPU_INT(MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE, maxTexture3DAlt[1]),
    RGPU_INT(MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE, maxTexture3DAlt[2]),
    RGPU_INT(MAXIMUM_TEXTURECUBEMAP_WIDTH, maxTextureCubemap),
    RGPU_INT(MAXIMUM_TEXTURE1D_LAYERED_WIDTH, maxTexture1DLayered[0]),
    RGPU_INT(MAXIMUM_TEXTURE1D_LAYERED_LAYERS, maxTexture1DLayered[1]),
    RGPU_INT(MAXIMUM_TEXTURE2D_LAYERED_WIDTH, maxTexture2DLayered[0]),
    RGPU_INT(MAXIMUM_TEXTURE2D_LAYERED_HEIGHT, maxTexture2DLayered[1]),
    RGPU_INT(MAXIMUM_TEXTURE2D_LAYERED_LAYERS, maxTexture2DLayered[2]),
    RGPU_INT(MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH, maxTextureCubemapLayered[0]),
    RGPU_INT(MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS, maxTextureCubemapLayered[1]),
    RGPU_INT(MAXIMUM_SURFACE1D_WIDTH, maxSurface1D),
    RGPU_INT(MAXIMUM_SURFACE2D_WIDTH, maxSurface2D[0]),
    RGPU_INT(MAXIMUM_SURFACE2D_HEIGHT, maxSurface2D[1]),
    RGPU_INT(MAXIMUM_SURFACE3D_WIDTH, maxSurface3D[0]),
    RGPU_INT(MAXIMUM_SURFACE3D_HEIGHT, maxSurface3D[1]),
    RGPU_INT(MAXIMUM_SURFACE3D_DEPTH, maxSurface3D[2]),
    RGPU_INT(MAXIMUM_SURFACE1D_LAYERED_WIDTH, maxSurface1DLayered[0]),
    RGPU_INT(MAXIMUM_SURFACE1D_LAYERED_LAYERS, maxSurface1DLayered[1]),
    RGPU_INT(MAXIMUM_SURFACE2D_LAYERED_WIDTH, maxSurface2DLayered[0]),
    RGPU_INT(MAXIMUM_SURFACE2D_LAYERED_HEIGHT, maxSurface2DLayered[1]),
    RGPU_INT(MAXIMUM_SURFACE2D_LAYERED_LAYERS, maxSurface2DLayered[2]),
    RGPU_INT(MAXIMUM_SURFACECUBEMAP_WIDTH, maxSurfaceCubemap),
    RGPU_INT(MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH, maxSurfaceCubemapLayered[0]),
    RGPU_INT(MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS, maxSurfaceCubemapLayered[1]),
    RGPU_SIZE(SURFACE_ALIGNMENT, surfaceAlignment),
    RGPU_INT(CONCURRENT_KERNELS, concurrentKernels),
    RGPU_INT(ECC_ENABLED, ECCEnabled),
    RGPU_INT(PCI_BUS_ID, pciBusID),
    RGPU_INT(PCI_DEVICE_ID, pciDeviceID),
    RGPU_INT(PCI_DOMAIN_ID, pciDomainID),
    RGPU_INT(TCC_DRIVER, tccDriver),
    RGPU_INT(ASYNC_ENGINE_COUNT, asyncEngineCount),
    RGPU_INT(UNIFIED_ADDRESSING, unifiedAddressing),
    RGPU_INT(GLOBAL_MEMORY_BUS_WIDTH, memoryBusWidth),
    RGPU_INT(L2_CACHE_SIZE, l2CacheSize),
    RGPU_INT(MAX_PERSISTING_L2_CACHE_SIZE, persistingL2CacheMaxSize),
    RGPU_INT(MAX_THREADS_PER_MULTIPROCESSOR, maxThreadsPerMultiProcessor),
    RGPU_INT(STREAM_PRIORITIES_SUPPORTED, streamPrioritiesSupported),
    RGPU_INT(GLOBAL_L1_CACHE_SUPPORTED, globalL1CacheSupported),
    RGPU_INT(LOCAL_L1_CACHE_SUPPORTED, localL1CacheSupported),
    RGPU_SIZE(MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, sharedMemPerMultiprocessor),
    RGPU_INT(MAX_REGISTERS_PER_MULTIPROCESSOR, regsPerMultiprocessor),
    RGPU_INT(MANAGED_MEMORY, managedMemory),
    RGPU_INT(MULTI_GPU_BOARD, isMultiGpuBoard),
    RGPU_INT(MULTI_GPU_BOARD_GROUP_ID, multiGpuBoardGroupID),
    RGPU_INT(COMPUTE_PREEMPTION_SUPPORTED, computePreemptionSupported),
    RGPU_INT(COOPERATIVE_LAUNCH, cooperativeLaunch),
    RGPU_SIZE(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, sharedMemPerBlockOptin),
    RGPU_INT(MAX_BLOCKS_PER_MULTIPROCESSOR, maxBlocksPerMultiProcessor),
    RGPU_INT(MAX_ACCESS_POLICY_WINDOW_SIZE, accessPolicyMaxWindowSize),
    RGPU_SIZE(RESERVED_SHARED_MEMORY_PER_BLOCK, reservedSharedMemPerBlock),
    RGPU_INT(SPARSE_CUDA_ARRAY_SUPPORTED, sparseCudaArraySupported),
    RGPU_INT(TIMELINE_SEMAPHORE_INTEROP_SUPPORTED,
             timelineSemaphoreInteropSupported),
    RGPU_INT(MEMORY_POOLS_SUPPORTED, memoryPoolsSupported),
    RGPU_INT(DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED,
             deferredMappingCudaArraySupported),
    RGPU_INT(CLUSTER_LAUNCH, clusterLaunch),
    RGPU_INT(UNIFIED_FUNCTION_POINTERS, unifiedFunctionPointers),
};
#undef RGPU_INT
#undef RGPU_SIZE

// A device's properties do not change, and reading them is a round trip per
// field, so they are read once per device. llama.cpp asks for them some
// thirty-six times while loading a model.
auto& g_props_mu = *new std::mutex();
auto& g_props = *new std::map<int, cudaDeviceProp>();

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  if (!prop) return record(cudaErrorInvalidValue);
  {
    std::lock_guard<std::mutex> lk(g_props_mu);
    auto it = g_props.find(device);
    if (it != g_props.end()) {
      *prop = it->second;
      return record(cudaSuccess);
    }
  }
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdevice dev;
  r = cuDeviceGet(&dev, device);
  if (r != CUDA_SUCCESS) return record_cu(r);

  cudaDeviceProp built;
  std::memset(&built, 0, sizeof(built));
  cuDeviceGetName(built.name, sizeof(built.name), dev);
  size_t total = 0;
  cuDeviceTotalMem(&total, dev);
  built.totalGlobalMem = total;
  cuDeviceGetUuid(reinterpret_cast<CUuuid*>(&built.uuid), dev);

  // All of them in one round trip where the server has the call for it, and
  // one at a time from an older server. One attribute the driver does not know
  // leaves its field at zero rather than failing the whole query.
  constexpr size_t kFields = sizeof(kPropFields) / sizeof(kPropFields[0]);
  CUdevice_attribute wanted[kFields];
  int values[kFields] = {};
  bool answered[kFields] = {};
  for (size_t i = 0; i < kFields; i++) wanted[i] = kPropFields[i].attr;
  if (!rgpu::device_attributes(dev, wanted, kFields, values, answered)) {
    for (size_t i = 0; i < kFields; i++) {
      answered[i] =
          cuDeviceGetAttribute(&values[i], wanted[i], dev) == CUDA_SUCCESS;
    }
  }
  for (size_t i = 0; i < kFields; i++) {
    const PropField& f = kPropFields[i];
    if (!answered[i]) continue;
    const int v = values[i];
    char* at = reinterpret_cast<char*>(&built) + f.offset;
    if (f.wide) {
      const size_t wide = static_cast<size_t>(v);
      std::memcpy(at, &wide, sizeof(wide));
    } else {
      std::memcpy(at, &v, sizeof(v));
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_props_mu);
    g_props[device] = built;
  }
  *prop = built;
  return record(cudaSuccess);
}

cudaError_t cudaDeviceSynchronize(void) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuCtxSynchronize());
}

cudaError_t cudaDeviceReset(void) {
  // Releasing the primary contexts is the observable part; the rest of what
  // this process took stays on the server until its session expires, which is
  // when the server releases what a session holds - a connection closing does
  // not, because the session outlives it.
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  for (auto& kv : g_primary) {
    CUdevice dev;
    if (cuDeviceGet(&dev, kv.first) == CUDA_SUCCESS) {
      cuDevicePrimaryCtxRelease(dev);
    }
  }
  g_primary.clear();
  if (rgpu::muse_wan()) {
    rgpu::muse_arena().reset();
    rgpu::clear_node_types();
  }
  // Every thread's selection named a context just released, not only this
  // thread's.
  g_ctx_gen.fetch_add(1, std::memory_order_relaxed);
  return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuMemGetInfo(free, total));
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

cudaError_t cudaMalloc(void** devPtr, size_t size) {
  if (!devPtr) return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdeviceptr d = 0;
  // The driver rejects a zero-byte allocation; the runtime returns a pointer
  // that can be freed, so ask for one byte.
  if (rgpu::muse_wan() && t_device == 0) d = rgpu::muse_arena().weight(size);
  if (!d) r = cuMemAlloc(&d, size ? size : 1);
  if (r != CUDA_SUCCESS) return record_cu(r);
  note_alloc(d, size ? size : 1);
  *devPtr = reinterpret_cast<void*>(d);
  return cudaSuccess;
}

cudaError_t cudaFree(void* devPtr) {
  if (!devPtr) return cudaSuccess;  // freeing null is legal
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  auto d = reinterpret_cast<CUdeviceptr>(devPtr);
  if (rgpu::muse_wan() && rgpu::muse_arena().release(d, 0, false)) {
    forget_alloc(d);
    return cudaSuccess;
  }
  r = cuMemFree(d);
  if (r == CUDA_SUCCESS) forget_alloc(d);
  return record_cu(r);
}

cudaError_t cudaMallocHost(void** ptr, size_t size) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuMemAllocHost(ptr, size ? size : 1));
}

cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuMemHostAlloc(pHost, size ? size : 1, flags));
}

cudaError_t cudaFreeHost(void* ptr) {
  if (!ptr) return cudaSuccess;
  return record_cu(cuMemFreeHost(ptr));
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count,
                       cudaMemcpyKind kind) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src) return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(do_memcpy(dst, src, count, kind, nullptr, false));
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                            cudaMemcpyKind kind, cudaStream_t stream) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src) return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(do_memcpy(dst, src, count, kind,
                             reinterpret_cast<CUstream>(stream), true));
}

cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
  if (count == 0) return cudaSuccess;
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuMemsetD8(reinterpret_cast<CUdeviceptr>(devPtr),
                              static_cast<unsigned char>(value), count));
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count,
                            cudaStream_t stream) {
  if (count == 0) return cudaSuccess;
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(devPtr),
                                   static_cast<unsigned char>(value), count,
                                   reinterpret_cast<CUstream>(stream)));
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuStreamCreate(reinterpret_cast<CUstream*>(pStream),
                                  CU_STREAM_DEFAULT));
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream,
                                      unsigned int flags) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(
      cuStreamCreate(reinterpret_cast<CUstream*>(pStream), flags));
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream,
                                         unsigned int flags, int priority) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuStreamCreateWithPriority(
      reinterpret_cast<CUstream*>(pStream), flags, priority));
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return record_cu(cuStreamDestroy(reinterpret_cast<CUstream>(stream)));
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuStreamSynchronize(reinterpret_cast<CUstream>(stream)));
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
  return record_cu(cuStreamQuery(reinterpret_cast<CUstream>(stream)));
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event,
                                unsigned int flags) {
  return record_cu(cuStreamWaitEvent(reinterpret_cast<CUstream>(stream),
                                     reinterpret_cast<CUevent>(event), flags));
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

cudaError_t cudaEventCreate(cudaEvent_t* event) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuEventCreate(reinterpret_cast<CUevent*>(event),
                                 CU_EVENT_DEFAULT));
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuEventCreate(reinterpret_cast<CUevent*>(event), flags));
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
  return record_cu(cuEventDestroy(reinterpret_cast<CUevent>(event)));
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return record_cu(cuEventRecord(reinterpret_cast<CUevent>(event),
                                 reinterpret_cast<CUstream>(stream)));
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  return record_cu(cuEventSynchronize(reinterpret_cast<CUevent>(event)));
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
  return record_cu(cuEventQuery(reinterpret_cast<CUevent>(event)));
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start,
                                 cudaEvent_t end) {
  return record_cu(cuEventElapsedTime(ms, reinterpret_cast<CUevent>(start),
                                      reinterpret_cast<CUevent>(end)));
}

// ---------------------------------------------------------------------------
// Stream and device attributes
// ---------------------------------------------------------------------------

cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority,
                                             int* greatestPriority) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuCtxGetStreamPriorityRange(leastPriority,
                                               greatestPriority));
}

cudaError_t cudaStreamGetPriority(cudaStream_t stream, int* priority) {
  return record_cu(cuStreamGetPriority(reinterpret_cast<CUstream>(stream),
                                       priority));
}

cudaError_t cudaStreamGetFlags(cudaStream_t stream, unsigned int* flags) {
  return record_cu(cuStreamGetFlags(reinterpret_cast<CUstream>(stream), flags));
}

cudaError_t cudaGetDeviceFlags(unsigned int* flags) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuCtxGetFlags(flags));
}

cudaError_t cudaSetDeviceFlags(unsigned int flags) {
  CUresult r = ensure_init();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdevice dev;
  r = cuDeviceGet(&dev, t_device);
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuDevicePrimaryCtxSetFlags(dev, flags));
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                  enum cudaStreamCaptureStatus* pStatus) {
  if (!pStatus) return record(cudaErrorInvalidValue);
  if (rgpu::muse_wan() && !rgpu::muse_arena().capturing()) {
    *pStatus = cudaStreamCaptureStatusNone;
    return cudaSuccess;
  }
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  CUresult r = cuStreamIsCapturing(reinterpret_cast<CUstream>(stream), &st);
  // The enumerations line up value for value.
  *pStatus = static_cast<cudaStreamCaptureStatus>(st);
  return record_cu(r);
}

cudaError_t cudaThreadExchangeStreamCaptureMode(
    enum cudaStreamCaptureMode* mode) {
  if (!mode) return record(cudaErrorInvalidValue);
  auto m = static_cast<CUstreamCaptureMode>(*mode);
  CUresult r = cuThreadExchangeStreamCaptureMode(&m);
  *mode = static_cast<cudaStreamCaptureMode>(m);
  return record_cu(r);
}

cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream,
                                     unsigned int flags) {
  return record_cu(cuEventRecordWithFlags(reinterpret_cast<CUevent>(event),
                                          reinterpret_cast<CUstream>(stream),
                                          flags));
}

// ---------------------------------------------------------------------------
// Asynchronous allocation
// ---------------------------------------------------------------------------

cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream) {
  if (!devPtr) return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdeviceptr d = 0;
  r = cuMemAllocAsync(&d, size ? size : 1, reinterpret_cast<CUstream>(stream));
  if (r != CUDA_SUCCESS) return record_cu(r);
  note_alloc(d, size ? size : 1);
  *devPtr = reinterpret_cast<void*>(d);
  return cudaSuccess;
}

cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream) {
  if (!devPtr) return cudaSuccess;
  auto d = reinterpret_cast<CUdeviceptr>(devPtr);
  if (rgpu::muse_wan() &&
      rgpu::muse_arena().release(d, reinterpret_cast<uint64_t>(stream), true)) {
    forget_alloc(d);
    return cudaSuccess;
  }
  CUresult r = cuMemFreeAsync(d, reinterpret_cast<CUstream>(stream));
  if (r == CUDA_SUCCESS) forget_alloc(d);
  return record_cu(r);
}

// ---------------------------------------------------------------------------
// Pointer queries
// ---------------------------------------------------------------------------

cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes* attributes,
                                     const void* ptr) {
  if (!attributes) return record(cudaErrorInvalidValue);
  std::memset(attributes, 0, sizeof(*attributes));
  // Our own record of what we handed out is authoritative and free; asking the
  // server would cost a round trip and could not classify host pointers at all.
  if (is_device_ptr(ptr)) {
    attributes->type = cudaMemoryTypeDevice;
    attributes->device = t_device;
    attributes->devicePointer = const_cast<void*>(ptr);
    attributes->hostPointer = nullptr;
  } else {
    attributes->type = cudaMemoryTypeUnregistered;
    attributes->device = t_device;
    attributes->devicePointer = nullptr;
    attributes->hostPointer = const_cast<void*>(ptr);
  }
  return cudaSuccess;
}

// ---------------------------------------------------------------------------
// Kernel registration and launch
// ---------------------------------------------------------------------------

void** __cudaRegisterFatBinary(void* fatCubin) {
  auto* w = static_cast<FatBinWrapper*>(fatCubin);
  const void* image = nullptr;
  if (w && w->magic == kFatBinWrapperMagic) {
    image = w->data;
  } else {
    // Some builds hand over the image directly rather than a wrapper.
    image = fatCubin;
  }
  auto* m = new Module();
  m->image = image;
  std::lock_guard<std::mutex> lk(g_reg_mu);
  g_modules.push_back(m);
  // The handle is opaque to the caller; it only ever comes back to us.
  return reinterpret_cast<void**>(m);
}

void __cudaRegisterFatBinaryEnd(void** fatCubinHandle) {
  (void)fatCubinHandle;  // nothing to finalise; modules load on first launch
}

void __cudaUnregisterFatBinary(void** fatCubinHandle) {
  auto* m = reinterpret_cast<Module*>(fatCubinHandle);
  if (!m) return;
  std::lock_guard<std::mutex> lk(g_reg_mu);
  if (m->loaded) cuModuleUnload(m->loaded);
  for (auto it = g_modules.begin(); it != g_modules.end(); ++it) {
    if (*it == m) {
      g_modules.erase(it);
      break;
    }
  }
  // Kernels referring to this module are gone with it.
  for (auto it = g_kernels.begin(); it != g_kernels.end();) {
    it = (it->second.module == m) ? g_kernels.erase(it) : std::next(it);
  }
  delete m;
}

void __cudaRegisterFunction(void** fatCubinHandle, const char* hostFun,
                            char* deviceFun, const char* deviceName,
                            int thread_limit, uint3* tid, uint3* bid,
                            dim3* bDim, dim3* gDim, int* wSize) {
  (void)deviceFun; (void)thread_limit; (void)tid; (void)bid;
  (void)bDim; (void)gDim; (void)wSize;
  auto* m = reinterpret_cast<Module*>(fatCubinHandle);
  if (!m || !hostFun || !deviceName) return;
  Kernel k;
  k.module = m;
  k.device_name = deviceName;
  std::lock_guard<std::mutex> lk(g_reg_mu);
  g_kernels[static_cast<const void*>(hostFun)] = k;
}

void __cudaRegisterVar(void** fatCubinHandle, char* hostVar,
                       char* deviceAddress, const char* deviceName, int ext,
                       size_t size, int constant, int global) {
  (void)fatCubinHandle; (void)deviceAddress; (void)ext; (void)size;
  (void)constant; (void)global;
  if (!hostVar || !deviceName) return;
  std::lock_guard<std::mutex> lk(g_reg_mu);
  g_vars[static_cast<const void*>(hostVar)] = deviceName;
}

// The rest of the family nvcc can emit. A library referencing one we do not
// define would fail to load at all, so they exist even where there is nothing
// useful to do: textures and surfaces are not reachable remotely, and managed
// variables need managed memory, which cannot span a network.
void __cudaRegisterManagedVar(void** fatCubinHandle, void** hostVarPtrAddress,
                              char* deviceAddress, const char* deviceName,
                              int ext, size_t size, int constant, int global) {
  (void)fatCubinHandle; (void)hostVarPtrAddress; (void)deviceAddress;
  (void)ext; (void)size; (void)constant; (void)global;
  rgpu::unimplemented_rt("__cudaRegisterManagedVar");
  (void)deviceName;
}

void __cudaRegisterHostVar(void** fatCubinHandle, const char* deviceName,
                           char* hostVar, size_t size) {
  (void)fatCubinHandle; (void)deviceName; (void)hostVar; (void)size;
}

void __cudaRegisterTexture(void** fatCubinHandle, const void* hostVar,
                           const void** deviceAddress, const char* deviceName,
                           int dim, int norm, int ext) {
  (void)fatCubinHandle; (void)hostVar; (void)deviceAddress; (void)deviceName;
  (void)dim; (void)norm; (void)ext;
  rgpu::unimplemented_rt("__cudaRegisterTexture");
}

void __cudaRegisterSurface(void** fatCubinHandle, const void* hostVar,
                           const void** deviceAddress, const char* deviceName,
                           int dim, int ext) {
  (void)fatCubinHandle; (void)hostVar; (void)deviceAddress; (void)deviceName;
  (void)dim; (void)ext;
  rgpu::unimplemented_rt("__cudaRegisterSurface");
}

char __cudaInitModule(void** fatCubinHandle) {
  (void)fatCubinHandle;
  return 1;
}

unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                     size_t sharedMem, void* stream) {
  t_configs.push_back({gridDim, blockDim, sharedMem,
                       static_cast<cudaStream_t>(stream)});
  return 0;  // zero means the configuration was accepted
}

cudaError_t __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim,
                                       size_t* sharedMem, void* stream) {
  if (t_configs.empty()) return cudaErrorInvalidConfiguration;
  const CallConfig c = t_configs.back();
  t_configs.pop_back();
  if (gridDim) *gridDim = c.grid;
  if (blockDim) *blockDim = c.block;
  if (sharedMem) *sharedMem = c.shared;
  if (stream) *static_cast<cudaStream_t*>(stream) = c.stream;
  return cudaSuccess;
}

// Declared in cuda_profiler_api.h rather than cuda_runtime_api.h, so the
// generator did not produce stubs for them, and libtorch references them.
// Profiling a remote GPU from here would measure the wrong thing, so these
// accept and do nothing.
cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
cudaError_t cudaProfilerStop(void) { return cudaSuccess; }

cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* attr,
                                  const void* func) {
  if (!attr) return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUfunction fn = nullptr;
  r = resolve_kernel(func, &fn);
  if (r != CUDA_SUCCESS) return record_cu(r);
  std::memset(attr, 0, sizeof(*attr));
  auto q = [&](CUfunction_attribute a, int* dst) {
    int v = 0;
    if (cuFuncGetAttribute(&v, a, fn) == CUDA_SUCCESS) *dst = v;
  };
  int shared = 0, cnst = 0, local = 0;
  q(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, &shared);
  q(CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, &cnst);
  q(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, &local);
  attr->sharedSizeBytes = static_cast<size_t>(shared);
  attr->constSizeBytes = static_cast<size_t>(cnst);
  attr->localSizeBytes = static_cast<size_t>(local);
  q(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, &attr->maxThreadsPerBlock);
  q(CU_FUNC_ATTRIBUTE_NUM_REGS, &attr->numRegs);
  q(CU_FUNC_ATTRIBUTE_PTX_VERSION, &attr->ptxVersion);
  q(CU_FUNC_ATTRIBUTE_BINARY_VERSION, &attr->binaryVersion);
  q(CU_FUNC_ATTRIBUTE_CACHE_MODE_CA, &attr->cacheModeCA);
  q(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    &attr->maxDynamicSharedSizeBytes);
  q(CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    &attr->preferredShmemCarveout);
  return cudaSuccess;
}

cudaError_t cudaFuncSetAttribute(const void* func, enum cudaFuncAttribute attr,
                                 int value) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUfunction fn = nullptr;
  r = resolve_kernel(func, &fn);
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuFuncSetAttribute(
      fn, static_cast<CUfunction_attribute>(attr), value));
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize,
    unsigned int flags) {
  if (!numBlocks) return record(cudaErrorInvalidValue);
  const auto key = std::make_tuple(t_device, blockSize, dynamicSMemSize, flags);
  {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    auto k = g_kernels.find(func);
    if (k != g_kernels.end()) {
      auto seen = k->second.occupancy.find(key);
      if (seen != k->second.occupancy.end()) {
        *numBlocks = seen->second;
        return record(cudaSuccess);
      }
    }
  }
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUfunction fn = nullptr;
  r = resolve_kernel(func, &fn);
  if (r != CUDA_SUCCESS) return record_cu(r);
  int blocks = 0;
  r = cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      &blocks, fn, blockSize, dynamicSMemSize, flags);
  if (r != CUDA_SUCCESS) return record_cu(r);
  {
    // Looked up again: the kernel may have been unregistered meanwhile.
    std::lock_guard<std::mutex> lk(g_reg_mu);
    auto k = g_kernels.find(func);
    if (k != g_kernels.end()) k->second.occupancy[key] = blocks;
  }
  *numBlocks = blocks;
  return record(cudaSuccess);
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      numBlocks, func, blockSize, dynamicSMemSize, 0);
}

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim,
                             void** args, size_t sharedMem,
                             cudaStream_t stream) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUfunction fn = nullptr;
  r = resolve_kernel(func, &fn);
  if (r != CUDA_SUCCESS) return record_cu(r);
  // Argument sizes are recovered by the driver shim, which asks the server for
  // the kernel's parameter layout. Passing args straight through reuses that.
  return record_cu(cuLaunchKernel(fn, gridDim.x, gridDim.y, gridDim.z,
                                  blockDim.x, blockDim.y, blockDim.z,
                                  static_cast<unsigned>(sharedMem),
                                  reinterpret_cast<CUstream>(stream), args,
                                  nullptr));
}

// --- CUDA graphs -----------------------------------------------------------
//
// This is what torch.compile's reduce-overhead mode uses, and it is the one
// thing that can collapse remoting overhead rather than shave it: a captured
// iteration replays as a single launch however many kernels it contains.
//
// Capture happens on the server. Our calls arrive there in the order the
// application made them, on the stream it named, so the graph the driver
// builds is the graph the application described. Nothing here has to
// understand what is being captured.

cudaError_t cudaStreamBeginCapture(cudaStream_t stream,
                                   cudaStreamCaptureMode mode) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  r = cuStreamBeginCapture_v2(
      reinterpret_cast<CUstream>(stream),
      static_cast<CUstreamCaptureMode>(mode));
  if (r == CUDA_SUCCESS && rgpu::muse_wan()) rgpu::muse_arena().set_capture(true);
  return record_cu(r);
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUgraph g = nullptr;
  r = cuStreamEndCapture(reinterpret_cast<CUstream>(stream), &g);
  if (rgpu::muse_wan()) rgpu::muse_arena().set_capture(false);
  if (r == CUDA_SUCCESS && pGraph) *pGraph = reinterpret_cast<cudaGraph_t>(g);
  return record_cu(r);
}

// cudaStreamGetCaptureInfo is a macro for this name in the runtime header, so
// this one definition serves both spellings.
cudaError_t cudaStreamGetCaptureInfo_v2(
    cudaStream_t stream, cudaStreamCaptureStatus* captureStatus_out,
    unsigned long long* id_out, cudaGraph_t* graph_out,
    const cudaGraphNode_t** dependencies_out, size_t* numDependencies_out) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t id = 0;
  CUgraph g = nullptr;
  const CUgraphNode* deps = nullptr;
  size_t ndeps = 0;
  r = cuStreamGetCaptureInfo_v2(
      reinterpret_cast<CUstream>(stream), &st, id_out ? &id : nullptr,
      graph_out ? &g : nullptr, dependencies_out ? &deps : nullptr,
      numDependencies_out || dependencies_out ? &ndeps : nullptr);
  if (r != CUDA_SUCCESS) return record_cu(r);
  if (captureStatus_out) {
    *captureStatus_out = static_cast<cudaStreamCaptureStatus>(st);
  }
  if (id_out) *id_out = id;
  if (graph_out) *graph_out = reinterpret_cast<cudaGraph_t>(g);
  if (dependencies_out) {
    *dependencies_out = reinterpret_cast<const cudaGraphNode_t*>(deps);
  }
  if (numDependencies_out) *numDependencies_out = ndeps;
  return record(cudaSuccess);
}

#if CUDART_VERSION >= 13000
cudaError_t cudaStreamGetCaptureInfo(
    cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id,
    cudaGraph_t* graph, const cudaGraphNode_t** deps,
    const cudaGraphEdgeData** edges, size_t* count) {
  if (edges) return record(cudaErrorNotSupported);
  return cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, count);
}
#endif

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                 unsigned long long flags) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUgraphExec e = nullptr;
  r = cuGraphInstantiateWithFlags(&e, reinterpret_cast<CUgraph>(graph), flags);
  if (r == CUDA_SUCCESS && pGraphExec) {
    *pGraphExec = reinterpret_cast<cudaGraphExec_t>(e);
  }
  return record_cu(r);
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec,
                                          cudaGraph_t graph,
                                          unsigned long long flags) {
  return cudaGraphInstantiate(pGraphExec, graph, flags);
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuGraphLaunch(reinterpret_cast<CUgraphExec>(graphExec),
                                 reinterpret_cast<CUstream>(stream)));
}

cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuGraphUpload(reinterpret_cast<CUgraphExec>(graphExec),
                                 reinterpret_cast<CUstream>(stream)));
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes,
                              size_t* numNodes) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuGraphGetNodes(reinterpret_cast<CUgraph>(graph),
                                   reinterpret_cast<CUgraphNode*>(nodes),
                                   numNodes));
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  if (rgpu::muse_wan()) rgpu::clear_node_types();
  return record_cu(cuGraphDestroy(reinterpret_cast<CUgraph>(graph)));
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(
      cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(graphExec)));
}

// CUDA 13 nvcc caches an opaque kernel token at the launch site. The registered
// host stub is already a process-local token, resolved lazily on first launch.
#if CUDART_VERSION >= 13000
cudaError_t cudaGetKernel(cudaKernel_t* out, const void* entry) {
  if (!out || !entry) return record(cudaErrorInvalidValue);
  std::lock_guard<std::mutex> lock(g_reg_mu);
  if (!g_kernels.count(entry)) return record(cudaErrorInvalidDeviceFunction);
  *out = reinterpret_cast<cudaKernel_t>(const_cast<void*>(entry));
  return cudaSuccess;
}

cudaError_t __cudaGetKernel(cudaKernel_t* out, const void* entry) {
  return cudaGetKernel(out, entry);
}

cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block,
                               void** args, size_t shared, cudaStream_t stream) {
  return cudaLaunchKernel(kernel, grid, block, args, shared, stream);
}
#endif

cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config,
                                const void* func, void** args) {
  if (!config) return record(cudaErrorInvalidValue);
  // A cluster or cooperative launch cannot be downgraded to a normal launch.
  if (config->numAttrs) return record(cudaErrorNotSupported);
  return cudaLaunchKernel(func, config->gridDim, config->blockDim, args,
                          config->dynamicSmemBytes, config->stream);
}

cudaError_t cudaStreamGetDevice(cudaStream_t stream, int* device) {
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  return record_cu(cuStreamGetDevice(stream, device));
}

cudaError_t cudaDeviceCanAccessPeer(int* result, int device, int peer) {
  return record_cu(cuDeviceCanAccessPeer(result, device, peer));
}

cudaError_t cudaDeviceGraphMemTrim(int device) {
  return record_cu(cuDeviceGraphMemTrim(device));
}

cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src,
                              size_t spitch, size_t width, size_t height,
                              cudaMemcpyKind kind, cudaStream_t stream) {
  if (!width || !height) return cudaSuccess;
  if (!dst || !src || width > dpitch || width > spitch ||
      height - 1 > (SIZE_MAX - width) / dpitch ||
      height - 1 > (SIZE_MAX - width) / spitch)
    return record(cudaErrorInvalidValue);
  if (width == dpitch && width == spitch)
    return cudaMemcpyAsync(dst, src, width * height, kind, stream);
  for (size_t i = 0; i < height; ++i) {
    cudaError_t e = cudaMemcpyAsync(static_cast<char*>(dst) + i * dpitch,
                                    static_cast<const char*>(src) + i * spitch,
                                    width, kind, stream);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* props) {
  if (!pool || !props || props->win32SecurityAttributes)
    return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUmemPoolProps driver{};
  static_assert(sizeof(driver) == sizeof(*props));
  std::memcpy(&driver, props, sizeof(driver));
  return record_cu(cuMemPoolCreate(pool, &driver));
}

cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool) {
  return record_cu(cuMemPoolDestroy(pool));
}

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t bytes) {
  return record_cu(cuMemPoolTrimTo(pool, bytes));
}

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr,
                                    void* value) {
  return record_cu(cuMemPoolSetAttribute(pool, static_cast<CUmemPool_attribute>(attr), value));
}

cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr,
                                    void* value) {
  return record_cu(cuMemPoolGetAttribute(pool, static_cast<CUmemPool_attribute>(attr), value));
}

cudaError_t cudaMemPoolSetAccess(cudaMemPool_t pool, const cudaMemAccessDesc* desc,
                                 size_t count) {
  static_assert(sizeof(cudaMemAccessDesc) == sizeof(CUmemAccessDesc));
  return record_cu(cuMemPoolSetAccess(pool, reinterpret_cast<const CUmemAccessDesc*>(desc),
                                      count));
}

cudaError_t cudaMallocFromPoolAsync(void** ptr, size_t size, cudaMemPool_t pool,
                                    cudaStream_t stream) {
  if (!ptr) return record(cudaErrorInvalidValue);
  CUresult r = ensure_context();
  if (r != CUDA_SUCCESS) return record_cu(r);
  CUdeviceptr d = 0;
  if (rgpu::muse_wan() && t_device == 0)
    d = rgpu::muse_arena().take(size, reinterpret_cast<uint64_t>(pool),
                                reinterpret_cast<uint64_t>(stream));
  if (!d) r = cuMemAllocFromPoolAsync(&d, size ? size : 1, pool, stream);
  if (r != CUDA_SUCCESS) return record_cu(r);
  note_alloc(d, size ? size : 1);
  *ptr = reinterpret_cast<void*>(d);
  return cudaSuccess;
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType* type) {
  if (!type) return record(cudaErrorInvalidValue);
  CUgraphNodeType t;
  CUresult r = rgpu::muse_wan() && rgpu::cached_node_type(node, &t)
                   ? CUDA_SUCCESS : cuGraphNodeGetType(node, &t);
  if (r == CUDA_SUCCESS) *type = static_cast<cudaGraphNodeType>(t);
  return record_cu(r);
}

cudaError_t cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void* out) {
  if (!out) return record(cudaErrorInvalidValue);
  CUdeviceptr ptr;
  CUresult r = cuGraphMemFreeNodeGetParams(node, &ptr);
  if (r == CUDA_SUCCESS) *static_cast<void**>(out) = reinterpret_cast<void*>(ptr);
  return record_cu(r);
}

cudaError_t cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node,
                                           cudaMemAllocNodeParams* out) {
  if (!out) return record(cudaErrorInvalidValue);
  CUDA_MEM_ALLOC_NODE_PARAMS params{};
  CUresult r = cuGraphMemAllocNodeGetParams(node, &params);
  static_assert(sizeof(params) == sizeof(*out));
  if (r == CUDA_SUCCESS) std::memcpy(out, &params, sizeof(params));
  return record_cu(r);
}

}  // extern "C"
