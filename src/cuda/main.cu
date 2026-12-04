/*
 * =======================================================================================
 *
 *      GPU (CUDA/HIP) port of the gather-bench indexed-load microbenchmark.
 *
 *      Mimics the x86 AVX2/AVX512 gather kernels (src/main.c, src/main-md.c):
 *      for a permutation index array idx[] with idx[i] = (i * stride) % N,
 *      gather either a single value per element (--dims 1) or a 3-component
 *      "particle" (--dims 3, AoS or SoA layout) per element.
 *
 * =======================================================================================
 */
#include "gpu-error.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

#ifndef MIN
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#endif
#ifndef MAX
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#endif

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

template <typename T, int DIMS, bool AOS>
__global__ void initDataKernel(T *__restrict__ a, int N) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
#pragma unroll
    for (int d = 0; d < DIMS; d++) {
      if constexpr (AOS) {
        a[(size_t)i * DIMS + d] = (T)((size_t)i * DIMS + d);
      } else {
        a[(size_t)d * N + i] = (T)((size_t)d * N + i);
      }
    }
  }
}

__global__ void initIdxKernel(int *__restrict__ idx, int N, int stride) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
    idx[i] = (int)(((long long)i * stride) % (long long)N);
  }
}

// STORE == false: gathered values are accumulated and only conditionally
// written back (via a sentinel that is never true for our data), so the
// compiler cannot dead-code-eliminate the loads while we still avoid paying
// for the stores during the timed measurement.
// STORE == true: gathered values are always written back - used for the
// correctness test only.
template <typename T, int DIMS, bool AOS, bool STORE>
__global__ void gatherKernel(const T *__restrict__ a,
                              const int *__restrict__ idx,
                              T *__restrict__ out, int N) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
    int id = idx[i];
    T sum = T(0);
#pragma unroll
    for (int d = 0; d < DIMS; d++) {
      T v;
      if constexpr (AOS) {
        v = a[(size_t)id * DIMS + d];
      } else {
        v = a[(size_t)d * N + id];
      }
      if constexpr (STORE) {
        out[(size_t)d * N + i] = v;
      } else {
        sum += v;
      }
    }
    if constexpr (!STORE) {
      if (sum == T(-1.0)) {
        out[i] = sum;
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Point-measurement kernels (--mode gather|atomic|stream, --dims 4)
// The index of access j is computed in registers, so no index array is read:
//   gather: id = (j * stride) & mask, one float4 (16 B) __ldg per index, as the
//           MD-Bench j-position loads (ldg_md_float4)
//   atomic: id = (j / collide) & mask, atomicAdd of 1.0f; `collide` consecutive
//           lanes share an address
//   stream: float4 copy a -> out (bandwidth)
// ---------------------------------------------------------------------------

__global__ void gather4Kernel(const float4 *__restrict__ a,
                              float4 *__restrict__ out, unsigned mask,
                              unsigned stride, long M) {
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long step = (long)blockDim.x * gridDim.x;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (long j = tid; j < M; j += step) {
    unsigned id = ((unsigned)j * stride) & mask;
    float4 v = __ldg(&a[id]);
    s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
  }
  if (s.x == -1.0f) out[tid] = s; // sentinel never true, keeps the loads alive
}

__global__ void atomicKernel(float *__restrict__ f, unsigned mask,
                             unsigned collide, long M) {
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long step = (long)blockDim.x * gridDim.x;
  for (long j = tid; j < M; j += step) {
    unsigned id = (unsigned)(j / collide) & mask;
    atomicAdd(&f[id], 1.0f);
  }
}

__global__ void streamKernel(const float4 *__restrict__ a,
                             float4 *__restrict__ out, long N) {
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long step = (long)blockDim.x * gridDim.x;
  for (long i = tid; i < N; i += step)
    out[i] = a[i];
}


// ---------------------------------------------------------------------------
// Latency kernels (--mode latency|clock), one warp/wave (grid 1, block = warp)
//   chase: dependent loads, id = a[id] over a random single cycle of 128-byte
//          slots; 4-byte (unsigned) or 16-byte (uint4, next index in .x, all
//          other components summed off the chain) loads; lane l starts at starts[l] (pattern
//          `same`: all lanes on one address; `lanes`: one slot per lane)
//   smem:  (HIP only) the same chain with a wave-uniform index through the
//          constant address space, i.e. dependent s_load_dword
//   fma:   dependent v_fma_f32 / fma.rn.f32 chain
//   clock: full-occupancy kernel of independent FMA chains (VALU/FMA-pipe
//          bound); the clock follows from the FMA issue rate
// Timing inside the kernel: clock64() (cycles) and the wall clock
// (%globaltimer ns on CUDA, wall_clock64() on HIP)
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned long long wallTicks() {
#if defined(__HIP_PLATFORM_AMD__)
  return (unsigned long long)wall_clock64();
#else
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#endif
}

__device__ __forceinline__ float fmaDep(float x, float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
  asm volatile("v_fma_f32 %0, %0, %1, %2" : "+v"(x) : "v"(a), "v"(b));
#else
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(b));
#endif
  return x;
}

template <bool WIDE>
__global__ void chaseKernel(const unsigned *__restrict__ a,
                            const unsigned *__restrict__ starts, int steps,
                            unsigned long long *__restrict__ t,
                            unsigned *__restrict__ sink) {
  unsigned id = starts[threadIdx.x];
  unsigned long long c0 = clock64(), w0 = wallTicks();
  if (WIDE) {
    const uint4 *a4 = (const uint4 *)a;
    unsigned side = 0; // y, z, w off the chain: the load stays 16 bytes
    for (int s = 0; s < steps; s++) {
      uint4 v = __ldg(&a4[id]);
      id = v.x;
      side += v.y ^ v.z ^ v.w;
    }
    id += side; // side is zero
  } else {
    for (int s = 0; s < steps; s++) id = __ldg(&a[id]);
  }
  unsigned long long c1 = clock64(), w1 = wallTicks();
  if (threadIdx.x == 0) { t[0] = c1 - c0; t[1] = w1 - w0; }
  if (id == 0xffffffffu) sink[threadIdx.x] = id;
}

#if defined(__HIP_PLATFORM_AMD__)
// constant address space: wave-uniform loads become s_load (build with
// -DNO_CONSTANT_AS for a plain pointer; the uniform index still allows s_load)
#ifndef NO_CONSTANT_AS
typedef const __attribute__((address_space(4))) unsigned constU32;
#else
typedef const unsigned constU32;
#endif
__global__ void smemChaseKernel(const unsigned *__restrict__ a,
                                const unsigned *__restrict__ starts, int steps,
                                unsigned long long *__restrict__ t,
                                unsigned *__restrict__ sink) {
  constU32 *c = (constU32 *)a;
  unsigned id = __builtin_amdgcn_readfirstlane(starts[0]);
  unsigned long long c0 = clock64(), w0 = wallTicks();
  for (int s = 0; s < steps; s++) id = __builtin_amdgcn_readfirstlane(c[id]);
  unsigned long long c1 = clock64(), w1 = wallTicks();
  if (threadIdx.x == 0) { t[0] = c1 - c0; t[1] = w1 - w0; }
  if (id == 0xffffffffu) sink[threadIdx.x] = id;
}
#endif

__global__ void fmaChainKernel(float a, float b, int steps,
                               unsigned long long *__restrict__ t,
                               float *__restrict__ sink) {
  float x = (float)threadIdx.x;
  unsigned long long c0 = clock64(), w0 = wallTicks();
  for (int s = 0; s < steps; s += 16) {
#pragma unroll
    for (int u = 0; u < 16; u++) x = fmaDep(x, a, b);
  }
  unsigned long long c1 = clock64(), w1 = wallTicks();
  if (threadIdx.x == 0) { t[0] = c1 - c0; t[1] = w1 - w0; }
  if (x == -1.0f) sink[threadIdx.x] = x;
}

// 8 independent chains per thread, `steps` FMAs per chain; thread 0 of every
// block records clock64 and wall-clock deltas.
__global__ void fmaLoadKernel(float a, float b, int steps,
                              unsigned long long *__restrict__ t,
                              float *__restrict__ sink) {
  float x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4,
        x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
  unsigned long long c0 = clock64(), w0 = wallTicks();
  for (int s = 0; s < steps; s++) {
    x0 = fmaDep(x0, a, b); x1 = fmaDep(x1, a, b);
    x2 = fmaDep(x2, a, b); x3 = fmaDep(x3, a, b);
    x4 = fmaDep(x4, a, b); x5 = fmaDep(x5, a, b);
    x6 = fmaDep(x6, a, b); x7 = fmaDep(x7, a, b);
  }
  unsigned long long c1 = clock64(), w1 = wallTicks();
  if (threadIdx.x == 0) {
    t[2 * blockIdx.x] = c1 - c0;
    t[2 * blockIdx.x + 1] = w1 - w0;
  }
  float s = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
  if (s == -1.0f) sink[threadIdx.x] = s;
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

struct Config {
  int stride = 1;
  int dims = 3;
  bool aos = true;
  bool sp = false;
  double freqGHz = 0.0; // 0 => use device clockRate
  bool test = false;
  int blockSize = 256;
  long minElems = 1024;
  long maxElems = 64L * 1024 * 1024;
  int clSize = 128; // bytes, informational only
  string mode = "sweep"; // sweep|gather|atomic|stream
  string level = "l2";   // l1|l2|dram (point modes)
  int collide = 1;        // atomic: lanes sharing an address
  string latKind = "chase4"; // latency: chase4|chase16|smem|fma|clock
  bool lanes = false;        // latency chase: one slot per lane
};

static int smCount = 0;

static int gridSizeFor(long N, int blockSize) {
  long blocks = (N + blockSize - 1) / blockSize;
  long cap = (long)smCount * 32;
  return (int)MAX(1, MIN(blocks, cap));
}

// Returns the number of unique `clSize`-byte segments touched by the data
// gathers of one warp, averaged over all warps - purely an analytical,
// host-side measure of how well the stride/layout coalesces (mirrors the
// "cut cache lines" analysis in the CPU main-md.c benchmark).
static double avgSegmentsPerWarp(const vector<int> &idx, int N, int dims,
                                  bool aos, int elemBytes, int clSize) {
  const int WARP = 32;
  long nWarps = 0;
  long totalSegments = 0;
  vector<long> segs;
  segs.reserve(WARP * dims);

  for (long w0 = 0; w0 < N; w0 += WARP) {
    segs.clear();
    long wEnd = MIN((long)N, w0 + WARP);
    for (long i = w0; i < wEnd; i++) {
      int id = idx[i];
      for (int d = 0; d < dims; d++) {
        long byteOffset = aos ? (long)id * dims * elemBytes + (long)d * elemBytes
                               : (long)d * N * elemBytes + (long)id * elemBytes;
        segs.push_back(byteOffset / clSize);
      }
    }
    sort(segs.begin(), segs.end());
    segs.erase(unique(segs.begin(), segs.end()), segs.end());
    totalSegments += segs.size();
    nWarps++;
  }
  return nWarps ? (double)totalSegments / nWarps : 0.0;
}

template <typename T, int DIMS, bool AOS>
static void runSweep(const Config &cfg, double freqHz, const string &dtypeName,
                     const string &layoutName) {
  cout << "Dtype,Dims,Layout,Stride,Frequency (GHz),Cache Line Size (B)\n";
  cout << dtypeName << "," << DIMS << "," << layoutName << "," << cfg.stride
       << "," << (freqHz / 1e9) << "," << cfg.clSize << "\n\n";
  cout << setw(14) << "N" << "," << setw(14) << "Size(kB)" << ","
       << setw(14) << "segs/warp" << "," << setw(14) << "time(s)" << ","
       << setw(14) << "time/elem(ns)" << "," << setw(14) << "GB/s" << ","
       << setw(14) << "cy/elem" << "\n";

  cudaEvent_t start, stop;
  GPU_ERROR(cudaEventCreate(&start));
  GPU_ERROR(cudaEventCreate(&stop));

  for (long N = cfg.minElems; N <= cfg.maxElems; N = (long)(N * 1.5) + 1) {
    int blockSize = cfg.blockSize;
    int grid = gridSizeFor(N, blockSize);

    T *dA = nullptr, *dOut = nullptr;
    int *dIdx = nullptr;
    GPU_ERROR(cudaMalloc(&dA, (size_t)N * DIMS * sizeof(T)));
    GPU_ERROR(cudaMalloc(&dIdx, (size_t)N * sizeof(int)));
    GPU_ERROR(cudaMalloc(&dOut, (size_t)N * DIMS * sizeof(T)));

    initDataKernel<T, DIMS, AOS><<<grid, blockSize>>>(dA, (int)N);
    initIdxKernel<<<grid, blockSize>>>(dIdx, (int)N, cfg.stride);
    GPU_ERROR(cudaDeviceSynchronize());

    if (cfg.test) {
      vector<int> hIdx(N);
      GPU_ERROR(cudaMemcpy(hIdx.data(), dIdx, N * sizeof(int),
                            cudaMemcpyDeviceToHost));
      vector<T> hOut((size_t)N * DIMS);
      gatherKernel<T, DIMS, AOS, true><<<grid, blockSize>>>(dA, dIdx, dOut,
                                                            (int)N);
      GPU_ERROR(cudaDeviceSynchronize());
      GPU_ERROR(cudaMemcpy(hOut.data(), dOut, (size_t)N * DIMS * sizeof(T),
                            cudaMemcpyDeviceToHost));

      bool failed = false;
      for (long i = 0; i < N && !failed; i++) {
        for (int d = 0; d < DIMS; d++) {
          T expected = AOS ? (T)((size_t)hIdx[i] * DIMS + d)
                            : (T)((size_t)d * N + hIdx[i]);
          if (hOut[(size_t)d * N + i] != expected) {
            failed = true;
            break;
          }
        }
      }
      cout << (failed ? "Test failed!\n" : "Test passed!\n");
      if (failed) {
        cudaFree(dA);
        cudaFree(dIdx);
        cudaFree(dOut);
        exit(EXIT_FAILURE);
      }
    }

    // Warmup
    gatherKernel<T, DIMS, AOS, false><<<grid, blockSize>>>(dA, dIdx, dOut,
                                                           (int)N);
    GPU_ERROR(cudaDeviceSynchronize());

    // Calibrate repeat count to target ~0.2s of measurement.
    const int calibReps = 5;
    GPU_ERROR(cudaEventRecord(start));
    for (int r = 0; r < calibReps; r++) {
      gatherKernel<T, DIMS, AOS, false><<<grid, blockSize>>>(dA, dIdx, dOut,
                                                             (int)N);
    }
    GPU_ERROR(cudaEventRecord(stop));
    GPU_ERROR(cudaEventSynchronize(stop));
    float calibMs = 0;
    GPU_ERROR(cudaEventElapsedTime(&calibMs, start, stop));
    double perCallS = MAX(1e-9, (double)calibMs / 1000.0 / calibReps);
    int rep = (int)MAX(1, MIN(100000, 0.2 / perCallS));

    GPU_ERROR(cudaEventRecord(start));
    for (int r = 0; r < rep; r++) {
      gatherKernel<T, DIMS, AOS, false><<<grid, blockSize>>>(dA, dIdx, dOut,
                                                             (int)N);
    }
    GPU_ERROR(cudaEventRecord(stop));
    GPU_ERROR(cudaEventSynchronize(stop));
    float ms = 0;
    GPU_ERROR(cudaEventElapsedTime(&ms, start, stop));
    double time = (double)ms / 1000.0 / rep;

    double segsPerWarp = 0.0;
    {
      vector<int> hIdx(N);
      GPU_ERROR(cudaMemcpy(hIdx.data(), dIdx, N * sizeof(int),
                            cudaMemcpyDeviceToHost));
      segsPerWarp = avgSegmentsPerWarp(hIdx, (int)N, DIMS, AOS, sizeof(T),
                                       cfg.clSize);
    }

    const double sizeKB = (double)N * (DIMS * sizeof(T) + sizeof(int)) / 1000.0;
    const double bytesPerCall = (double)N * (DIMS * sizeof(T) + sizeof(int));
    const double gbps = bytesPerCall / time / 1e9;
    const double timePerElemNs = time * 1e9 / N;
    const double cyPerElem = time * freqHz / N;

    cout << setw(14) << N << "," << setw(14) << fixed << setprecision(2)
         << sizeKB << "," << setw(14) << setprecision(3) << segsPerWarp << ","
         << setw(14) << setprecision(9) << time << "," << setw(14)
         << setprecision(4) << timePerElemNs << "," << setw(14)
         << setprecision(2) << gbps << "," << setw(14) << setprecision(4)
         << cyPerElem << "\n";

    cudaFree(dA);
    cudaFree(dIdx);
    cudaFree(dOut);
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cout << "\n";
}


// Working-set size per level in bytes (of the array that is read/updated).
static long levelBytes(const string &level) {
  if (level == "l1") return 16L << 10;
  if (level == "l2") return 8L << 20;
  if (level == "dram") return 1L << 30;
  fprintf(stderr, "Error: --level must be l1|l2|dram\n");
  exit(EXIT_FAILURE);
}

template <typename K>
static int fullOccupancyGrid(K kernel, int blockSize) {
  int perSm = 0;
  GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel,
                                                          blockSize, 0));
  return smCount * MAX(1, perSm);
}

template <typename F>
static double timeLaunches(F launch) {
  cudaEvent_t start, stop;
  GPU_ERROR(cudaEventCreate(&start));
  GPU_ERROR(cudaEventCreate(&stop));
  launch();
  GPU_ERROR(cudaDeviceSynchronize());
  GPU_ERROR(cudaEventRecord(start));
  for (int r = 0; r < 3; r++) launch();
  GPU_ERROR(cudaEventRecord(stop));
  GPU_ERROR(cudaEventSynchronize(stop));
  float ms = 0;
  GPU_ERROR(cudaEventElapsedTime(&ms, start, stop));
  int rep = (int)MAX(1, MIN(10000, 0.1 / MAX(1e-9, ms / 1000.0 / 3)));
  GPU_ERROR(cudaEventRecord(start));
  for (int r = 0; r < rep; r++) launch();
  GPU_ERROR(cudaEventRecord(stop));
  GPU_ERROR(cudaEventSynchronize(stop));
  GPU_ERROR(cudaEventElapsedTime(&ms, start, stop));
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return (double)ms / 1000.0 / rep;
}

// One CSV line: RESULT,mode,pattern,level,N,time_s,GBps,Greq_per_s
// GBps counts the bytes of the data array requests (stream: read + write).
static void runPoint(const Config &cfg) {
  const long M = 1L << 26; // accesses per launch for gather/atomic
  long ws = levelBytes(cfg.level);
  const int bs = cfg.blockSize;
  string pattern;
  double time = 0, bytes = 0, reqs = 0;
  long N = 0;

  if (cfg.mode == "gather") {
    N = ws / 16;
    if (cfg.stride == 1) pattern = "line";
    else if (cfg.stride == 9) pattern = "lane";
    else pattern = "stride" + to_string(cfg.stride);
    float4 *dA, *dOut;
    GPU_ERROR(cudaMalloc(&dA, ws));
    GPU_ERROR(cudaMalloc(&dOut, (size_t)1 << 24));
    GPU_ERROR(cudaMemset(dA, 0, ws));
    int grid = fullOccupancyGrid(gather4Kernel, bs);
    time = timeLaunches([&] {
      gather4Kernel<<<grid, bs>>>(dA, dOut, (unsigned)(N - 1),
                                  (unsigned)cfg.stride, M);
    });
    reqs = (double)M;
    bytes = reqs * 16;
    cudaFree(dA);
    cudaFree(dOut);
  } else if (cfg.mode == "atomic") {
    N = ws / 4;
    pattern = cfg.collide == 1 ? "distinct" : "collide" + to_string(cfg.collide);
    float *dF;
    GPU_ERROR(cudaMalloc(&dF, ws));
    GPU_ERROR(cudaMemset(dF, 0, ws));
    int grid = fullOccupancyGrid(atomicKernel, bs);
    time = timeLaunches([&] {
      atomicKernel<<<grid, bs>>>(dF, (unsigned)(N - 1), (unsigned)cfg.collide,
                                 M);
    });
    reqs = (double)M;
    bytes = reqs * 4;
    cudaFree(dF);
  } else if (cfg.mode == "stream") {
    // ws bytes per array (l1/l2: ws total split in two arrays)
    long per = cfg.level == "dram" ? ws : ws / 2;
    N = per / 16;
    pattern = "copy";
    float4 *dA, *dOut;
    GPU_ERROR(cudaMalloc(&dA, per));
    GPU_ERROR(cudaMalloc(&dOut, per));
    GPU_ERROR(cudaMemset(dA, 0, per));
    GPU_ERROR(cudaMemset(dOut, 0, per));
    int grid = fullOccupancyGrid(streamKernel, bs);
    time = timeLaunches([&] { streamKernel<<<grid, bs>>>(dA, dOut, N); });
    reqs = (double)N * 2;
    bytes = reqs * 16;
    cudaFree(dA);
    cudaFree(dOut);
  } else {
    fprintf(stderr, "Error: --mode must be sweep|gather|atomic|stream\n");
    exit(EXIT_FAILURE);
  }
  GPU_ERROR(cudaGetLastError());
  cout << "RESULT," << cfg.mode << "," << pattern << "," << cfg.level << ","
       << N << "," << setprecision(9) << time << "," << setprecision(6)
       << bytes / time / 1e9 << "," << reqs / time / 1e9 << "\n";
}


// Working set per level of the latency chase (one 128-byte slot per node).
static long latencyBytes(const string &level) {
  if (level == "l1") return 8L << 10;
  if (level == "l2") return 2L << 20;
  if (level == "llc") return 64L << 20;
  if (level == "dram") return 1L << 30;
  fprintf(stderr, "Error: latency --level must be l1|l2|llc|dram\n");
  exit(EXIT_FAILURE);
}

static double wallTickNs(int deviceId) {
#if defined(__HIP_PLATFORM_AMD__)
  int khz = 0;
  GPU_ERROR(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate,
                                  deviceId));
  return 1e6 / khz;
#else
  (void)deviceId;
  return 1.0;
#endif
}

// LATENCY,<kind>,<pattern>,<level>,<ws_bytes>,<steps>,<ns_per_step>,<clk64_per_step>
// CLOCK,fma_rate,<GHz from the FMA issue rate>,<GHz clock64/wall>,<time_s>,<blocks>
static void runLatency(const Config &cfg, int deviceId, int warp) {
  const double tickNs = wallTickNs(deviceId);
  unsigned long long *dT;
  GPU_ERROR(cudaMalloc(&dT, sizeof(unsigned long long) * 2 * 65536));
  unsigned *dSink;
  GPU_ERROR(cudaMalloc(&dSink, 4096 * sizeof(unsigned)));
  unsigned long long hT[2];

  if (cfg.latKind == "fma") {
    const int steps = 1 << 20;
    fmaChainKernel<<<1, warp>>>(1.0f, 0.0f, steps, dT, (float *)dSink);
    fmaChainKernel<<<1, warp>>>(1.0f, 0.0f, steps, dT, (float *)dSink);
    GPU_ERROR(cudaDeviceSynchronize());
    GPU_ERROR(cudaMemcpy(hT, dT, sizeof(hT), cudaMemcpyDeviceToHost));
    cout << "LATENCY,fma,same,reg,0," << steps << "," << setprecision(6)
         << hT[1] * tickNs / steps << "," << (double)hT[0] / steps << "\n";
  } else if (cfg.latKind == "clock") {
    const int bs = 256, steps = 1 << 16;
    int grid = fullOccupancyGrid(fmaLoadKernel, bs);
    fmaLoadKernel<<<grid, bs>>>(1.0f, 0.0f, steps, dT, (float *)dSink);
    GPU_ERROR(cudaDeviceSynchronize());
    double time = timeLaunches([&] {
      fmaLoadKernel<<<grid, bs>>>(1.0f, 0.0f, steps, dT, (float *)dSink);
    });
    vector<unsigned long long> h(2 * grid);
    GPU_ERROR(cudaMemcpy(h.data(), dT, sizeof(unsigned long long) * 2 * grid,
                         cudaMemcpyDeviceToHost));
    double cyc = 0, ns = 0;
    for (int b = 0; b < grid; b++) { cyc += h[2 * b]; ns += h[2 * b + 1] * tickNs; }
    // warp/wave FMA instructions over (SMs x FMA warp-instructions per clock and SM)
    // GH200: 128 lanes/clk/SM = 4 warp-instr/clk; MI300X: 4 SIMDs x 1 wave64 instr / 4 clk
    double wi = (double)grid * (bs / warp) * steps * 8;
    double perClk = warp == 32 ? 4.0 : 1.0;
    cout << "CLOCK,fma_rate," << setprecision(6) << wi / (perClk * smCount * time) / 1e9
         << "," << cyc / ns << "," << setprecision(9) << time << "," << grid << "\n";
  } else {
    const long ws = latencyBytes(cfg.level);
    const long slots = ws / 128;
    const bool wide = cfg.latKind == "chase16";
    const unsigned unit = wide ? 8 : 32; // elements per slot
    vector<unsigned> order(slots);
    for (long i = 0; i < slots; i++) order[i] = (unsigned)i;
    srand(12345);
    for (long i = slots - 1; i > 0; i--) {
      long j = ((long)rand() * 32768 + rand()) % (i + 1);
      swap(order[i], order[j]);
    }
    vector<unsigned> h((size_t)ws / 4, 0);
    for (long k = 0; k < slots; k++) {
      unsigned from = order[k], to = order[(k + 1) % slots];
      h[(size_t)from * 32] = to * unit; // element index of the next slot
    }
    vector<unsigned> st(warp);
    for (int l = 0; l < warp; l++)
      st[l] = order[cfg.lanes ? (long)l * slots / warp : 0] * unit;
    unsigned *dA, *dS;
    GPU_ERROR(cudaMalloc(&dA, ws));
    GPU_ERROR(cudaMalloc(&dS, warp * sizeof(unsigned)));
    GPU_ERROR(cudaMemcpy(dA, h.data(), ws, cudaMemcpyHostToDevice));
    GPU_ERROR(cudaMemcpy(dS, st.data(), warp * sizeof(unsigned),
                         cudaMemcpyHostToDevice));
    const int steps = 1 << 16;
    // warm-up over the whole cycle (dram: none, the timed steps are cold)
    int warm = cfg.level == "dram" ? 0 : (int)MAX(slots, (long)steps);
    auto launch = [&](int n) {
      if (cfg.latKind == "smem") {
#if defined(__HIP_PLATFORM_AMD__)
        smemChaseKernel<<<1, warp>>>(dA, dS, n, dT, dSink);
#else
        fprintf(stderr, "Error: --lat-kind smem is HIP only\n");
        exit(EXIT_FAILURE);
#endif
      } else if (wide) {
        chaseKernel<true><<<1, warp>>>(dA, dS, n, dT, dSink);
      } else {
        chaseKernel<false><<<1, warp>>>(dA, dS, n, dT, dSink);
      }
    };
    if (warm) launch(warm);
    launch(steps);
    GPU_ERROR(cudaDeviceSynchronize());
    GPU_ERROR(cudaMemcpy(hT, dT, sizeof(hT), cudaMemcpyDeviceToHost));
    cout << "LATENCY," << cfg.latKind << "," << (cfg.lanes ? "lanes" : "same")
         << "," << cfg.level << "," << ws << "," << steps << ","
         << setprecision(6) << hT[1] * tickNs / steps << ","
         << (double)hT[0] / steps << "\n";
    cudaFree(dA);
    cudaFree(dS);
  }
  GPU_ERROR(cudaGetLastError());
  cudaFree(dT);
  cudaFree(dSink);
}

static void usage(const char *prog) {
  printf("GPU (CUDA/HIP) variant of the gather-bench indexed-load "
         "microbenchmark.\n\n");
  printf("Usage: %s --stride=NUMBER [OPTION]...\n\n", prog);
  printf("\t-s, --stride=NUMBER    stride between two successive indices "
         "(required).\n");
  printf("\t-d, --dims=1|3         number of components gathered per index "
         "(default 3).\n");
  printf("\t-l, --layout=aos|soa   data layout, only relevant for dims=3 "
         "(default aos).\n");
  printf("\t    --sp               use single precision floats (default "
         "double).\n");
  printf("\t-f, --freq=REAL        GPU clock frequency in GHz (default: "
         "queried from the device).\n");
  printf("\t-t, --test             verify gathered results on the host.\n");
  printf("\t-b, --block=NUMBER     CUDA/HIP block size (default 256).\n");
  printf("\t    --min-elems=NUMBER smallest N in the sweep (default "
         "1024).\n");
  printf("\t    --max-elems=NUMBER largest N in the sweep (default "
         "67108864).\n");
  printf("\t    --mode=sweep|gather|atomic|stream  point measurement mode "
         "(default sweep; gather/atomic/stream need --dims 4 and --level).\n");
  printf("\t    --level=l1|l2|dram working set 16 KiB | 8 MiB | 1 GiB.\n");
  printf("\t    --collide=K        atomic: K consecutive lanes share an "
         "address.\n");
  printf("\t    --mode=latency --lat-kind=chase4|chase16|smem|fma|clock "
         "[--lanes] --level=l1|l2|llc|dram  one warp/wave: dependent loads "
         "(8 KiB | 2 MiB | 64 MiB | 1 GiB), FMA chain, or the clock under "
         "FMA load.\n");
  printf("\t-h, --help             display this help message.\n");
}

int main(int argc, char **argv) {
  Config cfg;
  bool haveStride = false;

  struct option long_opts[] = {
      {"stride", required_argument, nullptr, 's'},
      {"dims", required_argument, nullptr, 'd'},
      {"layout", required_argument, nullptr, 'l'},
      {"sp", no_argument, nullptr, 1},
      {"freq", required_argument, nullptr, 'f'},
      {"test", no_argument, nullptr, 't'},
      {"block", required_argument, nullptr, 'b'},
      {"min-elems", required_argument, nullptr, 2},
      {"max-elems", required_argument, nullptr, 3},
      {"mode", required_argument, nullptr, 4},
      {"level", required_argument, nullptr, 5},
      {"collide", required_argument, nullptr, 6},
      {"lat-kind", required_argument, nullptr, 7},
      {"lanes", no_argument, nullptr, 8},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0}};

  int opt;
  while ((opt = getopt_long(argc, argv, "s:d:l:f:tb:h", long_opts, nullptr)) !=
         -1) {
    switch (opt) {
    case 's':
      cfg.stride = atoi(optarg);
      haveStride = true;
      break;
    case 'd':
      cfg.dims = atoi(optarg);
      break;
    case 'l':
      cfg.aos = (strcmp(optarg, "soa") != 0);
      break;
    case 1:
      cfg.sp = true;
      break;
    case 'f':
      cfg.freqGHz = atof(optarg);
      break;
    case 't':
      cfg.test = true;
      break;
    case 'b':
      cfg.blockSize = atoi(optarg);
      break;
    case 2:
      cfg.minElems = atol(optarg);
      break;
    case 3:
      cfg.maxElems = atol(optarg);
      break;
    case 4:
      cfg.mode = optarg;
      break;
    case 5:
      cfg.level = optarg;
      break;
    case 6:
      cfg.collide = atoi(optarg);
      break;
    case 7:
      cfg.latKind = optarg;
      break;
    case 8:
      cfg.lanes = true;
      break;
    case 'h':
    default:
      usage(argv[0]);
      return opt == 'h' ? EXIT_SUCCESS : EXIT_FAILURE;
    }
  }

  if (cfg.mode == "atomic" || cfg.mode == "stream" || cfg.mode == "latency")
    haveStride = true;
  if (cfg.mode == "latency") cfg.dims = 4;
  if (!haveStride) {
    fprintf(stderr, "Error: --stride is required\n\n");
    usage(argv[0]);
    return EXIT_FAILURE;
  }

  if (cfg.dims != 1 && cfg.dims != 3 && cfg.dims != 4) {
    fprintf(stderr, "Error: --dims must be 1, 3 or 4\n");
    return EXIT_FAILURE;
  }
  if ((cfg.mode == "sweep") == (cfg.dims == 4)) {
    fprintf(stderr, "Error: --dims 4 requires --mode gather|atomic|stream and "
                    "vice versa\n");
    return EXIT_FAILURE;
  }

  int deviceId = 0;
  cudaDeviceProp prop;
  GPU_ERROR(cudaGetDevice(&deviceId));
  GPU_ERROR(cudaGetDeviceProperties(&prop, deviceId));
  smCount = prop.multiProcessorCount;

  int clockRateKHz = 0;
  GPU_ERROR(cudaDeviceGetAttribute(&clockRateKHz, cudaDevAttrClockRate, deviceId));
  double freqHz = cfg.freqGHz > 0 ? cfg.freqGHz * 1e9 : (double)clockRateKHz * 1e3;

  cout << "Device," << prop.name << "\n";
  cout << "SM count," << smCount << "\n\n";
  cout << "CLOCK_KHZ," << clockRateKHz << "\n";
  if (cfg.mode == "latency") {
    runLatency(cfg, deviceId, prop.warpSize);
    return EXIT_SUCCESS;
  }
  if (cfg.mode != "sweep") {
    runPoint(cfg);
    return EXIT_SUCCESS;
  }

  const string layoutName = cfg.aos ? "AoS" : "SoA";

  if (cfg.dims == 1) {
    if (cfg.sp)
      runSweep<float, 1, true>(cfg, freqHz, "SP", "-");
    else
      runSweep<double, 1, true>(cfg, freqHz, "DP", "-");
  } else {
    if (cfg.sp) {
      if (cfg.aos)
        runSweep<float, 3, true>(cfg, freqHz, "SP", layoutName);
      else
        runSweep<float, 3, false>(cfg, freqHz, "SP", layoutName);
    } else {
      if (cfg.aos)
        runSweep<double, 3, true>(cfg, freqHz, "DP", layoutName);
      else
        runSweep<double, 3, false>(cfg, freqHz, "DP", layoutName);
    }
  }

  return EXIT_SUCCESS;
}
