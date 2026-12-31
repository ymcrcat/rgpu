// nvcc -arch=sm_80 -cudart shared tests/hw/cuda13_check.cu -o build/cuda13_check
// scripts/run_cuda13.sh build/cuda13_check
#include <cstdio>
#include <cstring>

extern "C" __global__ void rgpu_check_args(const int* a, const int* b, int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

#define CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s (%d)\n", #call, cudaGetErrorString(err), err); \
    return 1; \
  } \
} while (0)

int main(int argc, char** argv) {
  static_assert(CUDART_VERSION == 13020, "Compile with CUDA 13.2");
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s\n", prop.name);
  if (argc == 2 && !std::strcmp(argv[1], "--fake")) {
    if (std::strcmp(prop.name, "rgpu fake device 0")) return 2;
    // The fake validates the bytes packed by the nvcc-generated launch stub.
    rgpu_check_args<<<1, 64>>>(reinterpret_cast<int*>(0x1111111111111111ull),
                               reinterpret_cast<int*>(0x2222222222222222ull),
                               reinterpret_cast<int*>(0x3333333333333333ull), 42);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    std::puts("PASS: simulated launch arguments");
    return 0;
  }
  constexpr int n = 1024;
  int a[n], b[n], out[n]{};
  for (int i = 0; i < n; ++i) {
    a[i] = i + 1;
    b[i] = 2 * i;
  }
  int* data = nullptr;
  CHECK(cudaMalloc(&data, 3 * sizeof(a)));
  CHECK(cudaMemcpy(data, a, sizeof(a), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(data + n, b, sizeof(b), cudaMemcpyHostToDevice));
  rgpu_check_args<<<4, 256>>>(data, data + n, data + 2*n, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(out, data + 2*n, sizeof(out), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(data));
  for (int i = 0; i < n; ++i) {
    if (out[i] != a[i] + b[i]) {
      std::fprintf(stderr, "wrong sum at %d: %d\n", i, out[i]);
      return 1;
    }
  }
  std::puts("PASS: CUDA 13.2 vector addition");
}
