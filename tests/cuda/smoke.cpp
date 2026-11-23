#include "backends/cuda/driver_compat.hpp"
#include "backends/cuda/driver_version.hpp"
#include <nvrtc.h>

#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(CUresult result, const char* api) {
    if (result == CUDA_SUCCESS) return;
    const char* name = nullptr;
    const char* text = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &text);
    throw std::runtime_error(std::string(api) + ": " + (name ? name : "unknown") +
                             " " + (text ? text : ""));
}
void check(nvrtcResult result, const char* api) {
    if (result != NVRTC_SUCCESS)
        throw std::runtime_error(std::string(api) + ": " + nvrtcGetErrorString(result));
}
struct Resources {
    nvrtcProgram program = nullptr;
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUstream stream = nullptr;
    CUdeviceptr a = 0, b = 0, out = 0;
    ~Resources() {
        if (context) {
            cuCtxPushCurrent(context);
            if (stream) cuStreamSynchronize(stream);
            if (out) cuMemFree(out);
            if (b) cuMemFree(b);
            if (a) cuMemFree(a);
            if (stream) cuStreamDestroy(stream);
            if (module) cuModuleUnload(module);
            CUcontext popped = nullptr;
            cuCtxPopCurrent(&popped);
            cuCtxDestroy(context);
        }
        if (program) nvrtcDestroyProgram(&program);
    }
};
bool unavailable(CUresult result) {
    return result == CUDA_ERROR_NO_DEVICE ||
           result == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
           result == CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE;
}
}

int main(int argc, char** argv) {
    bool required = false;
    if (argc == 2 && std::string(argv[1]) == "--require") required = true;
    else if (argc != 1) {
        std::cerr << "Usage: intellect_cuda_smoke [--require]\n";
        return 2;
    }
    try {
        CUresult initialized = cuInit(0);
        if (unavailable(initialized)) {
            std::cerr << "CUDA driver/device unavailable\n";
            return required ? 1 : 77;
        }
        check(initialized, "cuInit");
        int count = 0;
        check(cuDeviceGetCount(&count), "cuDeviceGetCount");
        if (!count) {
            std::cerr << "No CUDA devices\n";
            return required ? 1 : 77;
        }
        CUdevice device;
        check(cuDeviceGet(&device, 0), "cuDeviceGet");
        int major = 0, minor = 0;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "compute major");
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "compute minor");
        int supported_count = 0;
        check(nvrtcGetNumSupportedArchs(&supported_count), "nvrtcGetNumSupportedArchs");
        std::vector<int> supported(supported_count);
        check(nvrtcGetSupportedArchs(supported.data()), "nvrtcGetSupportedArchs");
        int arch = 0;
        for (int value : supported)
            if (value <= major * 10 + minor && value > arch) arch = value;
        if (!arch) throw std::runtime_error("NVRTC has no supported architecture for this device");
        Resources resources;
        const char* source = R"(
extern "C" __global__ void vector_add(const float* a, const float* b, float* out, int n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (unsigned long long)n) out[i] = __fadd_rn(a[i], b[i]);
})";
        check(nvrtcCreateProgram(&resources.program, source, "smoke.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
        std::string target = "--gpu-architecture=compute_" + std::to_string(arch);
        const char* options[] = {target.c_str(), "--fmad=false", "--ftz=false", "--prec-div=true"};
        nvrtcResult compiled = nvrtcCompileProgram(resources.program, 4, options);
        size_t log_size = 0;
        check(nvrtcGetProgramLogSize(resources.program, &log_size), "nvrtcGetProgramLogSize");
        std::string log(log_size, '\0');
        check(nvrtcGetProgramLog(resources.program, log.data()), "nvrtcGetProgramLog");
        if (compiled != NVRTC_SUCCESS) throw std::runtime_error(std::string(nvrtcGetErrorString(compiled)) + "\n" + log);
        size_t ptx_size = 0;
        check(nvrtcGetPTXSize(resources.program, &ptx_size), "nvrtcGetPTXSize");
        std::vector<char> ptx(ptx_size);
        check(nvrtcGetPTX(resources.program, ptx.data()), "nvrtcGetPTX");
        check(cuda_detail::create_context(&resources.context, 0, device), "cuCtxCreate");
        CUcontext popped = nullptr;
        check(cuCtxPopCurrent(&popped), "cuCtxPopCurrent");
        struct Current {
            explicit Current(CUcontext context) { check(cuCtxPushCurrent(context), "cuCtxPushCurrent"); }
            ~Current() { CUcontext context; cuCtxPopCurrent(&context); }
        } current(resources.context);
        const CUresult loaded = cuModuleLoadData(&resources.module, ptx.data());
        if (loaded == CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
            int driver = 0, nvrtc_major = 0, nvrtc_minor = 0;
            check(cuDriverGetVersion(&driver), "cuDriverGetVersion");
            check(nvrtcVersion(&nvrtc_major, &nvrtc_minor), "nvrtcVersion");
            std::cerr << cuda_detail::driver_rejects_ptx(driver, nvrtc_major, nvrtc_minor) << '\n';
            return required ? 1 : 77;
        }
        check(loaded, "cuModuleLoadData");
        CUfunction function;
        check(cuModuleGetFunction(&function, resources.module, "vector_add"), "cuModuleGetFunction");
        check(cuStreamCreate(&resources.stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        int n = 1003;
        std::vector<float> a(n), b(n), out(n);
        for (int i = 0; i < n; ++i) {
            a[i] = static_cast<float>((i * 37) % 251 - 125) * 0.125f;
            b[i] = static_cast<float>((i * 17) % 113 - 56) * 0.0625f;
        }
        size_t bytes = a.size() * sizeof(float);
        check(cuMemAlloc(&resources.a, bytes), "cuMemAlloc a");
        check(cuMemAlloc(&resources.b, bytes), "cuMemAlloc b");
        check(cuMemAlloc(&resources.out, bytes), "cuMemAlloc out");
        check(cuMemcpyHtoD(resources.a, a.data(), bytes), "cuMemcpyHtoD a");
        check(cuMemcpyHtoD(resources.b, b.data(), bytes), "cuMemcpyHtoD b");
        void* args[] = {&resources.a, &resources.b, &resources.out, &n};
        check(cuLaunchKernel(function, (n + 255) / 256, 1, 1, 256, 1, 1, 0, resources.stream, args, nullptr), "cuLaunchKernel");
        check(cuStreamSynchronize(resources.stream), "cuStreamSynchronize");
        check(cuMemcpyDtoH(out.data(), resources.out, bytes), "cuMemcpyDtoH");
        for (int i = 0; i < n; ++i) {
            float expected = a[i] + b[i];
            if (std::bit_cast<std::uint32_t>(out[i]) != std::bit_cast<std::uint32_t>(expected))
                throw std::runtime_error("vector-add bit mismatch at " + std::to_string(i));
        }
        std::cout << "Independent NVRTC/driver smoke: " << n << " bitwise results passed, compute_" << arch << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
