#ifndef INTELLECT_SOURCE_CAPTURE_HPP
#define INTELLECT_SOURCE_CAPTURE_HPP

#include "runtime/capture_hooks.hpp"
#include <functional>
#include <iosfwd>
#include <span>
#include <vector>

namespace source_capture {
void assign_ids();
void initialize();
inline constexpr const char *inspect_header = "kernel_id,kernel,backend,inputs,output,source\n";
inline constexpr const char *profile_header =
    "kind,kernel_id,kernel,backend,calls,failures,total_ms,mean_ms,min_ms,max_ms,source\n";
inline constexpr const char *bench_header =
    "kernel_id,kernel,backend,samples,output_elements,median_ms,min_ms,max_ms,source\n";
void write_inspection(std::ostream &, std::uint64_t id, const GeneratedKernel &);
// Calls run warmups times and then samples times, each after poisoning
// output against what it holds now, and returns the sampled times in
// milliseconds, sorted. Throws when a call leaves output different.
std::vector<double> sample(std::span<float> output, int warmups, int samples, const std::function<void()> &run);
}

#endif
