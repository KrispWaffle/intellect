#ifndef WEBGPU_RUNTIME_TEST_HPP
#define WEBGPU_RUNTIME_TEST_HPP

namespace webgpu_detail::test {
// Dawn zero-fills new buffers, which hides an output the kernel does not
// write from a test that poisons the span it passes to run_into.
void upload_output_before_run(bool) noexcept;
void fail_next_readback() noexcept;
}

#endif
