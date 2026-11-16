#ifndef VIZ_HPP
#define VIZ_HPP

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

// Records how each kernel is compiled (tensor graph, lowering, every
// optimization rewrite, stage plan, linearized IR and source) and when
// Kernels compile and run, then shows it in a self-contained HTML viewer.
//
// Run any program with VIZ=1 and, like tinygrad, it serves the viewer at
// http://127.0.0.1:8000/ when it exits and opens a browser, until Ctrl+C.
// VIZ_PORT picks the port, VIZ_BROWSER=0 skips the browser, and VIZ_PATH
// writes that file instead of serving. VIZ_RELAY=http://host:port sends the
// trace to an `intellect relay` instead, while the program runs and when it
// exits, which shows it to other machines.
// Tracing is off otherwise and costs one flag check per generate(),
// Kernel::compile() and run.
namespace viz {

bool enabled();
// Starts or stops recording. Only VIZ=1 serves or writes anything at exit.
void enable(bool on = true);
// Writes everything recorded so far: the HTML viewer, or the raw trace when
// path ends in .json. Throws std::runtime_error if the file cannot be written.
void save(const std::filesystem::path &path);
// Serves everything recorded so far on 127.0.0.1 at port, or the next free
// one (0 lets the system pick), and opens a browser on it if asked, until the
// process is stopped. With VIZ_RELAY set, it uploads there instead and
// returns, ending a live run, and VIZ=1 then publishes nothing more at exit.
// If it can neither listen nor upload, it saves the viewer to a temporary
// file, says where, and returns; it throws std::runtime_error only if that
// file cannot be written.
void serve(int port = 8000, bool open_browser = true);
void clear();
// Records one point of a training metric, such as an accuracy or a learning
// rate. The viewer's Metrics tab plots each name against its step: the first
// call for a name is step 0. Training steps record their loss themselves, as
// "loss", or "loss 2" and so on for further steps compiled in one program.
// Costs one flag check when tracing is off.
void metric(std::string_view name, double value);
// Checks values, such as a layer's weights or gradients: records their lowest,
// highest and mean, and how many are not finite, under name. The viewer's
// Metrics tab lists each name, and when it first held a value not finite.
// One pass over values; free when tracing is off.
void check(std::string_view name, std::span<const float> values);
// Checks every kernel's output after each run, and each stage's of a CPU
// program, the same way, as VIZ_CHECK=1 does. The viewer then names the first
// kernel whose output was not finite. Costs a pass over each output.
void check_values(bool on = true);
// Records a setting of this run, such as a learning rate or a batch size. The
// viewer lists it with the run's details. A name keeps its latest value.
void param(std::string_view name, std::string_view value);
void param(std::string_view name, double value);

// Labels the kernels generated while it is alive and records its lifetime on
// the profiler timeline. Nested scopes on one thread join with '/'.
class Scope {
public:
  explicit Scope(std::string_view name);
  ~Scope();
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

private:
  bool active;
  double start_us = 0;
};

}

#endif
