// A child forked while another thread holds the allocator's lock returns from
// fork. The CPU pool's fork handler runs before fork returns, so it must not
// allocate. This program's operator new takes a mutex that another thread
// holds across the fork.
#include "intellect.hpp"
#include "support/check.hpp"
#include "support/stage_log.hpp"
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#ifndef _WIN32
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

std::mutex heap;

void *operator new(std::size_t n) {
  std::lock_guard<std::mutex> lock(heap);
  if (void *p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

int main(int argc, char **argv) {
#ifdef _WIN32
  (void)argc;
  (void)argv;
  std::cout << "skipped: Windows has no fork\n";
  return 77;
#else
  try {
    std::filesystem::path root, cc;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string option = argv[i];
      if (option == "--work-root") root = argv[i + 1];
      else if (option == "--cc") cc = argv[i + 1];
      else throw std::runtime_error("unknown argument: " + option);
    }
    check(!root.empty() && !cc.empty(), "--work-root and --cc are required");
    set_cpu_threads(2);
    if (cpu_threads() < 2) {
      std::cout << "skipped: on one CPU no stage starts the pool\n";
      return 77;
    }
    std::filesystem::create_directories(root);
    JitOptions options;
    options.work_root = root;
    options.compiler = cc;
    auto kernel = JitKernel::compile(matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                                            tensor({192, 192}, pattern(192 * 192, 5))),
                                     {}, options);
    kernel.run();

    std::mutex m;
    std::condition_variable cv;
    bool held = false, forked = false;
    std::thread holder([&] {
      std::lock_guard<std::mutex> allocator(heap);
      std::unique_lock<std::mutex> lock(m);
      held = true;
      cv.notify_one();
      cv.wait(lock, [&] { return forked; });
    });
    {
      std::unique_lock<std::mutex> lock(m);
      cv.wait(lock, [&] { return held; });
    }
    const pid_t child = fork();
    if (child == 0) _exit(0);
    {
      std::lock_guard<std::mutex> lock(m);
      forked = true;
    }
    cv.notify_one();
    holder.join();
    check(child > 0, "fork");
    int status = 0;
    pid_t done = 0;
    for (int i = 0; i < 100 && (done = waitpid(child, &status, WNOHANG)) == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (done == 0) {
      kill(child, SIGKILL);
      waitpid(child, nullptr, 0);
    }
    check(done == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "a child forked while the allocator's lock is held returns from fork");
    std::cout << "Fork: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cout << "Fork failure after " << checks << " checks: " << e.what() << "\n";
    return 1;
  }
#endif
}
