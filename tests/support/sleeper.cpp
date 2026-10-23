// Stands in for a compiler that hangs, so the JIT tests can check that a
// compile timeout ends the whole process tree. Unless started with --child,
// it first starts a copy of itself that inherits its stdout/stderr, so a JIT
// that kills only its direct child and then waits for end of output hangs.
#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>

int main(int argc, char **argv) {
  if (argc < 2 || std::string(argv[1]) != "--child") {
    std::string child = std::string("\"") + argv[0] + "\" --child";
#ifdef _WIN32
    // cmd /c strips the outer quotes and keeps the inner ones.
    child = "\"start \"\" /b " + child + "\"";
#else
    child += " &";
#endif
    std::system(child.c_str());
  }
  std::this_thread::sleep_for(std::chrono::seconds(120));
  return 0;
}
