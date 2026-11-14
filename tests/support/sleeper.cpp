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
