#ifndef VIZ_SERVER_HPP
#define VIZ_SERVER_HPP

#include <string>

namespace viz {

// Serves page at / and json at /trace.json on 127.0.0.1, from port upward to
// the first free one (0 lets the system pick), and opens a browser on it when
// asked. Blocks until the process is stopped; throws std::runtime_error if it
// cannot listen.
void serve_http(const std::string &page, const std::string &json, int port,
                bool open_browser, const std::string &what);

} // namespace viz

#endif
