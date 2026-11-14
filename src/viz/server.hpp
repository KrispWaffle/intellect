#ifndef VIZ_SERVER_HPP
#define VIZ_SERVER_HPP

#include <cstddef>
#include <string>

namespace viz {

// Serves page at / and json at /trace.json on 127.0.0.1, from port upward to
// the first free one (0 lets the system pick), and opens a browser on it when
// asked. Blocks until the process is stopped; throws std::runtime_error if it
// cannot listen.
void serve_http(const std::string &page, const std::string &json, int port,
                bool open_browser, const std::string &what);

// The relay: keeps uploaded traces in memory for 24 hours under codes like
// K7F2-29QX, dropping the oldest when they pass max_bytes in all. POST /traces
// stores the JSON body and answers its code; GET / asks for a code and, when
// listed, shows every stored run; GET /K7F2-29QX shows that trace in the
// viewer. Listens on the IPv4 address host at port (0 lets the system pick)
// until the process is stopped.
void serve_relay(const std::string &host, int port, std::size_t max_bytes, bool listed);

// Posts a trace to the relay at url (http://host[:port][/path]) and returns
// the code it was stored under. summary is the one-line JSON the relay lists
// the run by, or empty. Throws std::runtime_error on failure.
std::string upload_trace(const std::string &url, const std::string &json,
                         const std::string &summary);

} // namespace viz

#endif
