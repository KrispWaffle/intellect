#ifndef VIZ_SERVER_HPP
#define VIZ_SERVER_HPP

#include <cstddef>
#include <stdexcept>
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

// A run on a relay: its code, for a live run the token that adds chunks to
// it, and how many chunks the relay holds.
struct RelayRun {
  std::string code, token;
  std::size_t sent = 0;
};

// The relay answered and refused, or VIZ_RELAY cannot name a relay, so a
// retry will not help. Other failures, such as an unreachable relay, are
// plain std::runtime_error.
struct RelayRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Starts a run on the relay at url (http://host[:port][/path]) with its first
// chunk, a trace as JSON. A live run takes more chunks with relay_append;
// otherwise the run is complete. summary is the one-line JSON the relay lists
// the run by, or empty.
RelayRun relay_begin(const std::string &url, const std::string &chunk,
                     const std::string &summary, bool live);

// Adds a chunk to a live run: what its trace gained since the last one. An
// empty chunk only shows the run is alive; done ends the run. After a
// std::runtime_error that is not RelayRefused, the same call may be repeated.
void relay_append(const std::string &url, RelayRun &run, const std::string &chunk,
                  const std::string &summary, bool done);

} // namespace viz

#endif
