#ifndef VIZ_SERVER_HPP
#define VIZ_SERVER_HPP

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace viz {

// Serves page at / and json at /trace.json on 127.0.0.1, from port upward to
// the first free one (0 lets the system pick), and opens a browser on it when
// asked. Blocks until the process is stopped; throws std::runtime_error if it
// cannot listen.
void serve_http(const std::string &page, const std::string &json, int port,
                bool open_browser, const std::string &what);

struct RelayOptions {
  std::string host = "0.0.0.0"; // an IPv4 address
  int port = 8800;              // 0 lets the system pick
  std::filesystem::path directory;
  std::size_t max_bytes = std::size_t{1024} << 20;
  int keep_days = 30; // 0 keeps a run until it is deleted or space runs out
  bool listed = true;
  std::string key; // empty leaves the relay open
  // Seconds a live run may go without a chunk before it counts as stopped.
  int stop_after = 30;
  // An http:// or https:// URL to POST a line of text to, with a Title
  // header, when a run of ten seconds or more finishes, when a live run stops
  // without finishing, and when a run first has a value that is not finite.
  // Empty for none.
  std::string notify;
};

// The relay: keeps uploaded runs under codes like K7F2-29QX in directory, as
// runs/CODE/meta.json and runs/CODE/chunks, so they outlast the process. A run
// goes keep_days after its last chunk, and the oldest go when the chunks pass
// max_bytes in all; pinned runs stay through both. POST /traces stores the
// JSON body and answers its code; GET / asks for a code and, when listed,
// shows every stored run and lets the page rename, pin and delete them;
// GET /K7F2-29QX shows that trace in the viewer. With a key, an upload must
// carry it in X-Viz-Key, and a browser logs in with it at POST /login for a
// cookie that every other request needs. Listens until the process is
// stopped; throws std::runtime_error if it cannot listen or another relay
// holds the directory.
void serve_relay(const RelayOptions &options);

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

// Starts a run on the relay at url (http://host[:port][/path], or https://,
// which is sent by running the curl command) with its first chunk, a trace as
// JSON. A live run takes more chunks with relay_append; otherwise the run is
// complete. summary is the one-line JSON the relay lists the run by, or
// empty. VIZ_RELAY_KEY in the environment is sent as the relay's key.
RelayRun relay_begin(const std::string &url, const std::string &chunk,
                     const std::string &summary, bool live);

// Adds a chunk to a live run: what its trace gained since the last one. An
// empty chunk only shows the run is alive; done ends the run. A checkpoint is
// a chunk that holds the whole trace and tells a viewer to drop what it has;
// the relay then drops the chunks before it. After a std::runtime_error that
// is not RelayRefused, the same call may be repeated.
void relay_append(const std::string &url, RelayRun &run, const std::string &chunk,
                  const std::string &summary, bool done, bool checkpoint = false);

} // namespace viz

#endif
