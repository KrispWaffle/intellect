// Minimal HTTP/1.0 for the viz page: the loopback server for one trace, the
// relay that keeps runs on disk under codes for other machines to open, and
// the client that uploads a trace to a relay. Kept apart so windows.h stays
// out of the other sources.
#include "viz/server.hpp"
#include "support/json.hpp"
#include "support/sha256.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
using socket_t = SOCKET;
static void close_socket(socket_t s) { closesocket(s); }
static bool valid(socket_t s) { return s != INVALID_SOCKET; }
static void set_blocking(socket_t s, bool blocking) {
  u_long mode = blocking ? 0 : 1;
  ioctlsocket(s, FIONBIO, &mode);
}
static bool connect_pending() { return WSAGetLastError() == WSAEWOULDBLOCK; }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
using socket_t = int;
static void close_socket(socket_t s) { close(s); }
static bool valid(socket_t s) { return s >= 0; }
static void set_blocking(socket_t s, bool blocking) {
  int flags = fcntl(s, F_GETFL, 0);
  fcntl(s, F_SETFL, blocking ? flags & ~O_NONBLOCK : flags | O_NONBLOCK);
}
static bool connect_pending() { return errno == EINPROGRESS; }
#endif

namespace viz {

namespace {

namespace fs = std::filesystem;

void start_sockets() {
#ifdef _WIN32
  static const bool started = [] {
    WSADATA wsa;
    return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
  }();
  if (!started)
    throw std::runtime_error("viz: cannot start Winsock");
#endif
}

void set_timeout(socket_t s, int seconds) {
#ifdef _WIN32
  DWORD timeout = static_cast<DWORD>(seconds) * 1000;
#else
  timeval timeout{seconds, 0};
#endif
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout),
             sizeof timeout);
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&timeout),
             sizeof timeout);
}

bool send_all(socket_t s, std::string_view data) {
#ifdef MSG_NOSIGNAL
  constexpr int flags = MSG_NOSIGNAL; // a closed tab must not kill the process
#else
  constexpr int flags = 0;
#endif
  while (!data.empty()) {
    int chunk = static_cast<int>(std::min<size_t>(data.size(), 1 << 20));
    int sent = static_cast<int>(send(s, data.data(), chunk, flags));
    if (sent <= 0)
      return false;
    data.remove_prefix(static_cast<size_t>(sent));
  }
  return true;
}

void respond(socket_t client, std::string_view status, std::string_view type,
             std::string_view body, bool head, std::string_view extra = {}) {
  std::string header = "HTTP/1.0 ";
  header += status;
  header += "\r\nContent-Type: ";
  header += type;
  header += "\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nCache-Control: no-store\r\nConnection: close\r\n";
  header += extra;
  header += "\r\n";
  send_all(client, header);
  if (!head)
    send_all(client, body);
}

struct Request {
  std::string method, path, query;
  std::string data; // the header, then any body bytes read with it
  size_t body_at = 0;
};

// Reads the request line and headers, up to 64 KiB.
bool read_head(socket_t client, Request &request) {
  char buffer[4096];
  size_t end;
  while ((end = request.data.find("\r\n\r\n")) == std::string::npos) {
    if (request.data.size() >= 65536)
      return false;
    int got = static_cast<int>(recv(client, buffer, sizeof buffer, 0));
    if (got <= 0)
      return false;
    request.data.append(buffer, static_cast<size_t>(got));
  }
  request.body_at = end + 4;
  std::string_view line(request.data);
  line = line.substr(0, line.find("\r\n"));
  size_t space = line.find(' ');
  request.method = line.substr(0, space);
  std::string_view target = space == std::string_view::npos ? "" : line.substr(space + 1);
  target = target.substr(0, target.find(' '));
  size_t question = target.find('?');
  request.path = target.substr(0, question);
  if (question != std::string_view::npos)
    request.query = target.substr(question + 1);
  return true;
}

// The value of a header, matching its name in any case; empty if absent.
std::string header(const Request &request, std::string_view name) {
  std::string_view head(request.data.data(), request.body_at);
  size_t at = head.find("\r\n");
  while (at != std::string_view::npos && at + 2 < head.size()) {
    size_t next = head.find("\r\n", at + 2);
    std::string_view line = head.substr(at + 2, next - at - 2);
    size_t colon = line.find(':');
    if (colon == name.size() &&
        std::equal(name.begin(), name.end(), line.begin(), [](char a, char b) {
          return std::tolower(static_cast<unsigned char>(a)) ==
                 std::tolower(static_cast<unsigned char>(b));
        })) {
      std::string_view value = line.substr(colon + 1);
      while (!value.empty() && value.front() == ' ')
        value.remove_prefix(1);
      return std::string(value);
    }
    at = next;
  }
  return {};
}

// Binds host at port, or the next free one of the following tries - 1 (port 0
// lets the system pick), and listens. Returns the port bound.
int listen_on(socket_t server, const std::string &host, int port, int tries) {
  if (port < 0 || port > 65535)
    throw std::runtime_error("viz: port " + std::to_string(port) + " is out of range");
#ifndef _WIN32
  // Rebinding right after a previous run's socket closed is fine; on Windows
  // the same option would let two servers share a port.
  int yes = 1;
  setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("viz: " + host + " is not an IPv4 address");
  int last = port == 0 ? 0 : std::min(port + tries - 1, 65535);
  int bound = -1;
  for (int p = port; p <= last; p++) {
    addr.sin_port = htons(static_cast<unsigned short>(p));
    if (bind(server, reinterpret_cast<sockaddr *>(&addr), sizeof addr) == 0) {
      bound = p;
      break;
    }
  }
  if (bound < 0 || listen(server, 16) != 0) {
    if (port == 0)
      throw std::runtime_error("viz: cannot listen on " + host);
    throw std::runtime_error(last == port ? "viz: port " + std::to_string(port) + " is in use"
                                          : "viz: ports " + std::to_string(port) + "-" +
                                                std::to_string(last) +
                                                " are in use; set VIZ_PORT");
  }
  if (bound == 0) {
    socklen_t size = sizeof addr;
    getsockname(server, reinterpret_cast<sockaddr *>(&addr), &size);
    bound = ntohs(addr.sin_port);
  }
  return bound;
}

// A listening socket closed when it goes out of scope.
struct Listener {
  socket_t socket;
  Listener() : socket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) {
    if (!valid(socket))
      throw std::runtime_error("viz: cannot create a socket");
  }
  ~Listener() { close_socket(socket); }
  Listener(const Listener &) = delete;
  Listener &operator=(const Listener &) = delete;
};

void handle(socket_t client, const std::string &page, const std::string &json) {
  set_timeout(client, 5);
  Request request;
  if (!read_head(client, request))
    return;
  bool head = request.method == "HEAD";
  if (request.method != "GET" && !head)
    respond(client, "405 Method Not Allowed", "text/plain", "GET only\n", head);
  else if (request.path == "/" || request.path == "/index.html")
    respond(client, "200 OK", "text/html; charset=utf-8", page, head);
  else if (request.path == "/trace.json")
    respond(client, "200 OK", "application/json", json, head);
  else
    respond(client, "404 Not Found", "text/plain", "not found\n", head);
}

// The URL is built from a number, so it is safe to hand to the shell.
void open_url(const std::string &url) {
#ifdef _WIN32
  std::string command = "start \"\" \"" + url + "\"";
#elif defined(__APPLE__)
  std::string command = "open '" + url + "' >/dev/null 2>&1";
#else
  std::string command = "xdg-open '" + url + "' >/dev/null 2>&1 &";
#endif
  if (std::system(command.c_str()) != 0)
    std::cerr << "viz: could not open a browser; visit " << url << "\n";
}

// ---- The relay ----

// Codes skip 0, 1, I, L and O, which read alike.
constexpr std::string_view code_alphabet = "23456789ABCDEFGHJKMNPQRSTUVWXYZ";
constexpr size_t code_length = 8;
constexpr int relay_connections = 64;

// Canonical XXXX-XXXX for a typed code in any case, with or without spaces
// and dashes; empty if it cannot be one.
std::string canonical_code(std::string_view text) {
  std::string code;
  for (char c : text) {
    if (c == '-' || c == ' ' || c == '+')
      continue;
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (code_alphabet.find(c) == std::string_view::npos || code.size() == code_length)
      return {};
    code += c;
  }
  if (code.size() != code_length)
    return {};
  code.insert(code_length / 2, "-");
  return code;
}

// At most bytes of text, cut between UTF-8 characters.
std::string utf8_prefix(std::string text, size_t bytes) {
  if (text.size() <= bytes)
    return text;
  while (bytes > 0 && (static_cast<unsigned char>(text[bytes]) & 0xC0) == 0x80)
    bytes--;
  text.resize(bytes);
  return text;
}

// The same, with an ellipsis where text was cut.
std::string clip(std::string text, size_t bytes) {
  const bool cut = text.size() > bytes;
  return utf8_prefix(std::move(text), bytes) + (cut ? "\xE2\x80\xA6" : "");
}

// A run's name as typed: one line of at most 80 bytes.
std::string clean_name(std::string text) {
  for (char &c : text)
    if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F)
      c = ' ';
  text.erase(0, text.find_first_not_of(' '));
  text = utf8_prefix(std::move(text), 80);
  text.erase(text.find_last_not_of(' ') + 1);
  return text;
}

struct Entry {
  long long id = 0;
  std::string title, backend;
};

// What the uploader says its trace holds. The relay shows it as text and
// does not check it against the trace.
struct Summary {
  bool known = false;
  size_t kernels = 0, events = 0, roots = 0, seconds = 0;
  std::string program, command, commit, branch, device;
  std::string bad; // what first held a value that was not finite, if anything did
  bool finished = false;
  std::vector<Entry> entries;
};

Summary parse_summary(const std::string &text) try {
  Summary summary;
  if (text.empty())
    return summary;
  const json::Value root = json::parse(text);
  auto count = [&root](std::string_view key) {
    const json::Value *value = root.find(key);
    bool ok = value && value->is(json::Value::Kind::Number) && value->number >= 0 &&
              value->number < 1e12;
    return ok ? static_cast<size_t>(value->number) : size_t{0};
  };
  auto string = [](const json::Value &object, std::string_view key) {
    const json::Value *value = object.find(key);
    return value && value->is(json::Value::Kind::String)
               ? clip(value->text, key == "command" ? 240 : 80)
               : std::string();
  };
  summary.kernels = count("kernels");
  summary.events = count("events");
  summary.roots = count("roots");
  summary.seconds = count("seconds");
  summary.program = string(root, "program");
  summary.command = string(root, "command");
  summary.commit = string(root, "commit");
  summary.branch = string(root, "branch");
  summary.device = string(root, "device");
  summary.bad = string(root, "bad");
  if (const json::Value *finished = root.find("finished"); finished)
    summary.finished = finished->boolean;
  if (const json::Value *entries = root.find("entries");
      entries && entries->is(json::Value::Kind::Array))
    for (const json::Value &item : entries->items) {
      if (summary.entries.size() == 8)
        break;
      const json::Value *id = item.find("id");
      if (!id || !id->is(json::Value::Kind::Number) || id->number < 0 || id->number > 1e12)
        continue;
      summary.entries.push_back(
          {static_cast<long long>(id->number), string(item, "title"), string(item, "backend")});
    }
  summary.known = true;
  return summary;
} catch (const std::exception &) {
  return {};
}

// How long a live run may go without a chunk before it counts as stopped.
// Senders add an empty chunk at least every 10 seconds.
std::string duration_text(size_t seconds);

// A message for the URL a relay was started with --notify: what happened to
// a run. The title is one line; the body says more.
struct Notice {
  std::string title, body;
};
// Defined with the client below, whose POST it uses.
void post_notice(const std::string &url, const Notice &notice);

// Stored times are on the wall clock, so they mean the same after a restart.
long long unix_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// A run as the relay's index holds it: what meta.json stores, and where each
// chunk of its trace ends in its chunks file. A live run takes more chunks
// from whoever holds its token, until that sender says it is done.
struct Run {
  std::string code, token;
  // Where each chunk the relay holds ends in the chunks file. The first of
  // them is chunk number `first`: a checkpoint takes the place of every
  // chunk before it, and later chunks keep their numbers.
  std::vector<std::uint64_t> ends;
  std::uint64_t first = 0;
  bool done = true;
  long long created = 0, updated = 0; // unix seconds; updated is the last chunk's
  std::string peer;
  std::string said; // the summary as the uploader sent it
  Summary summary;
  std::string name;
  bool pinned = false;
  // When this relay last heard from the run's sender. Not stored, so a run
  // that was live when the relay stopped is stopped until its program adds
  // to it again.
  std::optional<std::chrono::steady_clock::time_point> heard;
  // What a notice already said of this run, so it is said once.
  bool told_done = false, told_bad = false, told_stopped = false;

  std::uint64_t bytes() const { return ends.empty() ? 0 : ends.back(); }
  // "stopped" is a live run whose sender went quiet without ending it, as
  // after a crash.
  const char *state(std::chrono::steady_clock::time_point now, std::chrono::seconds quiet) const {
    return done ? "done" : heard && now - *heard < quiet ? "live" : "stopped";
  }
};

// A chunks file is a run's chunks in the order they arrived, each a JSON
// object with '<' escaped, written as a record: its length in decimal, a
// newline, the chunk, a newline. Only ever appended to, so a crash can damage
// no more than the last record.
std::uint64_t record_size(std::uint64_t chunk) {
  return std::to_string(chunk).size() + 1 + chunk + 1;
}

// Where each complete record of a chunks file ends.
std::vector<std::uint64_t> record_ends(const fs::path &path) {
  std::vector<std::uint64_t> ends;
  std::error_code failed;
  const std::uint64_t size = fs::file_size(path, failed);
  std::ifstream file(path, std::ios::binary);
  if (failed || !file)
    return ends;
  for (std::uint64_t at = 0;;) {
    char head[24];
    file.clear();
    file.seekg(static_cast<std::streamoff>(at));
    file.read(head, sizeof head);
    const std::string_view text(head, static_cast<size_t>(file.gcount()));
    const size_t newline = text.find('\n');
    if (newline == std::string_view::npos)
      break;
    std::uint64_t length = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + newline, length);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + newline || length > size)
      break;
    // The record's last byte, which a record cut short does not have.
    const std::uint64_t end = at + newline + 1 + length + 1;
    file.clear();
    file.seekg(static_cast<std::streamoff>(end - 1));
    if (file.get() != '\n')
      break;
    ends.push_back(end);
    at = end;
  }
  return ends;
}

std::string read_file(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (!file)
    throw std::runtime_error("cannot read " + path.string());
  return text;
}

// Keeps DIR/lock held until the process ends. Two relays on one directory
// would each drop and truncate what the other is writing.
void lock_directory(const fs::path &root) {
  const fs::path path = root / "lock";
#ifdef _WIN32
  const bool taken = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr) == INVALID_HANDLE_VALUE &&
                     GetLastError() == ERROR_SHARING_VIOLATION;
#else
  const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
  const bool taken = fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK;
#endif
  if (taken)
    throw std::runtime_error("relay: another relay is using " + root.string() +
                             "; give this one its own --dir");
}

enum class Appended { Ok, Unknown, Forbidden, Finished, OutOfOrder, TooLarge, Pinned };

// The runs under root: runs/CODE/meta.json and runs/CODE/chunks. The index
// holds every run's metadata in upload order, so the oldest go first when
// space runs out; chunks are read from disk when a viewer asks. A list, so
// dropping one run leaves references to the others valid. One mutex covers
// the index and the files, so a run is never read while it is removed.
struct Store {
  std::mutex mutex;
  fs::path root;
  std::list<Run> runs;
  std::uint64_t bytes = 0; // of every run's chunks file
  std::uint64_t max_bytes = 0;
  int keep_days = 0;  // a run goes this long after its last chunk; 0 keeps it
  bool listed = true; // the page at / shows every run and manages them
  // How long a live run may go without a chunk before it counts as stopped.
  // Senders add an empty chunk at least every 10 seconds.
  std::chrono::seconds quiet{30};
  // Where notices go, and those waiting to be sent. Empty for none.
  std::string notify;
  std::vector<Notice> notices;
  std::mt19937_64 random{std::random_device{}()};

  // A notice about run: what happened and, below it, the run's command line.
  static Notice notice_of(const Run &run, std::string_view what, const std::string &more) {
    const std::string name = !run.name.empty()              ? run.name
                             : !run.summary.program.empty() ? run.summary.program
                                                            : "run " + run.code;
    std::string title = std::string(what) + ": " + name;
    // The title travels as a header, where a line break would start another.
    for (char &c : title)
      if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F)
        c = ' ';
    return {clip(title, 120), "Run " + run.code + " " + more +
                                  (run.summary.command.empty() ? "" : "\n" + run.summary.command)};
  }

  // Queues what there is to say of run that no notice said yet: that it holds
  // a value that is not finite, or that it finished. A run of under ten
  // seconds finishes without a notice; those are not waited for.
  void announce(Run &run) {
    if (notify.empty())
      return;
    if (!run.summary.bad.empty() && !run.told_bad) {
      run.told_bad = true;
      notices.push_back(notice_of(run, "not finite", "has a value that is not finite, first in " +
                                                         run.summary.bad + "."));
    }
    if (run.done && !run.told_done) {
      run.told_done = true;
      if (run.summary.seconds >= 10)
        notices.push_back(notice_of(run, "finished", "finished after " + duration_text(run.summary.seconds) + "."));
    }
  }

  // The notices waiting, with one for each live run that just went quiet for
  // longer than `quiet` without finishing, as after a crash.
  std::vector<Notice> take_notices() {
    std::lock_guard lock(mutex);
    const auto now = std::chrono::steady_clock::now();
    for (Run &run : runs) {
      const bool stopped = !run.done && run.heard && now - *run.heard >= quiet;
      if (stopped && !run.told_stopped)
        notices.push_back(notice_of(run, "stopped", "stopped sending without finishing, after running " +
                                                        duration_text(run.summary.seconds) + "."));
      run.told_stopped = stopped;
    }
    return std::exchange(notices, {});
  }

  fs::path directory(const Run &run) const { return root / "runs" / run.code; }

  // Reads every run under root, cutting a record a crash left incomplete off
  // the end of its chunks file so that the next one lands after a whole one.
  void load() {
    if (fs::create_directories(root / "runs")) {
      // Runs hold generated source, and live runs their tokens.
      std::error_code ignored;
      fs::permissions(root / "runs", fs::perms::owner_all, ignored);
    }
    lock_directory(root);
    for (const fs::directory_entry &entry : fs::directory_iterator(root / "runs")) {
      const std::string code = entry.path().filename().string();
      if (!entry.is_directory() || canonical_code(code) != code)
        continue;
      try {
        const json::Value meta = json::parse(read_file(entry.path() / "meta.json"));
        auto text = [&meta](std::string_view key) {
          const json::Value *value = meta.find(key);
          return value && value->is(json::Value::Kind::String) ? value->text : std::string();
        };
        auto number = [&meta](std::string_view key) {
          const json::Value *value = meta.find(key);
          return value && value->is(json::Value::Kind::Number)
                     ? static_cast<long long>(value->number)
                     : 0LL;
        };
        auto flag = [&meta](std::string_view key) {
          const json::Value *value = meta.find(key);
          return value && value->boolean;
        };
        Run run;
        run.code = code;
        run.token = text("token");
        run.done = flag("done");
        run.first = static_cast<std::uint64_t>(number("first"));
        run.created = number("created");
        run.updated = number("updated");
        run.peer = text("peer");
        run.said = text("summary");
        run.summary = parse_summary(run.said);
        run.name = text("name");
        run.pinned = flag("pinned");
        // What a run had come to before this relay started is not news.
        run.told_done = run.done;
        run.told_bad = !run.summary.bad.empty();
        const fs::path chunks = entry.path() / "chunks";
        run.ends = record_ends(chunks);
        if (run.ends.empty())
          throw std::runtime_error("it has no complete chunk");
        if (fs::file_size(chunks) != run.bytes())
          fs::resize_file(chunks, run.bytes());
        bytes += run.bytes();
        runs.push_back(std::move(run));
      } catch (const std::exception &e) {
        std::cerr << "relay: skipping " << entry.path().string() << ": " << e.what() << std::endl;
      }
    }
    runs.sort([](const Run &a, const Run &b) {
      return a.created != b.created ? a.created < b.created : a.code < b.code;
    });
    expire();
  }

  // Written whole under another name and renamed over the old file, so a
  // crash leaves one or the other.
  void write_meta(const Run &run) const {
    const fs::path path = directory(run) / "meta.json", partial = directory(run) / "meta.json.new";
    {
      std::ofstream file(partial, std::ios::binary | std::ios::trunc);
      file << "{\"code\":" << json::quote(run.code) << ",\"token\":" << json::quote(run.token)
           << ",\"done\":" << (run.done ? "true" : "false") << ",\"first\":" << run.first
           << ",\"created\":" << run.created
           << ",\"updated\":" << run.updated << ",\"peer\":" << json::quote(run.peer)
           << ",\"summary\":" << json::quote(run.said) << ",\"name\":" << json::quote(run.name)
           << ",\"pinned\":" << (run.pinned ? "true" : "false") << "}\n";
      file.flush();
      if (!file)
        throw std::runtime_error("cannot write " + partial.string());
    }
    fs::rename(partial, path);
  }

  // Appends chunk to the run's file as its next record.
  void write_chunk(Run &run, const std::string &chunk) {
    const fs::path path = directory(run) / "chunks";
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file << chunk.size() << '\n' << chunk << '\n';
    file.flush();
    if (!file) {
      // Part of a record would put every later one out of place.
      file.close();
      std::error_code ignored;
      fs::resize_file(path, run.bytes(), ignored);
      throw std::runtime_error("cannot write " + path.string());
    }
    const std::uint64_t size = record_size(chunk.size());
    run.ends.push_back(run.bytes() + size);
    bytes += size;
  }

  // Makes chunk the run's only one: a checkpoint, which holds the whole trace
  // and so replaces every chunk before it. Written beside the old file and
  // renamed over it, so a crash leaves one or the other.
  void write_checkpoint(Run &run, const std::string &chunk, std::uint64_t number) {
    const fs::path path = directory(run) / "chunks", partial = directory(run) / "chunks.new";
    {
      std::ofstream file(partial, std::ios::binary | std::ios::trunc);
      file << chunk.size() << '\n' << chunk << '\n';
      file.flush();
      if (!file)
        throw std::runtime_error("cannot write " + partial.string());
    }
    fs::rename(partial, path);
    bytes -= run.bytes();
    run.ends = {record_size(chunk.size())};
    run.first = number;
    bytes += run.bytes();
  }

  std::list<Run>::iterator drop(std::list<Run>::iterator run) {
    std::error_code failed;
    fs::remove_all(directory(*run), failed);
    if (failed)
      std::cerr << "relay: cannot remove " << directory(*run).string() << ": " << failed.message()
                << std::endl;
    bytes -= run->bytes();
    return runs.erase(run);
  }

  void expire() {
    if (keep_days == 0)
      return;
    const long long oldest = unix_now() - keep_days * 86400LL;
    for (auto it = runs.begin(); it != runs.end();)
      it = !it->pinned && it->updated < oldest ? drop(it) : std::next(it);
  }

  // Drops the oldest runs until extra more bytes fit. Pinned runs and keep,
  // the run being added to, stay, so nothing is dropped unless that is enough.
  // freed is how much of keep the new bytes replace.
  Appended make_room(std::uint64_t extra, const Run *keep, std::uint64_t freed = 0) {
    std::uint64_t pinned = 0;
    for (const Run &run : runs)
      if (&run != keep && run.pinned)
        pinned += run.bytes();
    if ((keep ? keep->bytes() - freed : 0) + pinned + extra > max_bytes)
      return pinned ? Appended::Pinned : Appended::TooLarge;
    while (bytes - freed + extra > max_bytes)
      drop(std::find_if(runs.begin(), runs.end(),
                        [keep](const Run &run) { return &run != keep && !run.pinned; }));
    return Appended::Ok;
  }

  Run *locate(const std::string &code) {
    for (Run &run : runs)
      if (run.code == code)
        return &run;
    return nullptr;
  }

  // What a viewer needs of a run from chunk `first` on: its state and those
  // chunks, as JSON. False if the relay has no such run.
  bool chunks_json(const std::string &code, size_t first, std::string &out) {
    std::lock_guard lock(mutex);
    expire();
    const Run *run = locate(code);
    if (!run)
      return false;
    // A viewer that asks from before a checkpoint gets the checkpoint, which
    // tells it to drop what it has. "next" is the number to ask from next.
    first = first > run->first ? static_cast<size_t>(first - run->first) : 0;
    out = "{\"state\":\"";
    out += run->state(std::chrono::steady_clock::now(), quiet);
    out += "\",\"next\":" + std::to_string(run->first + run->ends.size()) + ",\"chunks\":[";
    if (first < run->ends.size()) {
      const std::uint64_t start = first ? run->ends[first - 1] : 0;
      std::string records(static_cast<size_t>(run->bytes() - start), '\0');
      const fs::path path = directory(*run) / "chunks";
      std::ifstream file(path, std::ios::binary);
      file.seekg(static_cast<std::streamoff>(start));
      if (!file.read(records.data(), static_cast<std::streamsize>(records.size())))
        throw std::runtime_error("cannot read " + path.string());
      out.reserve(out.size() + records.size() + 2);
      size_t at = 0;
      for (size_t i = first; i < run->ends.size(); i++) {
        const size_t end = static_cast<size_t>(run->ends[i] - start);
        const size_t chunk = records.find('\n', at) + 1;
        if (i > first)
          out += ',';
        out.append(records, chunk, end - 1 - chunk);
        at = end;
      }
    }
    out += "]}";
    return true;
  }

  // Pinned runs first, then the rest, each newest first.
  std::vector<Run> list() {
    std::lock_guard lock(mutex);
    expire();
    std::vector<Run> out(runs.rbegin(), runs.rend());
    std::stable_partition(out.begin(), out.end(), [](const Run &run) { return run.pinned; });
    return out;
  }

  // Stores a new run with its first chunk and gives it its code, and its
  // token if it is live.
  Appended add(Run &run, const std::string &chunk) {
    std::lock_guard lock(mutex);
    expire();
    if (Appended room = make_room(record_size(chunk.size()), nullptr); room != Appended::Ok)
      return room;
    do {
      std::string raw;
      std::uniform_int_distribution<size_t> pick(0, code_alphabet.size() - 1);
      for (size_t i = 0; i < code_length; i++)
        raw += code_alphabet[pick(random)];
      run.code = canonical_code(raw);
    } while (locate(run.code));
    if (!run.done) {
      std::random_device device;
      char word[9];
      for (int i = 0; i < 4; i++) {
        std::snprintf(word, sizeof word, "%08x", static_cast<unsigned>(device()));
        run.token += word;
      }
      run.heard = std::chrono::steady_clock::now();
    }
    run.created = run.updated = unix_now();
    fs::create_directories(directory(run));
    try {
      write_chunk(run, chunk);
      write_meta(run);
    } catch (...) {
      bytes -= run.bytes();
      std::error_code ignored;
      fs::remove_all(directory(run), ignored);
      throw;
    }
    announce(run);
    runs.push_back(run);
    return Appended::Ok;
  }

  // Adds chunk number seq (null for none, which only shows the sender is
  // alive) to a live run. A chunk the run already holds is accepted again
  // without being stored, so a sender may repeat one whose answer it lost.
  // A checkpoint replaces the chunks before it.
  Appended append(const std::string &code, const std::string &token, std::uint64_t seq,
                  const std::string *chunk, const std::string &said, bool done, bool checkpoint) {
    std::lock_guard lock(mutex);
    expire();
    Run *run = locate(code);
    if (!run)
      return Appended::Unknown;
    if (run->token.empty() || run->token != token)
      return Appended::Forbidden;
    if (run->done)
      return Appended::Finished;
    const std::uint64_t next = run->first + run->ends.size();
    if (chunk && seq > next)
      return Appended::OutOfOrder;
    const bool stored = chunk && seq == next;
    if (stored) {
      const std::uint64_t size = record_size(chunk->size());
      if (Appended room = make_room(size, run, checkpoint ? run->bytes() : 0); room != Appended::Ok)
        return room;
      if (checkpoint)
        write_checkpoint(*run, *chunk, seq);
      else
        write_chunk(*run, *chunk);
      run->updated = unix_now();
    }
    const bool described = !said.empty() && said != run->said;
    if (described) {
      run->said = said;
      run->summary = parse_summary(said);
    }
    run->done = done;
    run->heard = std::chrono::steady_clock::now();
    if (stored || described || done)
      write_meta(*run);
    announce(*run);
    return Appended::Ok;
  }

  // What the relay's page does to a run: "pin", "unpin", "name" (to name,
  // or to nothing) or "delete". False if the relay has no such run.
  bool manage(const std::string &code, std::string_view action, const std::string &name) {
    std::lock_guard lock(mutex);
    expire();
    auto run = std::find_if(runs.begin(), runs.end(),
                            [&code](const Run &run) { return run.code == code; });
    if (run == runs.end())
      return false;
    if (action == "delete") {
      drop(run);
      return true;
    }
    if (action == "name")
      run->name = name;
    else
      run->pinned = action == "pin";
    write_meta(*run);
    return true;
  }
};

std::string html_escape(std::string_view text) {
  std::string out;
  for (char c : text) {
    switch (c) {
    case '&': out += "&amp;"; break;
    case '<': out += "&lt;"; break;
    case '>': out += "&gt;"; break;
    case '"': out += "&quot;"; break;
    default: out += c;
    }
  }
  return out;
}

std::string plural(size_t n, std::string_view word) {
  return std::to_string(n) + " " + std::string(word) + (n == 1 ? "" : "s");
}

std::string size_text(std::uint64_t bytes) {
  char text[32];
  if (bytes < (std::uint64_t{1} << 20))
    std::snprintf(text, sizeof text, "%d KiB", static_cast<int>((bytes + 1023) >> 10));
  else
    std::snprintf(text, sizeof text, bytes % (std::uint64_t{1} << 20) ? "%.1f MiB" : "%.0f MiB",
                  static_cast<double>(bytes) / (1 << 20));
  return text;
}

std::string age_text(long long seconds) {
  const long long minutes = seconds / 60;
  if (minutes < 1)
    return "just now";
  if (minutes < 60)
    return std::to_string(minutes) + " min ago";
  if (minutes < 48 * 60)
    return std::to_string(minutes / 60) + " h ago";
  return std::to_string(minutes / (24 * 60)) + " d ago";
}

// One run in the list: a link to its viewer, what it holds, what the page
// can do to it, and a link to each of its first kernels. Links are relative,
// so a path prefix still works.
// "42 s", "3 min 5 s" or "2 h 10 min".
std::string duration_text(size_t seconds) {
  if (seconds == 0)
    return "under 1 s";
  if (seconds < 60)
    return std::to_string(seconds) + " s";
  if (seconds < 3600)
    return std::to_string(seconds / 60) + " min " + std::to_string(seconds % 60) + " s";
  return std::to_string(seconds / 3600) + " h " + std::to_string(seconds % 3600 / 60) + " min";
}

std::string run_row(const Run &run, std::chrono::steady_clock::time_point now, long long clock,
                    std::chrono::seconds quiet) {
  const Summary &summary = run.summary;
  std::string title = !run.name.empty()          ? run.name
                      : !summary.program.empty() ? summary.program
                      : !summary.entries.empty() ? summary.entries.front().title
                                                 : "Trace";
  const std::string state = run.state(now, quiet);
  std::string row = "<li class=\"run\" data-code=\"" + run.code + "\" data-name=\"" +
                    html_escape(run.name) + "\"><a class=\"run-main\" href=\"" + run.code +
                    "\"><span class=\"run-title\">" + html_escape(title) + "</span>";
  if (run.pinned)
    row += "<span class=\"state pinned\">pinned</span>";
  if (state != "done")
    row += "<span class=\"state " + state + "\">" + state + "</span>";
  if (!summary.bad.empty())
    row += "<span class=\"state bad\" title=\"First in " + html_escape(summary.bad) +
           "\">not finite</span>";
  row += "<code class=\"run-code\">" + run.code + "</code></a>\n<div class=\"run-meta\"><span>";
  if (!run.name.empty() && !summary.program.empty())
    row += html_escape(summary.program) + " &middot; ";
  if (summary.known)
    row += plural(summary.kernels, "kernel") + " &middot; " + plural(summary.events, "event") +
           " &middot; ";
  if (summary.known && state != "live")
    row += (summary.finished ? "took " : "ran ") + duration_text(summary.seconds) + " &middot; ";
  row += size_text(run.bytes()) + " &middot; " +
         (state == "live" ? "running for " + duration_text(summary.seconds)
                          : age_text(clock - run.updated)) +
         " &middot; from " + html_escape(run.peer) + "</span><span class=\"run-actions\">";
  row += run.pinned ? "<button type=\"button\" data-do=\"unpin\">Unpin</button>"
                    : "<button type=\"button\" data-do=\"pin\">Pin</button>";
  row += "<button type=\"button\" data-do=\"compare\">Compare</button>"
         "<button type=\"button\" data-do=\"rename\">Rename</button>"
         "<button type=\"button\" data-do=\"delete\">Delete</button></span></div>\n";
  // What tells this run from another of the same program: its command line,
  // the commit it ran from and its device.
  std::string detail = summary.command.empty() ? "" : "<code>" + html_escape(summary.command) + "</code>";
  auto more = [&detail](const std::string &text) {
    if (!text.empty())
      detail += (detail.empty() ? "" : " &middot; ") + text;
  };
  more(summary.commit.empty() ? html_escape(summary.branch)
                              : html_escape(summary.commit.substr(0, 8)) +
                                    (summary.branch.empty() ? "" : " on " + html_escape(summary.branch)));
  more(html_escape(summary.device));
  more(summary.bad.empty() ? "" : "first value not finite in " + html_escape(summary.bad));
  if (!detail.empty())
    row += "<div class=\"run-detail\">" + detail + "</div>\n";
  if (!summary.entries.empty()) {
    row += "<div class=\"chips\">";
    for (const Entry &entry : summary.entries) {
      row += "<a class=\"chip\" href=\"" + run.code + "#k=" + std::to_string(entry.id) +
             "\"><b>#" + std::to_string(entry.id) + "</b>" + html_escape(entry.title);
      if (!entry.backend.empty())
        row += "<span>" + html_escape(entry.backend) + "</span>";
      row += "</a>";
    }
    if (summary.roots > summary.entries.size())
      row += "<span class=\"more\">+" + std::to_string(summary.roots - summary.entries.size()) +
             " more</span>";
    row += "</div>\n";
  }
  // Shown by the page's script when a line of the row is cut.
  return row + "<button type=\"button\" class=\"expand\" data-do=\"more\" hidden>Show more</button></li>\n";
}

// The start of the relay's own pages, in the viewer's colors and header. The
// name links to the list of runs, which root leads to from this page.
std::string page_top(std::string_view root) {
  std::string page = R"(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>intellect viz &middot; remote</title>
<script>
// The theme the viewer's Theme button stored, so the list and a run opened
// from it use the same colours.
(() => {
  let pref = 'auto';
  try { pref = localStorage.getItem('intellect-viz-theme') || 'auto'; } catch {}
  const system = matchMedia('(prefers-color-scheme: dark)');
  const paint = () => {
    document.documentElement.dataset.theme = pref === 'dark' || (pref === 'auto' && system.matches) ? 'dark' : 'light';
  };
  system.addEventListener('change', paint);
  paint();
})();
</script>
<style>
:root { color-scheme: light; --page: #f9f9f7; --surface-1: #fcfcfb; --surface-2: #f3f2ee;
  --surface-3: #e7e6e0; --text-1: #0b0b0b; --text-2: #52514e; --text-3: #6f6e69;
  --border: rgba(11, 11, 11, 0.10); --border-strong: rgba(11, 11, 11, 0.22);
  --wash: rgba(11, 11, 11, 0.04); --s1: #2a78d6; --live: #12855c; --critical: #d03b3b;
  --sans: system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: ui-monospace, "Cascadia Mono", "SF Mono", Consolas, Menlo, monospace; }
:root[data-theme="dark"] { color-scheme: dark; --page: #0d0d0d; --surface-1: #1a1a19;
  --surface-2: #222221; --surface-3: #2e2e2c; --text-1: #f0efec; --text-2: #c3c2b7;
  --text-3: #93928b; --border: rgba(255, 255, 255, 0.10);
  --border-strong: rgba(255, 255, 255, 0.24); --wash: rgba(255, 255, 255, 0.05);
  --s1: #3987e5; --live: #2fbf8a; --critical: #e66767; }
* { box-sizing: border-box; }
html, body { min-height: 100%; margin: 0; }
body { background: var(--page); color: var(--text-1); font: 13px/1.45 var(--sans); }
header { display: flex; align-items: center; gap: 8px; padding: 8px 14px;
  background: var(--surface-1); border-bottom: 1px solid var(--border); }
.brand { margin: -3px -7px; padding: 3px 7px; border-radius: 6px; color: inherit;
  font-weight: 650; letter-spacing: .2px; text-decoration: none; }
.brand:hover { background: var(--wash); }
.brand span { color: var(--text-3); font-weight: 500; }
.source { display: inline-flex; align-items: center; gap: 6px; padding: 1px 9px 1px 8px;
  border: 1px solid color-mix(in srgb, var(--s1) 38%, transparent); border-radius: 999px;
  background: color-mix(in srgb, var(--s1) 11%, transparent); color: var(--s1);
  font-size: 12px; font-weight: 550; line-height: 18px; }
.source::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--s1); }
main { width: min(760px, 100%); margin: 0 auto; padding: 32px 16px 64px; }
main.alone { width: min(472px, 100%); padding-top: 14vh; }
.card { padding: 22px 24px; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 14px; box-shadow: 0 1px 2px rgba(0, 0, 0, .04), 0 12px 32px rgba(0, 0, 0, .05); }
h1 { margin: 0 0 4px; font-size: 18px; font-weight: 650; letter-spacing: -.2px; }
p { margin: 0; color: var(--text-2); font-size: 14px; }
form { display: flex; gap: 8px; margin-top: 16px; }
input { flex: 1; min-width: 0; padding: 9px 12px; background: var(--page); color: var(--text-1);
  border: 1px solid var(--border-strong); border-radius: 8px; font: 600 18px/1.3 var(--mono);
  letter-spacing: .14em; text-align: center; text-transform: uppercase; }
input::placeholder { color: var(--text-3); opacity: .55; font-weight: 400; }
input:focus-visible { outline: 2px solid var(--s1); outline-offset: 1px; }
button { padding: 0 20px; background: var(--s1); color: #fff; border: 0; border-radius: 8px;
  font: 600 14px var(--sans); cursor: pointer; }
button:hover { filter: brightness(1.08); }
button:focus-visible { outline: 2px solid var(--text-1); outline-offset: 2px; }
.message { margin-top: 12px; color: var(--critical); font-size: 13px; }
.note { margin-top: 16px; color: var(--text-3); font-size: 12px; }
code { font: 12px var(--mono); }
.note code, .empty code { padding: 1px 5px; border-radius: 4px; background: var(--surface-2);
  color: var(--text-2); }
.runs-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  margin: 32px 4px 10px; }
h2 { margin: 0; font-size: 12px; font-weight: 650; letter-spacing: .6px; text-transform: uppercase;
  color: var(--text-2); }
.usage { color: var(--text-3); font-size: 12px; font-variant-numeric: tabular-nums; }
ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px;
  grid-template-columns: minmax(0, 1fr); }
.run { padding: 12px 16px 13px; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 12px; }
.run:hover { border-color: var(--border-strong); }
.run-main { display: flex; align-items: baseline; gap: 10px;
  color: inherit; text-decoration: none; }
.run-title { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; font-size: 15px; font-weight: 650; }
.run-code { margin-left: auto; }
.state { flex: none; display: inline-flex; align-items: center; gap: 5px; align-self: center;
  padding: 0 8px; border-radius: 999px; font-size: 11px; font-weight: 650; letter-spacing: .4px;
  line-height: 18px; text-transform: uppercase; color: var(--text-3); background: var(--surface-2); }
.state::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.state.live { color: var(--live); background: color-mix(in srgb, var(--live) 13%, transparent); }
.state.live::before { animation: pulse 1.6s ease-in-out infinite; }
@keyframes pulse { 50% { opacity: .25; } }
@media (prefers-reduced-motion: reduce) { .state.live::before { animation: none; } }
.run-main:hover .run-title { text-decoration: underline; text-underline-offset: 3px; }
.run-code { flex: none; padding: 1px 8px; border-radius: 999px; color: var(--s1);
  background: color-mix(in srgb, var(--s1) 11%, transparent); font-weight: 600; letter-spacing: .5px; }
.run-meta { display: flex; align-items: baseline; gap: 12px; margin-top: 2px; color: var(--text-3);
  font-size: 12px; font-variant-numeric: tabular-nums; }
.run-meta > :first-child { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
.run-detail { margin-top: 3px; color: var(--text-3); font-size: 12px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.run-detail code { color: var(--text-2); }
.state.pinned::before { content: none; }
.state.bad { color: var(--critical); background: color-mix(in srgb, var(--critical) 12%, transparent); }
.failed { color: var(--critical); }
.run-actions, .confirm { flex: none; display: inline-flex; align-items: baseline; gap: 2px;
  margin: -2px -7px -2px 0; }
.run-actions { opacity: 0; transition: opacity .12s; }
.run:hover .run-actions, .run:focus-within .run-actions, .picking .run-actions,
.run.hot .run-actions { opacity: 1; }
.run.hot { border-color: var(--border-strong); }
.run.picked { border-color: var(--s1); box-shadow: 0 0 0 1px var(--s1); }
@media (hover: none) { .run-actions { opacity: 1; } }
.run button { padding: 2px 7px; border-radius: 6px; background: none; color: var(--text-3);
  font: 500 12px var(--sans); }
.run button:hover { background: var(--wash); color: var(--text-1); filter: none; }
.run button:focus-visible { outline: 2px solid var(--s1); outline-offset: 0; }
/* Show more sits over the end of the row's last line, which fades under it. */
.run button.expand { position: absolute; right: 1px; bottom: 9px; height: 26px;
  padding: 0 15px 0 36px; border-radius: 0; color: var(--text-2); font-weight: 600;
  background: linear-gradient(to right, transparent, var(--surface-1) 28px); }
.run button.expand:hover { color: var(--text-1); text-decoration: underline;
  background: linear-gradient(to right, transparent, var(--surface-1) 28px); }
.run button.expand[hidden] { display: none; }
.run.open button.expand { position: static; display: block; height: auto; margin: 8px 0 0 auto;
  padding: 2px 0; background: none; }
.run.asking button.expand, .run.renaming button.expand { display: none; }
.run button[data-do="delete"]:hover, .run button.danger { color: var(--critical); }
.run button.danger:hover { background: color-mix(in srgb, var(--critical) 12%, transparent);
  color: var(--critical); }
.confirm { color: var(--text-2); }
.confirm button:first-child { margin-left: 6px; }
.rename { margin: -3px -8px 2px; gap: 2px; align-items: center; }
.rename input { padding: 2px 7px; border-radius: 6px; font: 650 15px/1.45 var(--sans);
  letter-spacing: 0; text-align: left; text-transform: none; }
.rename button { flex: none; margin-left: 4px; }
input.key { font-size: 15px; letter-spacing: .1em; text-transform: none; }
.run.asking .run-actions, .run.renaming .run-actions, .run.renaming .run-main { display: none; }
.chips { display: flex; flex-wrap: nowrap; overflow: hidden; align-items: center; gap: 6px;
  margin-top: 10px; }
.chips > * { flex: none; }
/* Every row is one size: a line longer than the row is cut at its edge, and
   Show more opens the row to all of it. */
.run { position: relative; }
.run.open .chips { flex-wrap: wrap; }
.run.open .run-detail, .run.open .run-meta > :first-child { white-space: normal;
  overflow-wrap: anywhere; }

.chip { display: inline-flex; align-items: baseline; gap: 6px; max-width: 100%; padding: 2px 9px;
  border: 1px solid var(--border); border-radius: 7px; background: var(--surface-2);
  color: var(--text-1); font-size: 12px; text-decoration: none; white-space: nowrap; }
.chip:hover { border-color: var(--border-strong); background: var(--surface-3); }
.chip b { color: var(--text-3); font: 500 11px var(--mono); }
.chip span { color: var(--text-3); font-size: 10px; font-weight: 650; letter-spacing: .4px; }
.more { color: var(--text-3); font-size: 12px; }
.empty { padding: 28px 20px; border: 1px dashed var(--border-strong); border-radius: 12px;
  color: var(--text-2); text-align: center; }
.empty p + p { margin-top: 6px; color: var(--text-3); font-size: 13px; }
</style></head><body>
<header><a class="brand" href=")";
  page += root.empty() ? "." : root;
  page += R"(" title="All runs">intellect <span>viz</span></a><div class="source">remote</div></header>
)";
  return page;
}

// What a browser without the relay's key gets in place of any page. The form
// posts to login at the relay's root, which root leads to, and next is the
// page to open afterwards, relative to that root.
std::string login_page(std::string_view root, std::string_view next, std::string_view message) {
  std::string page = page_top(root);
  page += "<main class=\"alone\"><div class=\"card\">\n<h1>Enter the relay's key</h1>\n"
          "<p>This relay shows its runs to those who have its key.</p>\n<form action=\"";
  page += root;
  page += "login\" method=\"post\">\n<input type=\"hidden\" name=\"next\" value=\"" +
          html_escape(next) +
          "\">\n<input class=\"key\" type=\"password\" name=\"key\" aria-label=\"Key\" "
          "autocomplete=\"current-password\" required autofocus>\n<button>Log in</button>\n</form>\n";
  if (!message.empty())
    page += "<p class=\"message\">" + html_escape(message) + "</p>\n";
  // The part of the address after '#' never reaches the relay, so the page
  // adds it, and a link to one kernel still opens on it.
  page += "</div></main>\n<script>document.querySelector('[name=next]').value += location.hash;"
          "</script>\n</body></html>\n";
  return page;
}

// The relay's page: a box for a code and, when the relay lists them, every
// stored run.
std::string landing_page(Store &store, std::string_view message) {
  std::string page = page_top({});
  page += store.listed ? "<main>" : "<main class=\"alone\">";
  page += R"(<div class="card">
<h1>Open a run</h1>
<p>Enter the code the run printed to see its kernels and timeline.</p>
<form action="open" method="get">
<input name="code" placeholder="K7F2-29QX" aria-label="Code" maxlength="12" autocomplete="off" autocapitalize="characters" spellcheck="false" required>
<button>Open</button>
</form>
)";
  if (!message.empty())
    page += "<p class=\"message\">" + html_escape(message) + "</p>\n";
  const std::string kept = store.keep_days ? plural(store.keep_days, "day") : "";
  if (!store.listed) {
    page += "<p class=\"note\">Runs with <code>--viz</code> upload here when <code>VIZ_RELAY</code> "
            "names this relay." +
            (kept.empty() ? "" : " A run stays " + kept + ".") +
            "</p>\n</div></main></body></html>\n";
    return page;
  }
  page += "</div>\n<section id=\"runs\">\n";
  std::vector<Run> runs = store.list();
  std::uint64_t bytes = 0;
  for (const Run &run : runs)
    bytes += run.bytes();
  page += "<div class=\"runs-head\"><h2>Runs</h2><span class=\"usage\">";
  if (!runs.empty())
    page += plural(runs.size(), "run") + " &middot; " + size_text(bytes) + " of " +
            size_text(store.max_bytes) + (kept.empty() ? "" : " &middot; kept " + kept);
  page += "</span></div>\n";
  if (runs.empty()) {
    page += "<div class=\"empty\"><p>No runs yet.</p><p>On the machine that runs intellect, set "
            "<code id=\"relay\">VIZ_RELAY</code><span id=\"relay-rest\"> to this relay's "
            "address</span> and run with <code>--viz</code>.</p></div>\n";
  } else {
    auto now = std::chrono::steady_clock::now();
    const long long clock = unix_now();
    page += "<ul>\n";
    for (const Run &run : runs)
      page += run_row(run, now, clock, store.quiet);
    page += "</ul>\n";
  }
  // The list is fetched again rather than the page reloaded, which would
  // clear a code being typed. A row being renamed or asked about holds the
  // list still, and the keyboard's place survives a new list. Every request
  // is relative, so the page works behind a path prefix. X-Viz-Action is
  // what a form on another site cannot send.
  page += R"(</section></main>
<script>
const relay = document.getElementById('relay');
if (relay && location.protocol === 'http:') {
  relay.textContent = 'VIZ_RELAY=' + location.origin;
  document.getElementById('relay-rest').remove();
}
const held = () => document.querySelector('.run.renaming, .run.asking');
const controls = 'a, button';
// Each row as the relay sent it, by code, before this script changes it. A
// refresh puts in only the rows the relay now sends differently: a row drawn
// again under the pointer would show its controls fading in for no reason.
const sent = new Map();
const rowsOf = root => [...root.querySelectorAll('.run')];
for (const row of rowsOf(document)) sent.set(row.dataset.code, row.outerHTML);
async function refresh() {
  if (held()) return;
  try {
    const response = await fetch('.', { cache: 'no-store' });
    if (!response.ok) return;
    const fresh = new DOMParser().parseFromString(await response.text(), 'text/html').getElementById('runs');
    if (!fresh || held()) return;
    const focused = document.activeElement.closest('#runs .run');
    const place = focused ? [...focused.querySelectorAll(controls)].indexOf(document.activeElement) : -1;
    const shown = document.getElementById('runs'), list = shown.querySelector('ul'), next = fresh.querySelector('ul');
    // What the relay sends now, read before a row is changed here.
    const now = new Map(rowsOf(fresh).map(row => [row.dataset.code, row.outerHTML]));
    if (!list || !next) {
      // To or from "No runs yet."
      shown.replaceWith(fresh);
    } else {
      const usage = shown.querySelector('.usage'), said = fresh.querySelector('.usage');
      if (usage.textContent !== said.textContent) usage.textContent = said.textContent;
      const old = new Map(rowsOf(list).map(row => [row.dataset.code, row]));
      const rows = rowsOf(next).map(row => {
        const kept = old.get(row.dataset.code);
        if (kept && sent.get(row.dataset.code) === now.get(row.dataset.code)) return kept;
        // A new row under the pointer starts as the old one was: controls shown.
        if (kept && kept.matches(':hover')) {
          row.classList.add('hot');
          row.addEventListener('mouseleave', () => row.classList.remove('hot'), { once: true });
        }
        return row;
      });
      const before = rowsOf(list);
      if (rows.length !== before.length || before.some((row, i) => row.dataset.code !== rows[i].dataset.code))
        list.replaceChildren(...rows); // a run came, went or moved
      else
        before.forEach((row, i) => { if (row !== rows[i]) row.replaceWith(rows[i]); });
    }
    sent.clear();
    for (const [code, text] of now) sent.set(code, text);
    mark();
    fit();
    if (!focused || document.activeElement.closest('#runs .run')) return;
    const row = rowsOf(document.getElementById('runs')).find(run => run.dataset.code === focused.dataset.code);
    if (row) (row.querySelectorAll(controls)[place] || row.querySelector(controls)).focus();
  } catch {}
}
setInterval(refresh, 5000);

// Rows are one size. Where a row's command line, counts or kernels are
// longer than the row, Show more opens that row, and it stays open as the
// list is drawn again.
const opened = new Set();
function fit() {
  for (const row of document.querySelectorAll('#runs .run')) {
    const open = opened.has(row.dataset.code), button = row.querySelector('.expand');
    row.classList.toggle('open', open);
    const cut = [...row.querySelectorAll('.run-meta > :first-child, .run-detail, .chips')].some(line => line.scrollWidth > line.clientWidth + 1);
    button.hidden = !open && !cut;
    button.textContent = open ? 'Show less' : 'Show more';
    button.setAttribute('aria-expanded', open);
  }
}
fit();
addEventListener('resize', fit);

// Comparing takes two runs. The first one picked waits, outlined, until a
// second is: that one opens as the run compared, against the first.
let picked = '';
function mark() {
  document.body.classList.toggle('picking', picked !== '');
  for (const row of document.querySelectorAll('#runs .run')) {
    const on = row.dataset.code === picked;
    row.classList.toggle('picked', on);
    row.querySelector('[data-do=compare]').textContent = on ? 'Cancel compare' : picked ? 'Compare with it' : 'Compare';
  }
}

// Does one thing to a row's run; says why in the row if the relay refuses.
async function act(row, action, body) {
  let failure = '';
  try {
    const response = await fetch('runs/' + row.dataset.code + '/' + action,
                                 { method: 'POST', headers: { 'X-Viz-Action': '1' }, body });
    if (!response.ok) failure = (await response.text()).trim() || 'The relay answered ' + response.status + '.';
  } catch {
    failure = 'The relay did not answer.';
  }
  if (failure) {
    const note = row.querySelector('.run-meta > :first-child');
    note.textContent = failure;
    note.className = 'failed';
  }
  return !failure;
}
function close(row, editor, focus) {
  editor.remove();
  row.classList.remove('renaming', 'asking');
  row.querySelector(focus).focus();
}
function rename(row) {
  const form = document.createElement('form');
  form.className = 'rename';
  form.innerHTML = '<input aria-label="Name" maxlength="80" autocomplete="off" spellcheck="false">' +
                   '<button>Save</button><button type="button">Cancel</button>';
  const input = form.firstChild;
  input.value = row.dataset.name;
  input.placeholder = row.dataset.name ? 'No name' : row.querySelector('.run-title').textContent;
  const done = () => close(row, form, '[data-do=rename]');
  form.lastChild.onclick = done;
  form.onkeydown = event => { if (event.key === 'Escape') done(); };
  form.onsubmit = async event => {
    event.preventDefault();
    const saved = await act(row, 'name', input.value);
    done();
    if (saved) refresh();
  };
  row.classList.add('renaming');
  row.prepend(form);
  input.select();
}
function ask(row) {
  const question = document.createElement('span');
  question.className = 'confirm';
  question.innerHTML = 'Delete this run?<button type="button" class="danger">Delete</button>' +
                       '<button type="button">Cancel</button>';
  const done = () => close(row, question, '[data-do=delete]');
  question.lastChild.onclick = done;
  question.onkeydown = event => { if (event.key === 'Escape') done(); };
  question.querySelector('.danger').onclick = async () => {
    const next = row.nextElementSibling || row.previousElementSibling;
    const deleted = await act(row, 'delete');
    done();
    if (!deleted) return;
    if (next) next.querySelector(controls).focus();
    refresh();
  };
  row.classList.add('asking');
  row.querySelector('.run-meta').append(question);
  question.lastChild.focus();
}
document.addEventListener('click', async event => {
  const button = event.target.closest('#runs button[data-do]');
  if (!button) return;
  const row = button.closest('.run'), what = button.dataset.do;
  if (what === 'more') {
    if (!opened.delete(row.dataset.code)) opened.add(row.dataset.code);
    fit();
  } else if (what === 'compare') {
    if (picked && picked !== row.dataset.code) location.href = 'compare?a=' + row.dataset.code + '&b=' + picked;
    else picked = picked ? '' : row.dataset.code;
    mark();
  } else if (what === 'rename') rename(row);
  else if (what === 'delete') ask(row);
  else if (await act(row, what)) refresh();
});
</script>
</body></html>
)";
  return page;
}

// The query value of key, with '+' and %XX decoded.
std::string query_value(std::string_view query, std::string_view key) {
  while (!query.empty()) {
    std::string_view pair = query.substr(0, query.find('&'));
    query.remove_prefix(std::min(query.size(), pair.size() + 1));
    if (pair.substr(0, pair.find('=')) != key || pair.find('=') == std::string_view::npos)
      continue;
    std::string value;
    std::string_view raw = pair.substr(key.size() + 1);
    for (size_t i = 0; i < raw.size(); i++) {
      if (raw[i] == '+')
        value += ' ';
      else if (raw[i] == '%' && i + 2 < raw.size() &&
               std::isxdigit(static_cast<unsigned char>(raw[i + 1])) &&
               std::isxdigit(static_cast<unsigned char>(raw[i + 2]))) {
        value += static_cast<char>(std::stoi(std::string(raw.substr(i + 1, 2)), nullptr, 16));
        i += 2;
      } else
        value += raw[i];
    }
    return value;
  }
  return {};
}

// The length a POST states for its body, if it states one.
std::optional<size_t> body_length(const Request &request) {
  std::string length = header(request, "Content-Length");
  if (length.empty() || length.find_first_not_of("0123456789") != std::string::npos ||
      length.size() > 15)
    return std::nullopt;
  return static_cast<size_t>(std::stoull(length));
}

// Answers a POST whose body is not wanted, then reads the body off the
// socket: closing with it unread would reset the connection before the
// sender reads why.
void refuse(socket_t client, const Request &request, std::string_view status,
            std::string_view why) {
  respond(client, status, "text/plain", why, false);
  size_t size = body_length(request).value_or(0);
  size_t left = size - std::min(size, request.data.size() - request.body_at);
  char buffer[65536];
  int got;
  while (left > 0 && (got = static_cast<int>(recv(client, buffer, sizeof buffer, 0))) > 0)
    left -= std::min(left, static_cast<size_t>(got));
}

// Reads a POST's body of at most max_bytes into body. Answers the sender and
// returns false when it has no length or is too large, which too_large says.
bool read_body(socket_t client, const Request &request, std::uint64_t max_bytes,
               std::string_view too_large, std::string &body) {
  std::optional<size_t> length = body_length(request);
  if (!length) {
    respond(client, "411 Length Required", "text/plain", "Content-Length required\n", false);
    return false;
  }
  size_t size = *length;
  char buffer[65536];
  if (size > max_bytes) {
    refuse(client, request, "413 Content Too Large", too_large);
    return false;
  }
  body = request.data.substr(request.body_at);
  while (body.size() < size) {
    int got = static_cast<int>(recv(client, buffer, sizeof buffer, 0));
    if (got <= 0)
      return false;
    body.append(buffer, static_cast<size_t>(got));
  }
  body.resize(size);
  return true;
}

// Outside its strings, JSON has no '<', and inside them < reads the
// same, so an upload cannot close the viewer's script element.
std::string escaped_chunk(const std::string &json) {
  std::string safe;
  safe.reserve(json.size());
  for (char c : json)
    if (c == '<')
      safe += "\\u003c";
    else
      safe += c;
  return safe;
}

// Why a run that needs more room than the relay can free is refused.
std::string_view no_room(Appended result) {
  return result == Appended::Pinned
             ? "pinned runs leave no room for this one (--max-mb); unpin or delete a run on the "
               "relay's page\n"
             : "the run is larger than this relay keeps (--max-mb)\n";
}

// The relay's key, and the cookie of a browser that logged in with it. The
// cookie is a hash of the key, so the relay keeps no list of sessions: a
// restart ends none, and a new key ends them all.
struct Access {
  std::string key; // empty for a relay open to anyone who can reach it
  std::string session;
  explicit Access(std::string secret)
      : key(std::move(secret)),
        session(key.empty() ? "" : sha256::text("intellect relay session\n" + key)) {}
};

// Whether a is b, in a time that does not tell how much of it is right. The
// hashes hide the lengths too.
bool same_secret(std::string_view a, std::string_view b) {
  const std::string left = sha256::text(a), right = sha256::text(b);
  unsigned char differ = 0;
  for (size_t i = 0; i < left.size(); i++)
    differ |= static_cast<unsigned char>(left[i] ^ right[i]);
  return differ == 0;
}

std::string cookie_value(const Request &request, std::string_view name) {
  const std::string cookies = header(request, "Cookie");
  std::string_view rest = cookies;
  while (!rest.empty()) {
    std::string_view pair = rest.substr(0, rest.find(';'));
    rest.remove_prefix(std::min(rest.size(), pair.size() + 1));
    pair.remove_prefix(std::min(pair.size(), pair.find_first_not_of(' ')));
    if (pair.size() > name.size() && pair.starts_with(name) && pair[name.size()] == '=')
      return std::string(pair.substr(name.size() + 1));
  }
  return {};
}

// Where a login goes on to: next if it is a page of this relay, relative to
// the relay's root, and otherwise the list. Not anything that could name
// another site or start a header of its own.
std::string local_target(const std::string &next) {
  bool local = !next.empty() && next.front() != '/' && next.find("//") == std::string::npos &&
               next.find("..") == std::string::npos && next.find(':') == std::string::npos &&
               next.find('\\') == std::string::npos;
  for (unsigned char c : next)
    local = local && c > 0x20 && c < 0x7F;
  return local ? next : ".";
}

// A guess at the key costs a second, and the relay's log shows it.
void wrong_key(const std::string &peer) {
  std::cerr << "relay: wrong key from " << peer << std::endl;
  std::this_thread::sleep_for(std::chrono::seconds(1));
}

// For a relay with a key: whether the request may go on. A program's upload
// carries the key itself; a browser carries the cookie that logging in with
// the key set. Everything else is answered here: the login, and a request
// with neither, which gets the login page if it asked for a page.
bool admit(socket_t client, const Request &request, const Access &access, bool upload,
           const std::string &peer) {
  const bool head = request.method == "HEAD";
  const std::string html = "text/html; charset=utf-8";
  if (upload) {
    const std::string key = header(request, "X-Viz-Key");
    if (same_secret(key, access.key))
      return true;
    if (!key.empty())
      wrong_key(peer);
    refuse(client, request, "401 Unauthorized",
           key.empty() ? "this relay needs its key; set VIZ_RELAY_KEY where the program runs\n"
                       : "VIZ_RELAY_KEY is not this relay's key\n");
    return false;
  }
  if (request.path == "/login" && request.method == "POST") {
    std::string form;
    if (!read_body(client, request, 4096, "a login is a key and where to go next\n", form))
      return false;
    const std::string next = query_value(form, "next");
    if (!same_secret(query_value(form, "key"), access.key)) {
      wrong_key(peer);
      respond(client, "401 Unauthorized", html,
              login_page({}, next, "That is not this relay's key."), false);
      return false;
    }
    // Secure when a proxy says the browser came over HTTPS, so the cookie is
    // never sent to this relay in the clear afterwards.
    respond(client, "303 See Other", "text/plain", "", false,
            "Location: " + local_target(next) + "\r\nSet-Cookie: viz_session=" + access.session +
                "; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict" +
                (header(request, "X-Forwarded-Proto") == "https" ? "; Secure" : "") + "\r\n");
    return false;
  }
  if (same_secret(cookie_value(request, "viz_session"), access.session))
    return true;
  if (request.method != "GET" && !head) {
    refuse(client, request, "401 Unauthorized", "log in on the relay's page first\n");
    return false;
  }
  // The login form posts to the relay's root, which is as many levels up as
  // this path is deep, and comes back to this path.
  std::string root;
  for (size_t i = 1; i < request.path.size(); i++)
    if (request.path[i] == '/')
      root += "../";
  std::string next = request.path.substr(1);
  if (!request.query.empty())
    next += "?" + request.query;
  respond(client, request.path == "/login" ? "200 OK" : "401 Unauthorized", html,
          login_page(root, request.path == "/login" ? "" : next, {}), head);
  return false;
}

void handle_relay(socket_t client, Store &store, const Access &access, const std::string &peer) {
  set_timeout(client, 60);
  Request request;
  if (!read_head(client, request))
    return;
  bool head = request.method == "HEAD";
  const std::string html = "text/html; charset=utf-8";
  constexpr std::string_view traces = "/traces", managed = "/runs/";
  const bool upload = request.method == "POST" && request.path.starts_with(traces) &&
                      (request.path.size() == traces.size() || request.path[traces.size()] == '/');
  if (!access.key.empty() && !admit(client, request, access, upload, peer))
    return;
  if (request.method == "POST" && request.path == traces) {
    std::string json;
    if (!read_body(client, request, store.max_bytes, no_room(Appended::TooLarge), json))
      return;
    Run run;
    run.done = header(request, "X-Viz-Live") != "1";
    run.peer = peer;
    run.said = header(request, "X-Viz-Summary");
    run.summary = parse_summary(run.said);
    if (Appended result = store.add(run, escaped_chunk(json)); result != Appended::Ok) {
      respond(client, "413 Content Too Large", "text/plain", no_room(result), false);
      return;
    }
    std::cerr << "relay: " << (run.done ? "stored " : "live ") << run.code << " ("
              << (json.size() + 1023) / 1024 << " KiB) from " << peer << std::endl;
    respond(client, "201 Created", "text/plain",
            run.code + (run.done ? "" : " " + run.token) + "\n", false);
  } else if (upload) {
    std::string json;
    if (!read_body(client, request, store.max_bytes, no_room(Appended::TooLarge), json))
      return;
    std::string code = canonical_code(request.path.substr(traces.size() + 1));
    std::string number = header(request, "X-Viz-Seq");
    bool numbered = !number.empty() && number.size() <= 15 &&
                    number.find_first_not_of("0123456789") == std::string::npos;
    if (!json.empty() && !numbered) {
      respond(client, "400 Bad Request", "text/plain", "a chunk needs X-Viz-Seq\n", false);
      return;
    }
    bool done = header(request, "X-Viz-Done") == "1";
    std::string chunk = escaped_chunk(json);
    Appended result =
        store.append(code, header(request, "X-Viz-Token"), numbered ? std::stoull(number) : 0,
                     json.empty() ? nullptr : &chunk, header(request, "X-Viz-Summary"), done,
                     header(request, "X-Viz-Checkpoint") == "1");
    switch (result) {
    case Appended::Ok:
      if (done)
        std::cerr << "relay: finished " << code << std::endl;
      respond(client, "200 OK", "text/plain", "ok\n", false);
      break;
    case Appended::Unknown:
      respond(client, "404 Not Found", "text/plain", "the relay no longer has this run\n", false);
      break;
    case Appended::Forbidden:
      respond(client, "403 Forbidden", "text/plain", "wrong token for this run\n", false);
      break;
    case Appended::Finished:
      respond(client, "409 Conflict", "text/plain", "this run has ended\n", false);
      break;
    case Appended::OutOfOrder:
      respond(client, "409 Conflict", "text/plain", "a chunk before this one is missing\n", false);
      break;
    case Appended::TooLarge:
    case Appended::Pinned:
      respond(client, "413 Content Too Large", "text/plain", no_room(result), false);
      break;
    }
  } else if (request.method == "POST" && request.path.starts_with(managed)) {
    // /runs/CODE/pin, unpin, delete or name: what the relay's page does to a
    // run. Its script sends X-Viz-Action; a form on another site cannot, and
    // a script there would have to ask first, with a request this server
    // refuses.
    std::string name;
    if (!read_body(client, request, 4096, "a name is at most 80 bytes\n", name))
      return;
    std::string_view rest = std::string_view(request.path).substr(managed.size());
    size_t slash = rest.find('/');
    std::string code = canonical_code(rest.substr(0, slash));
    std::string_view action = slash == std::string_view::npos ? "" : rest.substr(slash + 1);
    bool known = action == "pin" || action == "unpin" || action == "delete" || action == "name";
    if (!store.listed)
      respond(client, "403 Forbidden", "text/plain", "a private relay's runs are not managed\n",
              false);
    else if (header(request, "X-Viz-Action") != "1")
      respond(client, "403 Forbidden", "text/plain", "X-Viz-Action: 1 is required\n", false);
    else if (!known || code.empty() || !store.manage(code, action, clean_name(std::move(name))))
      respond(client, "404 Not Found", "text/plain", "the relay has no such run\n", false);
    else {
      std::cerr << "relay: " << action << " " << code << " from " << peer << std::endl;
      respond(client, "200 OK", "text/plain", "ok\n", false);
    }
  } else if (request.method != "GET" && !head) {
    respond(client, "405 Method Not Allowed", "text/plain", "GET, HEAD or POST /traces\n", head);
  } else if (request.path == "/" || request.path == "/index.html") {
    respond(client, "200 OK", html, landing_page(store, {}), head);
  } else if (request.path == "/compare") {
    // The viewer of run a, which then asks for run b's chunks to compare.
    std::string a = canonical_code(query_value(request.query, "a"));
    std::string b = canonical_code(query_value(request.query, "b"));
    std::string json, unused;
    if (!a.empty() && !b.empty() && store.chunks_json(a, 0, json) &&
        store.chunks_json(b, std::numeric_limits<size_t>::max(), unused))
      respond(client, "200 OK", html, page_of(json, "remote"), head);
    else
      respond(client, "404 Not Found", html,
              landing_page(store, "Comparing takes two runs this relay has."), head);
  } else if (request.path == "/open") {
    std::string typed = query_value(request.query, "code");
    std::string code = canonical_code(typed);
    if (code.empty())
      respond(client, "404 Not Found", html,
              landing_page(store, "\"" + typed + "\" is not a code; codes look like K7F2-29QX."),
              head);
    else
      respond(client, "303 See Other", "text/plain", "", head, "Location: " + code + "\r\n");
  } else {
    // /CODE is the viewer; /CODE/chunks?from=N is what a viewer of a live
    // run asks for, to add the chunks it does not have yet.
    std::string_view rest = std::string_view(request.path).substr(1);
    size_t slash = rest.find('/');
    std::string code = canonical_code(rest.substr(0, slash));
    std::string_view part = slash == std::string_view::npos ? "" : rest.substr(slash + 1);
    std::string from = query_value(request.query, "from");
    bool valid_from = part == "chunks" && !from.empty() && from.size() <= 15 &&
                      from.find_first_not_of("0123456789") == std::string::npos;
    std::string json;
    bool found = !code.empty() && (slash == std::string_view::npos || part == "chunks") &&
                 store.chunks_json(code, valid_from ? static_cast<size_t>(std::stoull(from)) : 0,
                                   json);
    if (found && part == "chunks") {
      respond(client, "200 OK", "application/json", json, head);
    } else if (found) {
      respond(client, "200 OK", html, page_of(json, "remote"), head);
    } else if (code.empty() || slash != std::string_view::npos) {
      respond(client, "404 Not Found", "text/plain", "not found\n", head);
    } else {
      respond(client, "404 Not Found", html,
              landing_page(store, "No trace has code " + code + ". A run stays " +
                                      (store.keep_days
                                           ? plural(store.keep_days, "day") + " after its last chunk, or"
                                           : std::string()) +
                                      " until it is deleted or newer ones need the space."),
              head);
    }
  }
}

// The non-loopback IPv4 addresses of this machine, which other machines may
// reach a server on 0.0.0.0 by.
std::vector<std::string> interface_addresses() {
  std::vector<std::string> out;
  auto add = [&out](in_addr address) {
    char text[INET_ADDRSTRLEN];
    if (!inet_ntop(AF_INET, &address, text, sizeof text))
      return;
    std::string name = text;
    if (!name.starts_with("127.") && std::find(out.begin(), out.end(), name) == out.end())
      out.push_back(name);
  };
#ifdef _WIN32
  char host[256];
  addrinfo hints{}, *list = nullptr;
  hints.ai_family = AF_INET;
  if (gethostname(host, sizeof host) == 0 && getaddrinfo(host, nullptr, &hints, &list) == 0) {
    for (addrinfo *a = list; a; a = a->ai_next)
      add(reinterpret_cast<sockaddr_in *>(a->ai_addr)->sin_addr);
    freeaddrinfo(list);
  }
#else
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) == 0) {
    for (ifaddrs *a = list; a; a = a->ifa_next)
      if (a->ifa_addr && a->ifa_addr->sa_family == AF_INET)
        add(reinterpret_cast<sockaddr_in *>(a->ifa_addr)->sin_addr);
    freeifaddrs(list);
  }
#endif
  return out;
}

// ---- The client ----

// Connects to host:port within seconds, trying each address it resolves to.
socket_t connect_to(const std::string &host, const std::string &port, int seconds) {
  addrinfo hints{}, *list = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  if (int rc = getaddrinfo(host.c_str(), port.c_str(), &hints, &list); rc != 0)
    throw std::runtime_error("viz: cannot resolve relay host '" + host + "'");
  socket_t connected{};
  bool ok = false;
  for (addrinfo *a = list; a && !ok; a = a->ai_next) {
    socket_t s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (!valid(s))
      continue;
    set_blocking(s, false);
    bool done = connect(s, a->ai_addr, static_cast<int>(a->ai_addrlen)) == 0;
    if (!done && connect_pending()) {
      fd_set writable;
      FD_ZERO(&writable);
      FD_SET(s, &writable);
      timeval timeout{seconds, 0};
      if (select(static_cast<int>(s) + 1, nullptr, &writable, nullptr, &timeout) == 1) {
        int error = 0;
        socklen_t size = sizeof error;
        getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char *>(&error), &size);
        done = error == 0;
      }
    }
    if (done) {
      set_blocking(s, true);
      connected = s;
      ok = true;
    } else {
      close_socket(s);
    }
  }
  freeaddrinfo(list);
  if (!ok)
    throw std::runtime_error("viz: cannot connect to the relay at " + host + ":" + port);
  return connected;
}

} // namespace

void serve_http(const std::string &page, const std::string &json, int port,
                bool open_browser, const std::string &what) {
  start_sockets();
  Listener server;
  int bound = listen_on(server.socket, "127.0.0.1", port, 20);
  std::string url = "http://127.0.0.1:" + std::to_string(bound) + "/";
  std::cerr << "viz: serving " << what << " at " << url << " (Ctrl+C to stop)"
            << std::endl;
  if (open_browser)
    open_url(url);
  for (;;) {
    socket_t client = accept(server.socket, nullptr, nullptr);
    if (!valid(client))
      continue;
    handle(client, page, json);
    close_socket(client);
  }
}

void serve_relay(const RelayOptions &options) {
  start_sockets();
  // Listen before touching the directory: a second relay started by mistake
  // on the same port stops here.
  Listener server;
  const std::string &host = options.host;
  int bound = listen_on(server.socket, host, options.port, 1);
  auto store = std::make_shared<Store>();
  store->root = options.directory;
  store->max_bytes = options.max_bytes;
  store->keep_days = options.keep_days;
  store->listed = options.listed;
  store->quiet = std::chrono::seconds(options.stop_after);
  store->notify = options.notify;
  if (!options.notify.empty() && !options.notify.starts_with("http://") &&
      !options.notify.starts_with("https://"))
    throw std::runtime_error("relay: --notify takes an http:// or https:// URL");
  store->load();
  auto access = std::make_shared<const Access>(options.key);
  std::cerr << "relay: listening on " << host << ":" << bound << " (Ctrl+C to stop)\n"
            << "relay: " << plural(store->runs.size(), "run") << " in " << store->root.string()
            << "; a run stays "
            << (options.keep_days ? plural(options.keep_days, "day") + " after its last chunk"
                                  : "until it is deleted")
            << ", " << (options.max_bytes >> 20) << " MiB in all\n";
  std::vector<std::string> hosts =
      host == "0.0.0.0" ? interface_addresses() : std::vector<std::string>{host};
  std::cerr << "relay: on the machines that run intellect, set VIZ_RELAY to";
  for (size_t i = 0; i < hosts.size(); i++)
    std::cerr << (i ? " or " : " ") << "http://" << hosts[i] << ":" << bound;
  if (hosts.empty())
    std::cerr << " http://<this machine's address>:" << bound;
  std::cerr << (access->key.empty()
                    ? "\nrelay: open to anyone who can reach it; --key-file or "
                      "INTELLECT_RELAY_KEY sets a key to ask for"
                    : "\nrelay: asks for its key: set VIZ_RELAY_KEY to it where programs run, "
                      "and log in with it in a browser\nrelay: this is plain HTTP, where the "
                      "key can be read on the network; across the internet, put the relay "
                      "behind HTTPS (docs/viz.md)")
            << (options.listed ? "\nrelay: its page lists every run, and renames, pins and "
                                 "deletes them; --private asks for a code instead"
                               : "\nrelay: private; a run opens only by its code or link")
            << std::endl;
  if (!options.notify.empty()) {
    std::cerr << "relay: tells " << options.notify
              << " when a run finishes, stops without finishing, or has a value that is not finite"
              << std::endl;
    // One thread sends the notices, so a slow listener holds up no request,
    // and looks each second for runs that went quiet.
    std::thread([store] {
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        for (const Notice &notice : store->take_notices())
          post_notice(store->notify, notice);
      }
    }).detach();
  }
  auto active = std::make_shared<std::atomic<int>>(0);
  for (;;) {
    sockaddr_storage address{};
    socklen_t size = sizeof address;
    socket_t client = accept(server.socket, reinterpret_cast<sockaddr *>(&address), &size);
    if (!valid(client))
      continue;
    char text[INET6_ADDRSTRLEN] = "?";
    if (address.ss_family == AF_INET)
      inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in *>(&address)->sin_addr, text, sizeof text);
    else if (address.ss_family == AF_INET6)
      inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6 *>(&address)->sin6_addr, text, sizeof text);
    if (++*active > relay_connections) {
      --*active;
      respond(client, "503 Service Unavailable", "text/plain", "busy; try again\n", false);
      close_socket(client);
      continue;
    }
    std::thread([client, store, access, active, peer = std::string(text)] {
      try {
        handle_relay(client, *store, *access, peer);
      } catch (const std::exception &e) {
        // Storage failed before an answer was sent, as when the disk is full.
        std::cerr << "relay: " << e.what() << std::endl;
        respond(client, "500 Internal Server Error", "text/plain", std::string(e.what()) + "\n",
                false);
      }
      close_socket(client);
      --*active;
    }).detach();
  }
}

namespace {

struct Answer {
  int status = 0;
  std::string text; // the first line of the body
};

// A new directory only this user can read, for one request's files.
fs::path private_directory() {
#ifdef _WIN32
  std::random_device random;
  for (int tries = 0; tries < 16; tries++) {
    char name[40];
    std::snprintf(name, sizeof name, "intellect-relay-%08x%08x", static_cast<unsigned>(random()),
                  static_cast<unsigned>(random()));
    // The user's own temporary folder; a name already there is not ours.
    std::error_code failed;
    if (fs::path made = fs::temp_directory_path() / name; fs::create_directory(made, failed))
      return made;
  }
#else
  std::string pattern = (fs::temp_directory_path() / "intellect-relay-XXXXXX").string();
  if (mkdtemp(pattern.data()))
    return pattern;
#endif
  throw std::runtime_error("viz: cannot create a temporary directory for curl");
}

// text as a quoted value in a curl config file.
std::string curl_quote(std::string_view text) {
  std::string out = "\"";
  for (char c : text) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out + '"';
}

// Runs `curl --config file` without a shell and waits for it; what it did is
// in the files the config names. RelayRefused if there is no curl to run.
void run_curl(const fs::path &config) {
#ifdef _WIN32
  // _wspawnvp joins its arguments unquoted, and the path may hold spaces.
  const std::wstring quoted = L"\"" + config.wstring() + L"\"";
  const wchar_t *const arguments[] = {L"curl", L"--disable", L"--config", quoted.c_str(), nullptr};
  const bool missing = _wspawnvp(_P_WAIT, L"curl", arguments) == -1 && errno == ENOENT;
#else
  std::string program = "curl", disable = "--disable", option = "--config", file = config.string();
  char *const arguments[] = {program.data(), disable.data(), option.data(), file.data(), nullptr};
  pid_t child = 0;
  int status = 0;
  const int failed = posix_spawnp(&child, "curl", nullptr, nullptr, arguments, environ);
  // A host that ignores SIGCHLD leaves no status to read once curl is done.
  while (failed == 0 && waitpid(child, &status, 0) < 0 && errno == EINTR) {
  }
  const bool missing = failed == ENOENT || (WIFEXITED(status) && WEXITSTATUS(status) == 127);
#endif
  if (missing)
    throw RelayRefused("viz: an https:// VIZ_RELAY is sent with the curl command, which was not "
                       "found; install curl or use an http:// relay");
}

// relay_post for an https:// URL, through the curl command so that no TLS
// library is linked. The headers hold the relay's key and the run's token,
// so they and the body go to curl in files only this user can read, not on
// its command line. curl's environment applies, such as CURL_CA_BUNDLE and
// https_proxy; --disable keeps ~/.curlrc from changing what the files hold.
Answer curl_post(const std::string &url, const std::string &suffix, std::string_view headers,
                 const std::string &body, std::string_view type) {
  struct Scratch {
    fs::path directory = private_directory();
    ~Scratch() {
      std::error_code ignored;
      fs::remove_all(directory, ignored);
    }
  } scratch;
  const fs::path dir = scratch.directory;
  std::string config = "silent\nshow-error\nconnect-timeout = 10\nmax-time = 130\nurl = " +
                       curl_quote(url + suffix) + "\ndata-binary = " + curl_quote("@" + (dir / "body").string()) +
                       "\noutput = " + curl_quote((dir / "answer").string()) +
                       "\ndump-header = " + curl_quote((dir / "head").string()) +
                       "\nstderr = " + curl_quote((dir / "error").string()) +
                       // curl would wait a second for a 100 Continue that the relay never sends.
                       "\nheader = " + curl_quote("Content-Type: " + std::string(type)) +
                       "\nheader = \"Expect:\"\n";
  while (!headers.empty()) {
    config += "header = " + curl_quote(headers.substr(0, headers.find("\r\n"))) + "\n";
    headers.remove_prefix(std::min(headers.size(), headers.find("\r\n") + 2));
  }
  {
    std::ofstream(dir / "body", std::ios::binary) << body;
    std::ofstream file(dir / "config", std::ios::binary);
    file << config;
    file.close();
    if (!file)
      throw std::runtime_error("viz: cannot write curl's files in " + dir.string());
  }
  run_curl(dir / "config");

  auto lines = [&dir](const char *name) {
    std::vector<std::string> out;
    std::ifstream file(dir / name, std::ios::binary);
    for (std::string line; std::getline(file, line);) {
      if (line.ends_with('\r'))
        line.pop_back();
      out.push_back(std::move(line));
    }
    return out;
  };
  Answer answer;
  // The last status line: a proxy's own answer may come before the relay's.
  for (const std::string &line : lines("head"))
    if (line.starts_with("HTTP/") && line.find(' ') != std::string::npos)
      answer.status = std::atoi(line.c_str() + line.find(' ') + 1);
  if (answer.status == 0) {
    std::vector<std::string> said = lines("error");
    throw std::runtime_error("viz: the relay at " + url + " did not answer" +
                             (said.empty() ? "" : ": " + said.front()));
  }
  if (std::vector<std::string> text = lines("answer"); !text.empty())
    answer.text = text.front();
  return answer;
}

// POSTs body, of the given content type, to url (http://host[:port][/path],
// or https://) plus suffix. Throws std::runtime_error when nothing can be
// reached there or it does not answer; what it answers is the caller's to
// judge.
Answer http_post(std::string url, const std::string &suffix, const std::string &headers,
                 const std::string &body, std::string_view type) {
  if (url.starts_with("https://")) {
    while (url.ends_with('/'))
      url.pop_back();
    return curl_post(url, suffix, headers, body, type);
  }
  constexpr std::string_view scheme = "http://";
  if (!url.starts_with(scheme))
    throw RelayRefused("viz: VIZ_RELAY must be an http:// or https:// URL, not '" + url + "'");
  std::string rest = url.substr(scheme.size());
  std::string authority = rest.substr(0, rest.find('/'));
  std::string path = rest.substr(authority.size());
  while (!path.empty() && path.back() == '/')
    path.pop_back();
  std::string host = authority, port = "80";
  size_t bracket = authority.rfind(']');
  size_t colon = authority.rfind(':');
  if (colon != std::string::npos && (bracket == std::string::npos || colon > bracket)) {
    host = authority.substr(0, colon);
    port = authority.substr(colon + 1);
  }
  if (host.size() > 1 && host.front() == '[' && host.back() == ']')
    host = host.substr(1, host.size() - 2);
  if (host.empty())
    throw RelayRefused("viz: VIZ_RELAY has no host: '" + url + "'");

  start_sockets();
  socket_t s = connect_to(host, port, 10);
  set_timeout(s, 120);
  std::string request = "POST " + path + suffix + " HTTP/1.0\r\nHost: " + authority +
                        "\r\nContent-Type: " + std::string(type) + "\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\nConnection: close\r\n" + headers +
                        "\r\n";
  bool sent = send_all(s, request) && send_all(s, body);
  std::string response;
  char buffer[4096];
  int got;
  while (response.size() < 65536 &&
         (got = static_cast<int>(recv(s, buffer, sizeof buffer, 0))) > 0)
    response.append(buffer, static_cast<size_t>(got));
  close_socket(s);
  if (response.empty())
    throw std::runtime_error(sent ? "viz: the relay at " + url + " did not answer"
                                  : "viz: the relay at " + url + " closed the connection");
  Answer answer;
  std::string_view status(response);
  status = status.substr(0, status.find("\r\n"));
  size_t space = status.find(' ');
  if (space != std::string_view::npos)
    answer.status = std::atoi(std::string(status.substr(space + 1, 3)).c_str());
  size_t at = response.find("\r\n\r\n");
  if (at != std::string::npos) {
    std::string_view text = std::string_view(response).substr(at + 4);
    answer.text = text.substr(0, text.find('\n'));
  }
  return answer;
}

// http_post to a relay, with VIZ_RELAY_KEY as the relay's key when it is set.
Answer relay_post(const std::string &url, const std::string &suffix, std::string headers,
                  const std::string &body) {
  if (const char *key = std::getenv("VIZ_RELAY_KEY"); key && *key)
    headers += "X-Viz-Key: " + std::string(key) + "\r\n";
  return http_post(url, suffix, headers, body, "application/json");
}

// Sends a notice to the URL a relay was started with --notify: its body as
// text and its title in a Title header, which is what ntfy.sh takes.
void post_notice(const std::string &url, const Notice &notice) {
  try {
    const Answer answer = http_post(url, "", "Title: " + notice.title + "\r\n", notice.body,
                                    "text/plain; charset=utf-8");
    if (answer.status < 200 || answer.status >= 300)
      std::cerr << "relay: the --notify URL answered " << answer.status << " to \"" << notice.title
                << "\"" << std::endl;
  } catch (const std::exception &e) {
    std::cerr << "relay: could not send \"" << notice.title << "\": " << e.what() << std::endl;
  }
}

std::string refusal(const std::string &url, const Answer &answer) {
  if (answer.status == 401) {
    const char *key = std::getenv("VIZ_RELAY_KEY");
    return "viz: the relay at " + url +
           (key && *key ? " did not accept VIZ_RELAY_KEY" : " needs its key; set VIZ_RELAY_KEY to it");
  }
  return "viz: the relay at " + url + " answered " + std::to_string(answer.status) +
         (answer.text.empty() ? "" : ": " + answer.text);
}

} // namespace

RelayRun relay_begin(const std::string &url, const std::string &chunk,
                     const std::string &summary, bool live) {
  std::string headers = live ? "X-Viz-Live: 1\r\n" : "";
  if (!summary.empty())
    headers += "X-Viz-Summary: " + summary + "\r\n";
  Answer answer = relay_post(url, "/traces", headers, chunk);
  if (answer.status != 201)
    throw RelayRefused(refusal(url, answer));
  RelayRun run;
  run.code = canonical_code(std::string_view(answer.text).substr(0, answer.text.find(' ')));
  if (live && answer.text.find(' ') != std::string::npos)
    run.token = answer.text.substr(answer.text.find(' ') + 1);
  if (run.code.empty() || (live && run.token.empty()))
    throw RelayRefused("viz: the relay at " + url + " sent no code");
  run.sent = 1;
  return run;
}

void relay_append(const std::string &url, RelayRun &run, const std::string &chunk,
                  const std::string &summary, bool done, bool checkpoint) {
  std::string headers = "X-Viz-Token: " + run.token + "\r\n";
  if (!chunk.empty())
    headers += "X-Viz-Seq: " + std::to_string(run.sent) + "\r\n";
  if (checkpoint)
    headers += "X-Viz-Checkpoint: 1\r\n";
  if (done)
    headers += "X-Viz-Done: 1\r\n";
  if (!summary.empty())
    headers += "X-Viz-Summary: " + summary + "\r\n";
  Answer answer = relay_post(url, "/traces/" + run.code, headers, chunk);
  if (answer.status != 200)
    throw RelayRefused(refusal(url, answer));
  if (!chunk.empty())
    run.sent++;
}

} // namespace viz
