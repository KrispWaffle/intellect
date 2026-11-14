// Minimal HTTP/1.0 for the viz page: the loopback server for one trace, the
// relay that keeps traces under codes for other machines to open, and the
// client that uploads a trace to a relay. Kept apart so windows.h stays out of
// the other sources.
#include "viz/server.hpp"
#include "support/json.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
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
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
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
constexpr auto relay_lifetime = std::chrono::hours(24);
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
std::string clip(std::string text, size_t bytes) {
  if (text.size() <= bytes)
    return text;
  while (bytes > 0 && (static_cast<unsigned char>(text[bytes]) & 0xC0) == 0x80)
    bytes--;
  text.resize(bytes);
  return text + "\xE2\x80\xA6"; // an ellipsis, in UTF-8
}

struct Entry {
  long long id = 0;
  std::string title, backend;
};

// What the uploader says its trace holds. The relay shows it as text and
// does not check it against the trace.
struct Summary {
  bool known = false;
  size_t kernels = 0, events = 0, roots = 0;
  std::string program;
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
    return value && value->is(json::Value::Kind::String) ? clip(value->text, 80) : std::string();
  };
  summary.kernels = count("kernels");
  summary.events = count("events");
  summary.roots = count("roots");
  summary.program = string(root, "program");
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

struct Stored {
  std::string code;
  std::shared_ptr<const std::string> page;
  std::chrono::steady_clock::time_point stored;
  size_t trace_bytes = 0;
  std::string peer;
  Summary summary;
};

// Traces in upload order, so the oldest go first when they expire or space
// runs out.
struct Store {
  std::mutex mutex;
  std::deque<Stored> traces;
  size_t bytes = 0;
  size_t max_bytes = 0;
  bool listed = true; // the page at / shows every run
  std::mt19937_64 random{std::random_device{}()};

  void expire() {
    auto now = std::chrono::steady_clock::now();
    while (!traces.empty() && now - traces.front().stored > relay_lifetime)
      drop_oldest();
  }
  void drop_oldest() {
    bytes -= traces.front().page->size();
    traces.pop_front();
  }
  std::shared_ptr<const std::string> find(const std::string &code) {
    std::lock_guard lock(mutex);
    expire();
    for (const auto &trace : traces)
      if (trace.code == code)
        return trace.page;
    return nullptr;
  }
  // Newest first.
  std::vector<Stored> list() {
    std::lock_guard lock(mutex);
    expire();
    return {traces.rbegin(), traces.rend()};
  }
  std::string add(Stored trace) {
    std::lock_guard lock(mutex);
    expire();
    while (!traces.empty() && bytes + trace.page->size() > max_bytes)
      drop_oldest();
    std::string code;
    do {
      std::string raw;
      std::uniform_int_distribution<size_t> pick(0, code_alphabet.size() - 1);
      for (size_t i = 0; i < code_length; i++)
        raw += code_alphabet[pick(random)];
      code = canonical_code(raw);
    } while (std::any_of(traces.begin(), traces.end(),
                         [&](const Stored &t) { return t.code == code; }));
    bytes += trace.page->size();
    trace.code = code;
    trace.stored = std::chrono::steady_clock::now();
    traces.push_back(std::move(trace));
    return code;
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

std::string size_text(size_t bytes) {
  char text[32];
  if (bytes < (size_t{1} << 20))
    std::snprintf(text, sizeof text, "%zu KiB", (bytes + 1023) >> 10);
  else
    std::snprintf(text, sizeof text, bytes % (size_t{1} << 20) ? "%.1f MiB" : "%.0f MiB",
                  static_cast<double>(bytes) / (1 << 20));
  return text;
}

std::string age_text(std::chrono::steady_clock::duration age) {
  auto minutes = std::chrono::duration_cast<std::chrono::minutes>(age).count();
  if (minutes < 1)
    return "just now";
  if (minutes < 60)
    return std::to_string(minutes) + " min ago";
  return std::to_string(minutes / 60) + " h ago";
}

// One run in the list: a link to its viewer, what it holds, and a link to
// each of its first kernels. Links are relative, so a path prefix still works.
std::string run_row(const Stored &run, std::chrono::steady_clock::time_point now) {
  const Summary &summary = run.summary;
  std::string title = !summary.program.empty()   ? summary.program
                      : !summary.entries.empty() ? summary.entries.front().title
                                                 : "Trace";
  std::string row = "<li class=\"run\"><a class=\"run-main\" href=\"" + run.code +
                    "\"><span class=\"run-title\">" + html_escape(title) +
                    "</span><code class=\"run-code\">" + run.code + "</code></a>\n<div class=\"run-meta\">";
  if (summary.known)
    row += plural(summary.kernels, "kernel") + " &middot; " + plural(summary.events, "event") +
           " &middot; ";
  row += size_text(run.trace_bytes) + " &middot; " + age_text(now - run.stored) + " &middot; from " +
         html_escape(run.peer) + "</div>\n";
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
  return row + "</li>\n";
}

// The relay's page, in the viewer's colors and header: a box for a code and,
// when the relay lists them, every stored run.
std::string landing_page(Store &store, std::string_view message) {
  std::string page = R"(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>intellect viz &middot; remote</title>
<style>
:root { color-scheme: light dark; --page: #f9f9f7; --surface-1: #fcfcfb; --surface-2: #f3f2ee;
  --surface-3: #e7e6e0; --text-1: #0b0b0b; --text-2: #52514e; --text-3: #6f6e69;
  --border: rgba(11, 11, 11, 0.10); --border-strong: rgba(11, 11, 11, 0.22);
  --wash: rgba(11, 11, 11, 0.04); --s1: #2a78d6; --critical: #d03b3b;
  --sans: system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: ui-monospace, "Cascadia Mono", "SF Mono", Consolas, Menlo, monospace; }
@media (prefers-color-scheme: dark) { :root { --page: #0d0d0d; --surface-1: #1a1a19;
  --surface-2: #222221; --surface-3: #2e2e2c; --text-1: #f0efec; --text-2: #c3c2b7;
  --text-3: #93928b; --border: rgba(255, 255, 255, 0.10);
  --border-strong: rgba(255, 255, 255, 0.24); --wash: rgba(255, 255, 255, 0.05);
  --s1: #3987e5; --critical: #e66767; } }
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
ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
.run { padding: 12px 16px 13px; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 12px; }
.run:hover { border-color: var(--border-strong); }
.run-main { display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  color: inherit; text-decoration: none; }
.run-title { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font-size: 15px; font-weight: 650; }
.run-main:hover .run-title { text-decoration: underline; text-underline-offset: 3px; }
.run-code { flex: none; padding: 1px 8px; border-radius: 999px; color: var(--s1);
  background: color-mix(in srgb, var(--s1) 11%, transparent); font-weight: 600; letter-spacing: .5px; }
.run-meta { margin-top: 2px; color: var(--text-3); font-size: 12px; font-variant-numeric: tabular-nums; }
.chips { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: 10px; }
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
<header><a class="brand" href="." title="All runs">intellect <span>viz</span></a><div class="source">remote</div></header>
)";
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
  if (!store.listed) {
    page += "<p class=\"note\">Runs with <code>--viz</code> upload here when <code>VIZ_RELAY</code> "
            "names this relay. A trace stays 24 hours.</p>\n</div></main></body></html>\n";
    return page;
  }
  page += "</div>\n<section id=\"runs\">\n";
  std::vector<Stored> runs = store.list();
  size_t bytes = 0;
  for (const Stored &run : runs)
    bytes += run.page->size();
  page += "<div class=\"runs-head\"><h2>Runs</h2><span class=\"usage\">";
  if (!runs.empty())
    page += plural(runs.size(), "run") + " &middot; " + size_text(bytes) + " of " +
            size_text(store.max_bytes) + " &middot; kept 24 hours";
  page += "</span></div>\n";
  if (runs.empty()) {
    page += "<div class=\"empty\"><p>No runs yet.</p><p>On the machine that runs intellect, set "
            "<code id=\"relay\">VIZ_RELAY</code><span id=\"relay-rest\"> to this relay's "
            "address</span> and run with <code>--viz</code>.</p></div>\n";
  } else {
    auto now = std::chrono::steady_clock::now();
    page += "<ul>\n";
    for (const Stored &run : runs)
      page += run_row(run, now);
    page += "</ul>\n";
  }
  // New runs appear without a reload, which would clear a code being typed.
  page += R"(</section></main>
<script>
const relay = document.getElementById('relay');
if (relay && location.protocol === 'http:') {
  relay.textContent = 'VIZ_RELAY=' + location.origin;
  document.getElementById('relay-rest').remove();
}
setInterval(async () => {
  try {
    const response = await fetch('.', { cache: 'no-store' });
    if (!response.ok) return;
    const fresh = new DOMParser().parseFromString(await response.text(), 'text/html').getElementById('runs');
    if (fresh) document.getElementById('runs').replaceWith(fresh);
  } catch {}
}, 10000);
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

void handle_relay(socket_t client, Store &store, const std::string &peer) {
  set_timeout(client, 60);
  Request request;
  if (!read_head(client, request))
    return;
  bool head = request.method == "HEAD";
  const std::string html = "text/html; charset=utf-8";
  if (request.method == "POST" && request.path == "/traces") {
    std::string length = header(request, "Content-Length");
    if (length.empty() || length.find_first_not_of("0123456789") != std::string::npos ||
        length.size() > 15) {
      respond(client, "411 Length Required", "text/plain", "Content-Length required\n", false);
      return;
    }
    size_t size = std::stoull(length);
    if (size > store.max_bytes) {
      respond(client, "413 Content Too Large", "text/plain",
              "the trace is larger than this relay keeps (--max-mb)\n", false);
      // Closing with the upload unread would reset the connection before the
      // sender reads why.
      size_t left = size - std::min(size, request.data.size() - request.body_at);
      char buffer[65536];
      int got;
      while (left > 0 && (got = static_cast<int>(recv(client, buffer, sizeof buffer, 0))) > 0)
        left -= std::min(left, static_cast<size_t>(got));
      return;
    }
    std::string json = request.data.substr(request.body_at);
    char buffer[65536];
    while (json.size() < size) {
      int got = static_cast<int>(recv(client, buffer, sizeof buffer, 0));
      if (got <= 0)
        return;
      json.append(buffer, static_cast<size_t>(got));
    }
    json.resize(size);
    // Outside its strings, JSON has no '<', and inside them < reads the
    // same, so an upload cannot close the viewer's script element.
    std::string safe;
    safe.reserve(json.size());
    for (char c : json)
      if (c == '<')
        safe += "\\u003c";
      else
        safe += c;
    Stored trace;
    trace.page = std::make_shared<const std::string>(page_of(safe, "remote"));
    trace.trace_bytes = size;
    trace.peer = peer;
    trace.summary = parse_summary(header(request, "X-Viz-Summary"));
    std::string code = store.add(std::move(trace));
    std::cerr << "relay: stored " << code << " (" << (size + 1023) / 1024 << " KiB) from "
              << peer << std::endl;
    respond(client, "201 Created", "text/plain", code + "\n", false);
  } else if (request.method != "GET" && !head) {
    respond(client, "405 Method Not Allowed", "text/plain", "GET, HEAD or POST /traces\n", head);
  } else if (request.path == "/" || request.path == "/index.html") {
    respond(client, "200 OK", html, landing_page(store, {}), head);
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
    std::string typed = request.path.substr(1);
    std::string code = canonical_code(typed);
    auto page = code.empty() ? nullptr : store.find(code);
    if (page)
      respond(client, "200 OK", html, *page, head);
    else if (code.empty())
      respond(client, "404 Not Found", "text/plain", "not found\n", head);
    else
      respond(client, "404 Not Found", html,
              landing_page(store, "No trace has code " + code +
                           ". Traces stay 24 hours, until the relay restarts or "
                           "newer ones need the space."),
              head);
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

void serve_relay(const std::string &host, int port, size_t max_bytes, bool listed) {
  start_sockets();
  Listener server;
  int bound = listen_on(server.socket, host, port, 1);
  auto store = std::make_shared<Store>();
  store->max_bytes = max_bytes;
  store->listed = listed;
  std::cerr << "relay: listening on " << host << ":" << bound << "; traces stay 24 hours, "
            << (max_bytes >> 20) << " MiB in all (Ctrl+C to stop)\n";
  std::vector<std::string> hosts =
      host == "0.0.0.0" ? interface_addresses() : std::vector<std::string>{host};
  std::cerr << "relay: on the machines that run intellect, set VIZ_RELAY to";
  for (size_t i = 0; i < hosts.size(); i++)
    std::cerr << (i ? " or " : " ") << "http://" << hosts[i] << ":" << bound;
  if (hosts.empty())
    std::cerr << " http://<this machine's address>:" << bound;
  std::cerr << (listed ? "\nrelay: its page lists every run to anyone who can open it; "
                         "--private asks for a code instead"
                       : "\nrelay: private; a run opens only by its code or link")
            << std::endl;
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
    std::thread([client, store, active, peer = std::string(text)] {
      try {
        handle_relay(client, *store, peer);
      } catch (const std::exception &e) {
        std::cerr << "relay: " << e.what() << std::endl;
      }
      close_socket(client);
      --*active;
    }).detach();
  }
}

std::string upload_trace(const std::string &url, const std::string &json,
                         const std::string &summary) {
  constexpr std::string_view scheme = "http://";
  if (!url.starts_with(scheme))
    throw std::runtime_error("viz: VIZ_RELAY must be an http:// URL, not '" + url + "'");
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
    throw std::runtime_error("viz: VIZ_RELAY has no host: '" + url + "'");

  start_sockets();
  socket_t s = connect_to(host, port, 10);
  set_timeout(s, 120);
  std::string request = "POST " + path + "/traces HTTP/1.0\r\nHost: " + authority +
                        "\r\nContent-Type: application/json\r\nContent-Length: " +
                        std::to_string(json.size()) + "\r\nConnection: close\r\n";
  if (!summary.empty())
    request += "X-Viz-Summary: " + summary + "\r\n";
  request += "\r\n";
  bool sent = send_all(s, request) && send_all(s, json);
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
  std::string_view status(response);
  status = status.substr(0, status.find("\r\n"));
  size_t body = response.find("\r\n\r\n");
  std::string_view text =
      body == std::string::npos ? std::string_view{} : std::string_view(response).substr(body + 4);
  text = text.substr(0, text.find('\n'));
  if (status.find(" 201 ") == std::string_view::npos) {
    throw std::runtime_error("viz: the relay at " + url + " answered " +
                             std::string(status.substr(std::min(status.find(' ') + 1, status.size()))) +
                             (text.empty() ? "" : ": " + std::string(text)));
  }
  std::string code = canonical_code(text);
  if (code.empty())
    throw std::runtime_error("viz: the relay at " + url + " sent no code");
  return code;
}

} // namespace viz
