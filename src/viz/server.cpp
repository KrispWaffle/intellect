// A minimal HTTP/1.0 server for the viz page: loopback only, one request at a
// time, GET and HEAD. Kept apart so windows.h stays out of the other sources.
#include "viz/server.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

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
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using socket_t = int;
static void close_socket(socket_t s) { close(s); }
static bool valid(socket_t s) { return s >= 0; }
#endif

namespace viz {

namespace {

void send_all(socket_t client, std::string_view data) {
#ifdef MSG_NOSIGNAL
  constexpr int flags = MSG_NOSIGNAL; // a closed tab must not kill the process
#else
  constexpr int flags = 0;
#endif
  while (!data.empty()) {
    int chunk = static_cast<int>(std::min<size_t>(data.size(), 1 << 20));
    int sent = static_cast<int>(send(client, data.data(), chunk, flags));
    if (sent <= 0)
      return;
    data.remove_prefix(static_cast<size_t>(sent));
  }
}

void respond(socket_t client, std::string_view status, std::string_view type,
             std::string_view body, bool head) {
  std::string header = "HTTP/1.0 ";
  header += status;
  header += "\r\nContent-Type: ";
  header += type;
  header += "\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
  send_all(client, header);
  if (!head)
    send_all(client, body);
}

void handle(socket_t client, const std::string &page, const std::string &json) {
#ifdef _WIN32
  DWORD timeout = 5000;
#else
  timeval timeout{5, 0};
#endif
  setsockopt(client, SOL_SOCKET, SO_RCVTIMEO,
             reinterpret_cast<const char *>(&timeout), sizeof timeout);
  std::string request;
  char buffer[4096];
  while (request.find("\r\n\r\n") == std::string::npos && request.size() < 65536) {
    int got = static_cast<int>(recv(client, buffer, sizeof buffer, 0));
    if (got <= 0)
      break;
    request.append(buffer, static_cast<size_t>(got));
  }
  std::string_view line(request);
  line = line.substr(0, line.find("\r\n"));
  size_t space = line.find(' ');
  std::string_view method = line.substr(0, space);
  std::string_view path = space == std::string_view::npos ? "" : line.substr(space + 1);
  path = path.substr(0, path.find(' '));
  path = path.substr(0, path.find('?'));
  bool head = method == "HEAD";
  if (method != "GET" && !head)
    respond(client, "405 Method Not Allowed", "text/plain", "GET only\n", head);
  else if (path == "/" || path == "/index.html")
    respond(client, "200 OK", "text/html; charset=utf-8", page, head);
  else if (path == "/trace.json")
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

} // namespace

void serve_http(const std::string &page, const std::string &json, int port,
                bool open_browser, const std::string &what) {
  if (port < 0 || port > 65535)
    throw std::runtime_error("viz: port " + std::to_string(port) + " is out of range");
#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
    throw std::runtime_error("viz: cannot start Winsock");
#endif
  socket_t server = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (!valid(server))
    throw std::runtime_error("viz: cannot create a socket");
#ifndef _WIN32
  // Rebinding right after a previous run's socket closed is fine; on Windows
  // the same option would let two servers share a port.
  int yes = 1;
  setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  int last = port == 0 ? 0 : std::min(port + 19, 65535);
  int bound = -1;
  for (int p = port; p <= last; p++) {
    addr.sin_port = htons(static_cast<unsigned short>(p));
    if (bind(server, reinterpret_cast<sockaddr *>(&addr), sizeof addr) == 0) {
      bound = p;
      break;
    }
  }
  if (bound < 0 || listen(server, 16) != 0) {
    close_socket(server);
    throw std::runtime_error(port == 0 ? std::string("viz: cannot listen on 127.0.0.1")
                                       : "viz: ports " + std::to_string(port) + "-" +
                                             std::to_string(last) +
                                             " are in use; set VIZ_PORT");
  }
  if (bound == 0) {
    socklen_t size = sizeof addr;
    getsockname(server, reinterpret_cast<sockaddr *>(&addr), &size);
    bound = ntohs(addr.sin_port);
  }
  std::string url = "http://127.0.0.1:" + std::to_string(bound) + "/";
  std::cerr << "viz: serving " << what << " at " << url << " (Ctrl+C to stop)"
            << std::endl;
  if (open_browser)
    open_url(url);
  for (;;) {
    socket_t client = accept(server, nullptr, nullptr);
    if (!valid(client))
      continue;
    handle(client, page, json);
    close_socket(client);
  }
}

} // namespace viz
