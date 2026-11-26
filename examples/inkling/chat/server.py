#!/usr/bin/env python3
"""Serves a chat page for Inkling-2-Mini, running the model on this machine.

  server.py MODEL_DIR [--port 8772] [--host 127.0.0.1] [--repo DIR] [-- CHAT_ARGS...]

The server keeps one inkling_chat process (examples/inkling/inkling_chat.cpp,
run through the repository's release `intellect`) and writes each message to
its stdin. The reply streams back as NDJSON: {"thinking": text} for the
model's reasoning, {"token": text} for its answer, then {"done": {"tokens",
"seconds"}}. /reset sends /new. Every tab shares one conversation.
CHAT_ARGS replace the defaults: --cuda --gpu-layers 4:18 --gpu-head
--context 4096 --max-tokens 2048, which take 10.6 GB of GPU memory.
"""
import argparse
import codecs
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = "> "
# What inkling_chat prints after a reply: "\n  (N tokens, R tokens/s)\n> ".
STATS = re.compile(r"\n  \((\d+) tokens, ([\d.]+) tokens/s\)\n> $")
END = [("\n  (", None), (None, "0123456789"), (" tokens, ", None), (None, "0123456789."), (" tokens/s)\n> ", None)]
# It shows the reasoning dim.
DIM, PLAIN = "\x1b[2m", "\x1b[0m"


def could_end(text):
    """Whether text is the stats line or the start of it."""
    at = 0
    for literal, digits in END:
        if literal:
            n = min(len(literal), len(text) - at)
            if text[at:at + n] != literal[:n]:
                return False
            at += n
        else:
            begin = at
            while at < len(text) and text[at] in digits:
                at += 1
            if at == begin and at < len(text):
                return False
        if at == len(text):
            return True
    return False


def held(text, sent):
    """Where the text that may not stream yet starts: a possible stats line or an unfinished escape."""
    for i in range(max(sent, len(text) - 64), len(text)):
        if (text[i] == "\n" and could_end(text[i:])) or (text[i] == "\x1b" and "m" not in text[i:]):
            return i
    return len(text)


class Chat:
    def __init__(self, command, cwd):
        self.command, self.cwd = command, cwd
        self.lock = threading.Lock()  # one message or one reset at a time
        self.process, self.device = None, None

    def _read(self):
        data = os.read(self.process.stdout.fileno(), 65536)
        if not data:
            self.process.wait()
            raise RuntimeError("inkling_chat exited: " + self.process.stderr.read().decode(errors="replace")[-2000:])
        return data

    def start(self):
        self.process = subprocess.Popen(self.command, cwd=self.cwd, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        banner = b""
        while not banner.endswith(PROMPT.encode()):
            banner += self._read()
            sys.stdout.write(banner.decode(errors="replace").splitlines()[-1] + "\n")
        found = re.search(r"Compiling Inkling-2-Mini for ([^\n]+?), context", banner.decode(errors="replace"))
        self.device = found.group(1) if found else "this server"

    def _send(self, line):
        if not self.process or self.process.poll() is not None:
            self.start()
        self.process.stdin.write(line.encode() + b"\n")
        self.process.stdin.flush()

    def reset(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self._send("/new")
                text = b""
                while not text.endswith(PROMPT.encode()):
                    text += self._read()
            else:
                self.start()
            return self.device

    def reply(self, message):
        """Yields ("thinking" | "token", text) as the reply streams, then ("done", tokens, seconds)."""
        with self.lock:
            # The program reads one line per message, and a line of /new starts over.
            line = " ".join(message.split())
            self._send(line if line != "/new" else " /new")
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            # The program ends the reasoning with a line break for the terminal.
            text, sent, thinking, line_break = "", 0, False, False
            while True:
                text += decoder.decode(self._read())
                found = STATS.search(text)
                end = found.start() if found else held(text, sent)
                while sent < end:
                    if line_break:
                        sent, line_break = sent + (text[sent] == "\n"), False
                        continue
                    escape = text.find("\x1b[", sent, end)
                    if escape == sent:
                        if text.startswith(DIM, sent):
                            thinking, sent = True, sent + len(DIM)
                        elif text.startswith(PLAIN, sent):
                            thinking, sent, line_break = False, sent + len(PLAIN), True
                        else:
                            sent += 2
                        continue
                    stop = end if escape < 0 else escape
                    yield ("thinking" if thinking else "token", text[sent:stop])
                    sent = stop
                if found:
                    tokens, rate = int(found.group(1)), float(found.group(2))
                    yield ("done", tokens, tokens / rate if rate else 0.0)
                    return


def make_handler(chat):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, status, body, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                return self._send(404, b"not found", "text/plain")
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/reset":
                try:
                    return self._send(200, json.dumps({"ready": chat.reset()}).encode(), "application/json")
                except Exception as error:
                    return self._send(500, json.dumps({"error": str(error)}).encode(), "application/json")
            if self.path != "/chat":
                return self._send(404, b"not found", "text/plain")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            connected = True

            # A reply is read to its end even after its client has gone, or
            # the next message would get what is left of it.
            def send(data):
                nonlocal connected
                try:
                    if connected:
                        self.wfile.write(data)
                        self.wfile.flush()
                except OSError:
                    connected = False

            def write(obj):
                data = (json.dumps(obj) + "\n").encode()
                send(b"%x\r\n%s\r\n" % (len(data), data))

            try:
                for item in chat.reply(str(body.get("message", ""))):
                    if item[0] == "done":
                        write({"done": {"tokens": item[1], "seconds": item[2]}})
                    elif item[1]:
                        write({item[0]: item[1]})
            except Exception as error:
                write({"error": str(error)})
            send(b"0\r\n\r\n")

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--repo", default=os.path.abspath(os.path.join(HERE, "..", "..", "..")))
    args, chat_args = parser.parse_known_args()
    chat_args = [a for a in chat_args if a != "--"] or [
        "--cuda", "--gpu-layers", "4:18", "--gpu-head", "--context", "4096", "--max-tokens", "2048"]
    command = [os.path.join(args.repo, "build/release/intellect"),
               os.path.join(args.repo, "examples/inkling/inkling_chat.cpp"), args.model, *chat_args]
    chat = Chat(command, args.repo)
    chat.reset()
    print(f"Ready on {chat.device}; serving http://{args.host}:{args.port}/", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(chat)).serve_forever()


if __name__ == "__main__":
    main()
