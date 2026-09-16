# SPDX-License-Identifier: Apache-2.0
"""The concurrency acceptance gate, checked against a stub server.

The gate itself has to be trustworthy before it is pointed at a device
deployment: it must fail on a real divergence, name the first divergent
generated token, refuse a server that returns no integer IDs, and count a
missing response as a failure rather than an absence of evidence. A stub
OpenAI-shaped server gives all four in milliseconds.
"""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOOL = (
    Path(__file__).resolve().parents[2]
    / "tools"
    / "qwen3_5"
    / "concurrent_token_equality.py"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("concurrent_token_equality", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load_tool()


def _ids_for(prompt, tokens):
    """A deterministic 'correct' continuation: a function of the prompt only."""
    seed = sum(ord(c) for c in prompt) % 1000
    return [1000 + (seed * (i + 1)) % 5000 for i in range(tokens)]


class _StubServer:
    """An OpenAI-shaped stub with a switchable corruption mode.

    ``mode='clean'``      every continuation is a function of its prompt.
    ``mode='concurrent'`` a request overlapping another gets one token wrong,
                          which is what a swapped KV page looks like.
    ``mode='no_ids'``     responses omit token_ids.
    ``mode='drop'``       the first request of any overlap gets a 500.
    """

    def __init__(self, mode="clean"):
        self.mode = mode
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def _send(self, payload, status=200):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send({"data": [{"id": "stub-model"}]})
                else:
                    self._send({"error": "not found"}, 404)

            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                if self.path == "/tokenize":
                    self._send({"count": len(payload["prompt"].split())})
                    return
                if self.path != "/v1/completions":
                    self._send({"error": "not found"}, 404)
                    return
                outer._handle_completion(self, payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def _handle_completion(self, handler, payload):
        with self._lock:
            self.in_flight += 1
            overlapping = self.in_flight > 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            # Long enough that concurrent submissions really do overlap.
            threading.Event().wait(0.05)
            prompt, tokens = payload["prompt"], payload["max_tokens"]
            ids = _ids_for(prompt, tokens)
            if self.mode == "drop" and overlapping:
                handler._send({"error": "boom"}, 500)
                return
            if self.mode == "concurrent" and overlapping:
                ids = list(ids)
                ids[3] = 424242
            body = {"choices": [{"text": "stub text", "token_ids": ids}]}
            if self.mode == "no_ids":
                body = {"choices": [{"text": "stub text"}]}
            handler._send(body)
        finally:
            with self._lock:
                self.in_flight -= 1

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server(request):
    stub = _StubServer(getattr(request, "param", "clean"))
    yield stub
    stub.close()


def _run(port, argv, capsys):
    import sys

    saved = sys.argv
    sys.argv = ["concurrent_token_equality.py", "--port", str(port)] + argv
    try:
        code = gate.main()
    finally:
        sys.argv = saved
    return code, capsys.readouterr().out


ARGS = ["--tokens", "8", "--prompt-tokens", "12", "--requests", "4", "--concurrency", "2,4"]


@pytest.mark.parametrize("server", ["clean"], indirect=True)
def test_clean_server_passes_and_really_ran_concurrently(server, capsys):
    code, out = _run(server.port, ARGS, capsys)
    assert code == 0, out
    assert "RESULT: PASS" in out
    # A gate that never overlapped requests would pass vacuously.
    assert server.max_in_flight > 1


@pytest.mark.parametrize("server", ["concurrent"], indirect=True)
def test_a_concurrency_only_divergence_fails_and_names_the_token(server, capsys):
    code, out = _run(server.port, ARGS, capsys)
    assert code == 1
    assert "first divergence at generated token 3" in out
    assert "RESULT: FAIL" in out


@pytest.mark.parametrize("server", ["no_ids"], indirect=True)
def test_a_server_without_token_ids_is_refused(server, capsys):
    code, out = _run(server.port, ARGS, capsys)
    assert code == 1
    assert "MissingTokenIds" in out
    assert "RESULT: FAIL" in out


@pytest.mark.parametrize("server", ["drop"], indirect=True)
def test_a_missing_response_counts_as_a_failure(server, capsys):
    code, out = _run(server.port, ARGS, capsys)
    assert code == 1
    assert "HTTPError" in out


def test_identical_prompts_are_checked_against_each_other(capsys):
    stub = _StubServer("clean")
    try:
        code, out = _run(stub.port, ARGS + ["--identical"], capsys)
        assert code == 0, out
        assert "RESULT: PASS" in out
    finally:
        stub.close()


def test_staggered_arrivals_and_slot_reuse_waves_are_compared(capsys):
    stub = _StubServer("clean")
    try:
        code, out = _run(
            stub.port,
            ARGS + ["--stagger-ms", "10", "--waves", "2"],
            capsys,
        )
        assert code == 0, out
        assert "c2/w2" in out and "c4/w2" in out
    finally:
        stub.close()


def test_no_server_is_reported_rather_than_passing(capsys):
    stub = _StubServer("clean")
    port = stub.port
    stub.close()
    code, out = _run(port, ARGS, capsys)
    assert code == 2
    assert "nothing was compared" in out


def test_compare_reports_a_length_only_difference():
    control = {0: {"ids": [1, 2, 3, 4], "text": "a"}}
    got = {0: {"ids": [1, 2, 3], "text": "a"}}
    assert gate.compare("c8", control, got, 1) == [0]
