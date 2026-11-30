"""Wire format shared by the Kitchen server and its clients.

Every message is a 4-byte big-endian length followed by a pickle payload. One
request is answered by one response on a single TCP connection. A fresh
connection is greeted with ``{"hello": "ontology"}``.

This module imports only the standard library so that clients running under a
different Python environment can reuse it.
"""
from __future__ import annotations

import pickle
import socket
import struct

GREETING = {"hello": "ontology"}
_HEADER = struct.Struct(">I")


def encode(obj) -> bytes:
    """Serialize ``obj`` into one length-prefixed frame."""
    payload = pickle.dumps(obj)
    return _HEADER.pack(len(payload)) + payload


def send(sock: socket.socket, obj) -> None:
    """Send ``obj`` as one frame."""
    sock.sendall(encode(obj))


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    """Read exactly ``n`` bytes, or return ``None`` if the peer closes first."""
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def recv(sock: socket.socket):
    """Read one frame and return its object, or ``None`` on end of stream."""
    header = recv_exact(sock, _HEADER.size)
    if header is None:
        return None
    (n,) = _HEADER.unpack(header)
    body = recv_exact(sock, n)
    return pickle.loads(body) if body else None


def request(sock: socket.socket, obj):
    """Send one request and return the decoded response."""
    send(sock, obj)
    return recv(sock)


def connect(host: str = "127.0.0.1", port: int = 9999,
            timeout: float = 10.0) -> socket.socket:
    """Open a connection and consume the server greeting."""
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(None)
    greeting = recv(sock)
    if greeting != GREETING:
        sock.close()
        raise ConnectionError(f"unexpected greeting {greeting!r}")
    return sock
