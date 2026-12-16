"""ZeroMQ plumbing shared by the runtime processes: msgpack dictionaries, newest-first where it matters."""
from __future__ import annotations

import socket

import msgspec
import zmq

enc = msgspec.msgpack.Encoder()
dec = msgspec.msgpack.Decoder()


def free_ports(n: int) -> list[int]:
    ss = [socket.socket() for _ in range(n)]
    for s in ss:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in ss]
    for s in ss:
        s.close()
    return ports


def addr(port: int) -> str:
    return f"tcp://127.0.0.1:{port}"


def pub(ctx: zmq.Context, port: int, hwm: int = 200) -> zmq.Socket:
    s = ctx.socket(zmq.PUB)
    s.setsockopt(zmq.SNDHWM, hwm)
    s.setsockopt(zmq.LINGER, 0)
    s.bind(addr(port))
    return s


def sub(ctx: zmq.Context, ports, hwm: int = 200, topics=(b"",)) -> zmq.Socket:
    s = ctx.socket(zmq.SUB)
    s.setsockopt(zmq.RCVHWM, hwm)
    s.setsockopt(zmq.LINGER, 0)
    for t in topics:
        s.setsockopt(zmq.SUBSCRIBE, t)
    for p in ports if isinstance(ports, (list, tuple)) else [ports]:
        s.connect(addr(p))
    return s


def pull(ctx: zmq.Context, port: int) -> zmq.Socket:
    s = ctx.socket(zmq.PULL)
    s.setsockopt(zmq.LINGER, 0)
    s.bind(addr(port))
    return s


def push(ctx: zmq.Context, port: int) -> zmq.Socket:
    s = ctx.socket(zmq.PUSH)
    s.setsockopt(zmq.LINGER, 200)
    s.connect(addr(port))
    return s


def send(sock: zmq.Socket, msg: dict) -> None:
    """Never blocks: a full queue drops the message (telemetry must not stall a control loop)."""
    try:
        sock.send(enc.encode(msg), zmq.NOBLOCK)
    except zmq.Again:
        pass


def drain(sock: zmq.Socket):
    """All queued messages, without waiting."""
    while True:
        try:
            yield dec.decode(sock.recv(zmq.NOBLOCK))
        except zmq.Again:
            return
