#!/usr/bin/env python3
"""Protocol tests for cbtree-redis: AUTH, conditional SET, hashes, MULTI/EXEC/WATCH, restart.

Usage: python3 examples/redis_server_test.py [path/to/cbtree-redis]
Starts its own server on a free port with a temporary database; needs no Python packages.
"""
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "cbtree-redis")
PASSWORD = "s3cret pass"


class Conn:
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port))
        self.f = self.s.makefile("rb")

    def send(self, *args):
        out = [b"*%d\r\n" % len(args)]
        for a in args:
            a = a if isinstance(a, bytes) else str(a).encode()
            out.append(b"$%d\r\n%s\r\n" % (len(a), a))
        self.s.sendall(b"".join(out))

    def read(self):
        line = self.f.readline()
        t, rest = line[:1], line[1:-2]
        if t == b"+":
            return rest.decode()
        if t == b"-":
            msg = rest.decode()
            return Err(msg[4:] if msg.startswith("ERR ") else msg)
        if t == b":":
            return int(rest)
        if t == b"$":
            n = int(rest)
            if n < 0:
                return None
            data = self.f.read(n + 2)[:-2]
            return data
        if t == b"*":
            n = int(rest)
            return None if n < 0 else [self.read() for _ in range(n)]
        raise AssertionError("bad reply %r" % line)

    def __call__(self, *args):
        self.send(*args)
        return self.read()

    def close(self):
        self.s.close()


class Err(str):
    pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(db, port, password=PASSWORD):
    args = [BIN, "--port", str(port), "--db", db, "--threads", "4", "--no-sync"]
    env = dict(os.environ)
    if password:
        env["CBTREE_REDIS_PASSWORD"] = password
    p = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port)).close()
            return p
        except OSError:
            time.sleep(0.05)
    p.kill()
    raise RuntimeError("server did not start")


def stop(p):
    p.terminate()
    p.wait(10)


def authed(port):
    c = Conn(port)
    assert c("AUTH", PASSWORD) == "OK"
    return c


def check(cond, what):
    if not cond:
        raise AssertionError(what)


def test_auth(port):
    c = Conn(port)
    r = c("GET", "k")
    check(isinstance(r, Err) and r.startswith("NOAUTH"), "GET before AUTH must be NOAUTH: %r" % r)
    r = c("SET", "k", "v")
    check(isinstance(r, Err) and r.startswith("NOAUTH"), "SET before AUTH must be NOAUTH: %r" % r)
    check(c("PING").startswith("NOAUTH"), "PING before AUTH")
    r = c("AUTH", "wrong")
    check(isinstance(r, Err) and r.startswith("WRONGPASS"), "wrong password: %r" % r)
    check(c("AUTH", "other", PASSWORD).startswith("WRONGPASS"), "non-default user")
    check(c("AUTH", "default", PASSWORD) == "OK", "AUTH default <pass>")
    check(c("PING") == "PONG", "PING after AUTH")
    c.close()
    c = Conn(port)
    r = c("HELLO", "2", "AUTH", "default", PASSWORD)
    check(isinstance(r, list), "HELLO 2 AUTH: %r" % r)
    check(c("SET", "hello-auth", "1") == "OK", "SET after HELLO AUTH")
    check(c("HELLO", "3").startswith("NOPROTO"), "RESP3 refused")
    c.close()
    # pipelined commands before AUTH must not slip through the batching fast paths
    c = Conn(port)
    c.s.sendall(b"*3\r\n$3\r\nSET\r\n$2\r\npk\r\n$1\r\nx\r\n*2\r\n$3\r\nGET\r\n$2\r\npk\r\n")
    check(c.read().startswith("NOAUTH") and c.read().startswith("NOAUTH"), "pipelined SET/GET before AUTH")
    c.close()
    check(authed(port)("GET", "pk") is None, "unauthenticated SET must not apply")


def test_set_options(port):
    c = authed(port)
    c("DEL", "s")
    check(c("SET", "s", "a", "NX") == "OK", "NX on missing")
    check(c("SET", "s", "b", "NX") is None, "NX on existing")
    check(c("GET", "s") == b"a", "value after NX")
    check(c("SET", "s", "b", "XX") == "OK", "XX on existing")
    check(c("SET", "missing-xx", "b", "XX") is None, "XX on missing")
    check(c("SET", "s", "c", "IFEQ", "wrong") is None, "IFEQ mismatch")
    check(c("SET", "s", "c", "IFEQ", "b") == "OK", "IFEQ match")
    check(c("SET", "s", "d", "IFNE", "c") is None, "IFNE equal")
    check(c("SET", "s", "d", "IFNE", "zz") == "OK", "IFNE different")
    check(c("SET", "s", "e", "GET") == b"d", "SET GET returns old")
    check(c("SET", "s", "f", "NX", "GET") == b"e", "NX GET on existing returns old")
    check(c("GET", "s") == b"e", "NX GET must not overwrite")
    for opt in (["EX", "10"], ["PX", "15000"], ["KEEPTTL"]):
        r = c("SET", "s", "x", *opt)
        check(isinstance(r, Err) and "expiry" in r, "%s must be rejected: %r" % (opt, r))
    check(c("GET", "s") == b"e", "rejected SET must not write")
    check(c("SET", "s", "x", "NX", "XX").startswith("syntax"), "NX+XX")
    check("reserved" in c("SET", b"\xffHx", "v"), "reserved prefix via SET")
    c.s.sendall(b"*3\r\n$3\r\nSET\r\n$3\r\n\xffHy\r\n$1\r\nv\r\n")
    check("reserved" in c.read(), "reserved prefix via fast path")
    check(c("INCR", "n") == 1 and c("INCRBY", "n", "41") == 42 and c("DECR", "n") == 41, "INCR family")
    c.close()


def test_hashes(port):
    c = authed(port)
    c("DEL", "h", "h2", "ha", "hab")
    check(c("HSET", "h", "f1", "v1", "f2", "v2") == 2, "HSET two new")
    check(c("HSET", "h", "f1", "v1b", "f3", "v3") == 1, "HSET one new one update")
    check(c("HGET", "h", "f1") == b"v1b", "HGET")
    check(c("HGET", "h", "nope") is None, "HGET missing field")
    check(c("HGET", "nohash", "f") is None, "HGET missing hash")
    check(c("HMGET", "h", "f2", "nope", "f3") == [b"v2", None, b"v3"], "HMGET")
    check(c("HGETALL", "h") == [b"f1", b"v1b", b"f2", b"v2", b"f3", b"v3"], "HGETALL order")
    check(c("HGETALL", "nohash") == [], "HGETALL missing")
    check(c("HKEYS", "h") == [b"f1", b"f2", b"f3"] and c("HVALS", "h") == [b"v1b", b"v2", b"v3"], "HKEYS/HVALS")
    check(c("HLEN", "h") == 3 and c("HEXISTS", "h", "f2") == 1 and c("HEXISTS", "h", "zz") == 0, "HLEN/HEXISTS")
    check(c("HSETNX", "h", "f1", "x") == 0 and c("HSETNX", "h", "f4", "v4") == 1, "HSETNX")
    check(c("HDEL", "h", "f4", "nope") == 1 and c("HLEN", "h") == 3, "HDEL")
    check(c("HMSET", "h2", "a", "1") == "OK", "HMSET")
    check(c("TYPE", "h") == "hash" and c("TYPE", "n") == "string" and c("TYPE", "nothing") == "none", "TYPE")
    check(c("EXISTS", "h", "n", "nothing") == 2, "EXISTS mixed")
    # names that are prefixes of each other, and names with NUL bytes, stay separate
    c("HSET", "ha", "x", "1")
    c("HSET", "hab", "y", "2")
    c("HSET", b"z\x00a", "f", "nul")
    c("HSET", b"z", b"\x00a", "other")
    check(c("HGETALL", "ha") == [b"x", b"1"] and c("HGETALL", "hab") == [b"y", b"2"], "prefix names")
    check(c("HGETALL", b"z\x00a") == [b"f", b"nul"] and c("HGETALL", b"z") == [b"\x00a", b"other"], "NUL names")
    keys = c("KEYS", "h*")
    check(sorted(keys) == sorted([b"h", b"h2", b"ha", b"hab", b"hello-auth"]), "KEYS lists hashes once: %r" % keys)
    check(c("SET", "strkey", "v") == "OK", "string")
    check(c("HSET", "strkey", "f", "v").startswith("WRONGTYPE"), "HSET on string key")
    check(c("DEL", "h", "strkey", "nothing") == 2, "DEL hash + string")
    check(c("HGETALL", "h") == [] and c("EXISTS", "h") == 0, "hash gone after DEL")
    c.close()


def test_multi(port):
    a, b = authed(port), authed(port)
    a("DEL", "m1", "m2", "mh")
    check(a("MULTI") == "OK", "MULTI")
    check(a("SET", "m1", "1") == "QUEUED", "queued SET")
    check(a("HSET", "mh", "f", "v") == "QUEUED", "queued HSET")
    check(a("INCR", "m2") == "QUEUED", "queued INCR")
    check(a("GET", "m1") == "QUEUED", "queued GET")
    check(b("GET", "m1") is None, "queued commands not applied before EXEC")
    check(a("EXEC") == ["OK", 1, 1, b"1"], "EXEC replies")
    check(b("HGET", "mh", "f") == b"v", "EXEC applied")
    # WATCH: unchanged key -> commits; changed key -> aborts with a null reply and applies nothing
    check(a("WATCH", "m1", "mh") == "OK", "WATCH")
    a("MULTI"); a("SET", "m1", "2")
    check(a("EXEC") == ["OK"], "EXEC with untouched WATCH")
    a("WATCH", "m1"); b("SET", "m1", "other")
    a("MULTI"); a("SET", "m1", "3")
    check(a("EXEC") is None, "EXEC must abort when a watched string changed")
    check(a("GET", "m1") == b"other", "aborted EXEC applied nothing")
    a("WATCH", "mh"); b("HSET", "mh", "g", "w")
    a("MULTI"); a("SET", "m1", "4")
    check(a("EXEC") is None, "EXEC must abort when a watched hash changed")
    a("WATCH", "m1"); a("UNWATCH"); b("SET", "m1", "x")
    a("MULTI"); a("SET", "m1", "5")
    check(a("EXEC") == ["OK"], "UNWATCH")
    a("MULTI"); a("SET", "m1", "6")
    check(a("DISCARD") == "OK" and a("GET", "m1") == b"5", "DISCARD")
    a("MULTI")
    check(a("KEYS", "*").startswith("command not supported"), "unsupported command in MULTI")
    a("SET", "m1", "7")
    check(a("EXEC").startswith("EXECABORT") and a("GET", "m1") == b"5", "EXECABORT")
    check(a("EXEC").startswith("EXEC without"), "EXEC without MULTI")
    check(a("MULTI") == "OK" and a("MULTI").startswith("MULTI calls"), "nested MULTI")
    a("DISCARD")
    # a failing command inside EXEC does not undo the others (Redis semantics)
    a("MULTI"); a("SET", "m1", "8"); a("HSET", "m1", "f", "v"); a("SET", "m2", "9")
    r = a("EXEC")
    check(r[0] == "OK" and r[1].startswith("WRONGTYPE") and r[2] == "OK", "per-command errors: %r" % r)
    a.close(); b.close()


def test_watch_concurrency(port):
    """Optimistic WATCH/MULTI increments from many connections must not lose updates."""
    c = authed(port)
    c("SET", "ctr", "0")
    c.close()
    per, nthreads, errors = 150, 8, []

    def worker():
        try:
            w = authed(port)
            done = 0
            while done < per:
                w("WATCH", "ctr")
                v = int(w("GET", "ctr"))
                w("MULTI")
                w("SET", "ctr", str(v + 1))
                if w("EXEC") is not None:
                    done += 1
            w.close()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=worker) for _ in range(nthreads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    check(not errors, "worker errors: %r" % errors)
    got = int(authed(port)("GET", "ctr"))
    check(got == per * nthreads, "lost updates: %d != %d" % (got, per * nthreads))


def test_pipeline(port):
    c = authed(port)
    frames = []
    for i in range(200):
        frames.append(b"*3\r\n$3\r\nSET\r\n$%d\r\nk%d\r\n$%d\r\nv%d\r\n" % (len(b"k%d" % i), i, len(b"v%d" % i), i))
        frames.append(b"*2\r\n$3\r\nGET\r\n$%d\r\nk%d\r\n" % (len(b"k%d" % i), i))
    c.s.sendall(b"".join(frames))
    for i in range(200):
        check(c.read() == "OK" and c.read() == b"v%d" % i, "pipelined SET/GET %d" % i)
    c.close()


def main():
    tmp = tempfile.mkdtemp(prefix="cbtree-redis-test-")
    db = os.path.join(tmp, "t.db")
    port = free_port()
    p = start(db, port)
    try:
        for t in (test_auth, test_set_options, test_hashes, test_multi, test_watch_concurrency, test_pipeline):
            t(port)
            print("ok  %s" % t.__name__)
        c = authed(port)
        c("HSET", "persist", "f", "v")
        c("SET", "persist-s", "1")
        c.close()
    finally:
        stop(p)
    p = start(db, port)
    try:
        c = authed(port)
        check(c("HGETALL", "persist") == [b"f", b"v"] and c("GET", "persist-s") == b"1", "data survives restart")
        c.close()
        print("ok  restart")
    finally:
        stop(p)
    p = start(db, port, password=None)
    try:
        c = Conn(port)
        check(c("GET", "persist-s") == b"1", "no password configured: no AUTH needed")
        check(c("AUTH", "x").startswith("AUTH <password> called without"), "AUTH without password configured")
        c.close()
        print("ok  no-auth mode")
    finally:
        stop(p)
    print("ALL CBTREE-REDIS PROTOCOL TESTS PASSED")


if __name__ == "__main__":
    main()
