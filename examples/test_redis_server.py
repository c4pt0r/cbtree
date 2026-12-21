"""Exercise SET batching over TCP with one epoll worker (make test-server)."""

import os
import resource
import select
import signal
import socket
import subprocess
import tempfile
import time
import unittest


OK = b'+OK\r\n'
EMPTY = b'-ERR key must not be empty\r\n'
LARGE = b'-ERR key exceeds maximum size for page\r\n'


def resp_set(key, value):
    return b'*3\r\n$3\r\nSET\r\n$%d\r\n%s\r\n$%d\r\n%s\r\n' % (len(key), key, len(value), value)


class ServerTest(unittest.TestCase):
    def start_server(self, binary='./cbtree-redis', *options, trace=None, fault=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.addr = sock.getsockname()
        env = os.environ.copy()
        env.pop('CBTREE_TEST_FAULT', None)
        if fault:
            env['CBTREE_TEST_FAULT'] = '1'
        # Keep Python's SIGXFSZ ignore disposition for the EFBIG test.
        self.server = subprocess.Popen([
            binary, '--threads', '1', '--port', str(self.addr[1]),
            '--db', tmp.name + '/test.db', '--page-size', '1024', *options,
        ], restore_signals=False, env=env, stderr=trace)
        self.addCleanup(self.stop_server)
        self.client = self.connect()

    def stop_server(self):
        self.server.terminate()
        try:
            self.assertEqual(self.server.wait(timeout=10), 0)
        except subprocess.TimeoutExpired:
            self.server.kill()
            self.server.wait()
            raise

    def connect(self):
        deadline = time.monotonic() + 5
        while True:
            try:
                sock = socket.create_connection(self.addr, timeout=5)
                break
            except ConnectionRefusedError:
                if self.server.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        self.addCleanup(sock.close)
        stream = sock.makefile('rb')
        self.addCleanup(stream.close)
        sock.sendall(b'PING\r\n')
        self.assertEqual(stream.readline(), b'+PONG\r\n')
        return sock, stream

    def pipeline(self, commands, expected):
        sock, stream = self.client
        sock.sendall(commands + b'PING\r\n')
        for line in (expected + b'+PONG\r\n').splitlines(keepends=True):
            self.assertEqual(stream.readline(), line)


class RedisServerTest(ServerTest):
    def test_mixed_pipeline(self):
        self.start_server()
        # 1024-byte pages allow keys up to 232 bytes. Mix inline and RESP SETs.
        key = b'k' * 232
        bad = b'SET ' + key + b'x bad\r\n'
        self.pipeline(bad + resp_set(key, b'first') + b'GET ' + key + b'\r\n',
                      LARGE + OK + b'$5\r\nfirst\r\n')
        self.pipeline(b'SET a old\r\n' + resp_set(b'', b'x') + resp_set(key, b'') + bad +
                      b'SET a last\r\nGET a\r\nGET ' + key + b'\r\n',
                      OK + EMPTY + OK + LARGE + OK + b'$4\r\nlast\r\n$0\r\n\r\n')

    def test_two_clients(self):
        trace = tempfile.TemporaryFile()
        self.addCleanup(trace.close)
        self.start_server('./fault_redis_server', trace=trace)
        clients = [self.client, self.connect()]
        # epoll may split or reorder ready sockets. Require both batch orders
        # in the trace (key lengths), but check every reply even on split runs.
        for i in range(20):
            (a, fa), (b, fb) = clients if i % 2 == 0 else clients[::-1]
            value = str(i).encode()
            self.server.send_signal(signal.SIGSTOP)
            try:
                self.assertTrue(os.WIFSTOPPED(os.waitpid(self.server.pid, os.WUNTRACED)[1]))
                for sock, _ in clients:
                    sock.sendall(b'SET a ' + value + b'\r\n' if sock is a else resp_set(b'', b'x'))
                time.sleep(0.01)
            finally:
                self.server.send_signal(signal.SIGCONT)
            # Wait for the flush before sending commands that break batching.
            self.assertTrue(select.select([a, b], [], [], 5)[0])
            for sock in (a, b):
                sock.sendall(b'PING\r\n')
            for stream, reply in ((fa, OK), (fb, EMPTY)):
                self.assertEqual(stream.readline(), reply)
                self.assertEqual(stream.readline(), b'+PONG\r\n')
            self.pipeline(b'GET a\r\n', b'$%d\r\n%s\r\n' % (len(value), value))
            orders = os.pread(trace.fileno(), 1024, 0).splitlines()
            if b'0 1' in orders and b'1 0' in orders:
                return
            if i % 2:
                clients.reverse()
        self.fail('did not see both shared SET orders: %r' % orders)

    def test_failed_retry(self):
        # Trace to a pipe: RLIMIT_FSIZE also limits writes to regular trace files.
        self.start_server('./fault_redis_server', trace=subprocess.PIPE)
        trace = self.server.stderr
        self.addCleanup(trace.close)
        os.set_blocking(trace.fileno(), False)

        def batches():
            return [line for line in (trace.read() or b'').splitlines() if line.startswith(b'batch ')]

        bad = b'SET ' + b'k' * 233 + b' bad\r\n'
        self.pipeline(resp_set(b'', b'x') + bad, EMPTY + LARGE)
        self.assertEqual(batches(), [b'batch 2'])  # no empty write

        resource.prlimit(self.server.pid, resource.RLIMIT_FSIZE, (1, 1))
        self.pipeline(b'SET a new\r\n' + resp_set(b'', b'x') + b'GET a\r\n',
                      b'-ERR I/O error\r\n' + EMPTY + b'$-1\r\n')
        self.assertEqual(batches(), [b'batch 2', b'batch 1'])

    def test_batch_errors(self):
        self.start_server('./fault_redis_server', fault=True)
        self.pipeline(b'SET a one\r\nSET b two\r\nGET a\r\nGET b\r\n',
                      b'-ERR I/O error\r\n' * 2 + b'$-1\r\n' * 2)
        # A single invalid SET needs no stats. A mixed batch does, and must
        # not acknowledge writes when the page size cannot be read.
        self.pipeline(resp_set(b'', b'x'), EMPTY)
        self.pipeline(b'SET a one\r\n' + resp_set(b'', b'x') + b'SET b two\r\nGET a\r\nGET b\r\n',
                      b'-ERR data page corrupted\r\n' * 3 + b'$-1\r\n' * 2)
        self.pipeline(b'SET a ok\r\nGET a\r\n', OK + b'$2\r\nok\r\n')


class LargeValueTest(ServerTest):
    def test_inline_value_limit(self):
        self.start_server('./cbtree-redis', '--max-buf', '1030')
        sock, _ = self.client
        sock.settimeout(90)
        sock.sendall(b'SET big ')
        chunk = b'x' * (1 << 20)
        for _ in range(1024):
            sock.sendall(chunk)
        self.pipeline(b'\r\nSET k v\r\nGET k\r\nGET big\r\n',
                      b'-ERR key+value exceeds maximum entry size for page\r\n' +
                      OK + b'$1\r\nv\r\n$-1\r\n')


if __name__ == '__main__':
    unittest.main()
