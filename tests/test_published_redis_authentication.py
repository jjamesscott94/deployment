"""The example stack must not accept unauthenticated Redis commands from the network.

docker-compose.example.yml starts redis:6.2 with no password and publishes
container port 6379. The official image turns protected mode off at build
time, then runs redis-server with no arguments. These tests start that
server and send the broker operations a remote client would send.

They fail while a non-loopback client can list, read, write, publish, or
flush without AUTH. They pass when that client can no longer do so, which
is the case after Redis is unpublished or unauthenticated commands are
rejected.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path


COMPOSE_FILE = Path(__file__).resolve().parents[1] / "docker-compose.example.yml"
REDIS_VERSION = "6.2.21"
REDIS_TARBALL_SHA256 = (
    "6383b32ba8d246f41bbbb83663381f5a5f4c4713235433cec22fc4a47e9b6d5f"
)
REDIS_TARBALL_URL = f"http://download.redis.io/releases/redis-{REDIS_VERSION}.tar.gz"
BUILD_DIR = Path(
    os.environ.get("REDIS_IMAGE_BUILD", f"/tmp/redis-{REDIS_VERSION}-image")
)
# Same edit the redis:6.2 image applies to src/config.c before compiling.
PROTECTED_MODE_DEFAULT = (
    'createBoolConfig("protected-mode", NULL, MODIFIABLE_CONFIG, '
    "server.protected_mode, 0, NULL, NULL),"
)
ATTACK_COMMANDS = (
    ("KEYS", ("KEYS", "*")),
    ("GET", ("GET", "exposure-marker")),
    ("SET", ("SET", "exposure-marker", "marker")),
    ("PUBLISH", ("PUBLISH", "research.runs", "marker")),
    ("FLUSHALL", ("FLUSHALL",)),
)
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
WILDCARD_HOSTS = {"", "0.0.0.0", "::", "0::0", "*"}


def _load_yaml():
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to read the compose file. "
            "Install it with: python3 -m pip install pyyaml"
        ) from exc
    return yaml


def _split_port_spec(raw):
    """Split a compose short port spec the way docker/go-connections nat.splitParts does."""
    text = str(raw).strip().strip("\"'")
    proto_sep = text.rfind("/")
    if proto_sep != -1 and text[proto_sep + 1 :] in {"tcp", "udp", "sctp"}:
        text = text[:proto_sep]
    parts = text.split(":")
    if len(parts) == 1:
        host_ip, host_port, container_port = "", "", parts[0]
    elif len(parts) == 2:
        host_ip, host_port, container_port = "", parts[0], parts[1]
    elif len(parts) == 3:
        host_ip, host_port, container_port = parts
    else:
        host_ip = ":".join(parts[:-2])
        host_port, container_port = parts[-2], parts[-1]
    if host_ip.startswith("[") and host_ip.endswith("]"):
        host_ip = host_ip[1:-1]
    return host_ip, host_port, container_port


def _published_bindings(service):
    bindings = []
    for entry in service.get("ports") or []:
        if isinstance(entry, dict):
            host_ip = str(entry.get("host_ip") or "")
            host_port = str(entry.get("published") or "")
            container_port = str(entry.get("target") or "")
        else:
            host_ip, host_port, container_port = _split_port_spec(entry)
        bindings.append(
            {
                "host_ip": host_ip,
                "host_port": host_port,
                "container_port": container_port,
            }
        )
    return bindings


def _is_loopback(host_ip):
    ip = (host_ip or "").lower()
    return ip in LOOPBACK_HOSTS or ip.startswith("127.")


def _is_wildcard(host_ip):
    return (host_ip or "") in WILDCARD_HOSTS


def _reachable_bindings(bindings):
    """Host publishes an attacker off the compose network can open."""
    reachable = []
    for binding in bindings:
        host_ip = binding["host_ip"]
        if _is_loopback(host_ip):
            continue
        reachable.append(binding)
    return reachable


def _service_command(service):
    command = service.get("command")
    if command is None:
        args = ["redis-server"]
    elif isinstance(command, str):
        import shlex

        args = shlex.split(command)
    elif isinstance(command, list):
        args = [str(part) for part in command]
    else:
        raise AssertionError(f"unsupported redis command type: {type(command)}")
    if args and (args[0].startswith("-") or args[0].endswith(".conf")):
        args = ["redis-server", *args]
    return args


def _non_loopback_ipv4():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Routing lookup only. TEST-NET is not a host we send data to.
        probe.connect(("192.0.2.1", 9))
        address = probe.getsockname()[0]
    finally:
        probe.close()
    if address.startswith("127."):
        raise RuntimeError("this host has no non-loopback IPv4 address")
    return address


def _redis_reply(host, port, args, timeout=3):
    payload = f"*{len(args)}\r\n".encode()
    for arg in args:
        encoded = arg.encode()
        payload += f"${len(encoded)}\r\n".encode() + encoded + b"\r\n"
    try:
        conn = socket.create_connection((host, port), timeout)
    except OSError as exc:
        return "rejected", exc.__class__.__name__
    try:
        conn.settimeout(timeout)
        conn.sendall(payload)
        data = b""
        while b"\r\n" not in data:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
    except OSError as exc:
        return "rejected", exc.__class__.__name__
    finally:
        conn.close()
    if not data:
        return "rejected", "closed"
    if data.startswith(b"-"):
        return "rejected", "error"
    return "accepted", "ok"


def _ensure_image_server():
    binary = BUILD_DIR / "src" / "redis-server"
    config_c = BUILD_DIR / "src" / "config.c"
    if binary.is_file() and config_c.is_file() and PROTECTED_MODE_DEFAULT in config_c.read_text():
        return binary
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    tarball = BUILD_DIR / f"redis-{REDIS_VERSION}.tar.gz"
    if not tarball.is_file():
        urllib.request.urlretrieve(REDIS_TARBALL_URL, tarball)
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if digest != REDIS_TARBALL_SHA256:
        raise RuntimeError("redis tarball checksum does not match redis:6.2.21")
    if not (BUILD_DIR / "src" / "server.c").is_file():
        with tarfile.open(tarball) as archive:
            archive.extractall(BUILD_DIR / "_extract")
        extracted = next((BUILD_DIR / "_extract").iterdir())
        for child in extracted.iterdir():
            destination = BUILD_DIR / child.name
            if destination.exists():
                continue
            shutil.move(str(child), destination)
    text = config_c.read_text()
    needle = (
        'createBoolConfig("protected-mode", NULL, MODIFIABLE_CONFIG, '
        "server.protected_mode, 1, NULL, NULL),"
    )
    if PROTECTED_MODE_DEFAULT not in text:
        if needle not in text:
            raise RuntimeError("redis config.c has no protected-mode default to patch")
        config_c.write_text(text.replace(needle, PROTECTED_MODE_DEFAULT, 1))
    if PROTECTED_MODE_DEFAULT not in config_c.read_text():
        raise RuntimeError("failed to apply the redis image protected-mode default")
    build = subprocess.run(
        ["make", "-j", str(os.cpu_count() or 1), "MALLOC=libc", "LDFLAGS=-no-pie", "redis-server"],
        cwd=BUILD_DIR,
        check=False,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0 or not binary.is_file():
        raise RuntimeError("redis-server build failed")
    return binary


class PublishedRedisAuthenticationTest(unittest.TestCase):
    def test_non_loopback_client_cannot_use_broker_without_auth(self):
        yaml = _load_yaml()
        document = yaml.safe_load(COMPOSE_FILE.read_text())
        service = document["services"]["langgraph-redis"]
        self.assertEqual(service["image"], "redis:6.2")
        bindings = _published_bindings(service)
        reachable = _reachable_bindings(bindings)
        if not reachable:
            for binding in bindings:
                self.assertTrue(
                    _is_loopback(binding["host_ip"]),
                    "redis is still published on a non-loopback host address",
                )
            return

        host_port = reachable[0]["host_port"] or reachable[0]["container_port"]
        self.assertTrue(host_port.isdigit(), "published redis port must be numeric")
        port = int(host_port)
        attacker = _non_loopback_ipv4()
        binary = _ensure_image_server()
        command = _service_command(service)
        self.assertEqual(command[0], "redis-server")

        with tempfile.TemporaryDirectory(prefix="redis-exposure-") as workdir:
            argv = [
                str(binary),
                *command[1:],
                "--port",
                str(port),
                "--dir",
                workdir,
                "--dbfilename",
                "dump.rdb",
                "--daemonize",
                "no",
            ]
            proc = subprocess.Popen(
                argv,
                cwd=workdir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                self._wait_until_listening(proc, port)
                if not any("protected-mode" in arg for arg in command):
                    status, _detail = _redis_reply(
                        "127.0.0.1", port, ("CONFIG", "GET", "protected-mode")
                    )
                    if status == "accepted":
                        mode = self._config_value("127.0.0.1", port, "protected-mode")
                        self.assertEqual(
                            mode,
                            "no",
                            "test server is not the redis:6.2 image default "
                            "(protected-mode compiled off)",
                        )
                accepted = []
                for name, args in ATTACK_COMMANDS:
                    status, _detail = _redis_reply(attacker, port, args)
                    if status == "accepted":
                        accepted.append(name)
                self.assertEqual(
                    accepted,
                    [],
                    "unauthenticated non-loopback client ran Redis commands "
                    f"on {attacker}:{port}: {', '.join(accepted)}",
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    def _wait_until_listening(self, proc, port):
        deadline = time.time() + 10
        while time.time() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read().decode(errors="replace")
                self.fail(f"redis-server exited before listening: {stderr[-500:]}")
            status, detail = _redis_reply("127.0.0.1", port, ("PING",))
            if status == "accepted" or detail == "error":
                return
            time.sleep(0.05)
        self.fail("redis-server did not accept a loopback connection")

    def _config_value(self, host, port, name):
        payload = f"*3\r\n$6\r\nCONFIG\r\n$3\r\nGET\r\n${len(name)}\r\n{name}\r\n".encode()
        conn = socket.create_connection((host, port), 3)
        try:
            conn.sendall(payload)
            data = conn.recv(4096)
        finally:
            conn.close()
        # Bulk array: *2 / $n / name / $n / value. The value is the last line.
        lines = data.split(b"\r\n")
        values = [line for line in lines if line and not line.startswith(b"$") and not line.startswith(b"*")]
        self.assertGreaterEqual(len(values), 2)
        return values[-1].decode()


if __name__ == "__main__":
    unittest.main()
