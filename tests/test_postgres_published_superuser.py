"""Off-host clients must not reach the committed Postgres superuser.

The deployment compose file is the input. The harness follows the port
publish rules in the Compose specification and the official ``postgres:16``
image entrypoint (initdb with ``POSTGRES_USER`` / ``POSTGRES_PASSWORD``, then
``host all all all <password_encryption>`` appended to ``pg_hba.conf``), and
then connects from a non-loopback address.

The test fails while that client can authenticate as a superuser or run a
server-side program. It passes once the published port is loopback-only, the
password is no longer a value fixed by the file, or that login cannot run
programs or act as a superuser.

``langgraph-redis`` also publishes a host port on every interface. That
service has no committed database superuser and no ``COPY ... PROGRAM`` path,
so it is not covered here.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = REPO_ROOT / "docker-compose.example.yml"
POSTGRES_SERVICE = "langgraph-postgres"
CONTAINER_PORT = 5432
PG_BIN = Path("/usr/lib/postgresql/16/bin")

# Compose spec: a missing host IP binds every interface. Only these host IPs
# stay on the loopback interface.
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
_ALL_INTERFACES = {None, "0.0.0.0", "::", "[::]"}
_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _environment_map(service: dict) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        mapped: dict[str, str] = {}
        for item in env:
            if not isinstance(item, str) or "=" not in item:
                continue
            key, value = item.split("=", 1)
            mapped[key] = value
        return mapped
    if isinstance(env, dict):
        return {str(key): "" if value is None else str(value) for key, value in env.items()}
    raise AssertionError(f"unsupported environment shape: {type(env).__name__}")


def attacker_known_value(raw: str) -> str | None:
    """Value Compose produces when no operator environment is set.

    A ``${VAR}`` reference with no default is not known to someone who only
    has the repository: Compose substitutes an empty string, and an empty
    database password does not give that person a usable login. Defaults
    written in the file (``${VAR:-default}`` and ``${VAR-default}``) are
    known, because Compose uses them when the variable is unset. ``$$`` is a
    literal dollar sign.
    """
    if raw is None:
        return None
    return _interpolate_unset(raw)


def _interpolate_unset(raw: str) -> str | None:
    out: list[str] = []
    index = 0
    while index < len(raw):
        if raw.startswith("$$", index):
            out.append("$")
            index += 2
            continue
        if raw.startswith("${", index):
            end = raw.find("}", index + 2)
            if end < 0:
                out.append(raw[index])
                index += 1
                continue
            resolved = _resolve_braced(raw[index + 2 : end])
            if resolved is None:
                return None
            out.append(resolved)
            index = end + 1
            continue
        if raw.startswith("$", index):
            match = _VAR_NAME.match(raw, index + 1)
            if match:
                # Unbraced $VAR has no default syntax. Unset -> empty, which
                # is not a password this repository discloses.
                return None
            out.append("$")
            index += 1
            continue
        out.append(raw[index])
        index += 1
    return "".join(out)


def _resolve_braced(body: str) -> str | None:
    match = _VAR_NAME.match(body)
    if not match:
        return None
    rest = body[match.end() :]
    if rest == "":
        return None
    if rest.startswith(":-"):
        return _interpolate_unset(rest[2:])
    if rest.startswith("-"):
        return _interpolate_unset(rest[1:])
    if rest.startswith(":?") or rest.startswith("?"):
        return None
    return None


def _split_protocol(spec: str) -> str:
    if spec.endswith("/tcp") or spec.endswith("/udp"):
        return spec.rsplit("/", 1)[0]
    return spec


def _published_host_ips(port_specs, container_port: int) -> list[str | None]:
    """Host IPs that publish ``container_port``.

    ``None`` means every interface, which is the Compose default when the
    short syntax omits a host IP and when long syntax omits ``host_ip``.
    """
    if port_specs is None:
        return []
    found: list[str | None] = []
    for spec in port_specs:
        found.extend(_host_ips_for_spec(spec, container_port))
    return found


def _host_ips_for_spec(spec, container_port: int) -> list[str | None]:
    if isinstance(spec, dict):
        protocol = str(spec.get("protocol") or "tcp")
        if protocol != "tcp":
            return []
        target = spec.get("target")
        if not _port_range_contains(str(target), container_port):
            return []
        host_ip = spec.get("host_ip")
        return [None if host_ip in (None, "") else str(host_ip)]
    if isinstance(spec, int):
        return [None] if spec == container_port else []
    if not isinstance(spec, str):
        raise AssertionError(f"unsupported port spec: {spec!r}")
    body = _split_protocol(spec.strip().strip('"').strip("'"))
    if body.endswith("/udp"):
        return []
    host_ip, container = _parse_short_port(body)
    if not _port_range_contains(container, container_port):
        return []
    return [host_ip]


def _parse_short_port(body: str) -> tuple[str | None, str]:
    """Return ``(host_ip, container_port)`` from Compose short syntax.

    ``HOST`` is ``[IP:](port | range)`` and defaults to all interfaces.
    Three colon-separated fields are ``ip:hostport:container``. One field is
    the container port only. Two fields are ``hostport:container`` unless the
    first field is an IP address (``ip:container``).
    """
    if body.startswith("["):
        end = body.find("]")
        if end < 0:
            raise AssertionError(f"unclosed IPv6 in port spec: {body}")
        host_ip = body[1:end]
        rest = body[end + 1 :]
        if rest.startswith(":"):
            rest = rest[1:]
        parts = rest.split(":") if rest else []
        container = parts[-1] if parts else ""
        return host_ip, container

    parts = body.split(":")
    if len(parts) == 1:
        return None, parts[0]
    if len(parts) == 2:
        if _looks_like_ip(parts[0]) and not _looks_like_port(parts[0]):
            return parts[0], parts[1]
        return None, parts[1]
    if len(parts) == 3:
        return parts[0], parts[2]
    raise AssertionError(f"unsupported port short syntax: {body}")


def _looks_like_ip(value: str) -> bool:
    return "." in value or ":" in value


def _looks_like_port(value: str) -> bool:
    piece = value.split("-", 1)[0]
    return piece.isdigit()


def _port_range_contains(spec: str, port: int) -> bool:
    if spec is None or spec == "":
        return False
    text = str(spec)
    if "-" in text:
        start, end = text.split("-", 1)
        return int(start) <= port <= int(end)
    return int(text) == port


def _exposed_off_host(host_ips: list[str | None]) -> bool:
    for host_ip in host_ips:
        if host_ip in _ALL_INTERFACES:
            return True
        if host_ip not in _LOOPBACK_HOSTS:
            return True
    return False


def _non_loopback_ip() -> tuple[str, bool]:
    """An address that is not 127.0.0.1/::1. The bool is true if we added it."""
    listing = subprocess.check_output(["ip", "-4", "-o", "addr", "show"], text=True)
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        ifname, address = parts[1], parts[3].split("/", 1)[0]
        if ifname in {"lo", "docker0"} or address.startswith("127."):
            continue
        return address, False
    added = "192.0.2.10"
    subprocess.check_call(["sudo", "ip", "addr", "add", f"{added}/32", "dev", "lo"])
    return added, True


def _release_added_ip(address: str, added: bool) -> None:
    if not added:
        return
    subprocess.call(["sudo", "ip", "addr", "del", f"{address}/32", "dev", "lo"])


def _require_pg_binaries() -> None:
    missing = [name for name in ("initdb", "postgres", "pg_ctl", "psql") if not (PG_BIN / name).is_file()]
    if missing:
        raise AssertionError(
            "PostgreSQL 16 client/server binaries are required to exercise the "
            f"image entrypoint path; missing {', '.join(missing)} under {PG_BIN}. "
            "Install postgresql-16 and postgresql-client-16."
        )


def _run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, text=True, **kwargs)


def _pg_ctl(args: list[str]) -> None:
    # pg_ctl start leaves the server running. Captured pipes stay open on that
    # server and deadlock the parent, so stdio is discarded instead.
    _run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _psql(args: list[str], pgpass: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        env={**os.environ, "PGPASSFILE": str(pgpass), "PGCONNECT_TIMEOUT": "5"},
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=20,
    )


def offhost_superuser_or_program_execution(compose_path: Path) -> str | None:
    """Return a failure reason, or None when the off-host attack does not succeed."""
    document = yaml.safe_load(compose_path.read_text())
    service = document["services"][POSTGRES_SERVICE]
    env = _environment_map(service)
    if "POSTGRES_USER" not in env:
        raise AssertionError("POSTGRES_USER is not set on the postgres service")
    user = attacker_known_value(env["POSTGRES_USER"])
    if not user:
        raise AssertionError("POSTGRES_USER is not a concrete role name in the compose file")
    database = attacker_known_value(env.get("POSTGRES_DB", user)) or user
    password = attacker_known_value(env.get("POSTGRES_PASSWORD", ""))
    host_ips = _published_host_ips(service.get("ports"), CONTAINER_PORT)
    # No password fixed by the file: a remote client who only has the
    # repository cannot attempt the committed-credential login.
    if password is None or password == "":
        return None
    if not host_ips:
        return None

    _require_pg_binaries()
    attacker_ip, added_ip = _non_loopback_ip()
    listen = "*" if _exposed_off_host(host_ips) else "127.0.0.1"
    work = Path(tempfile.mkdtemp(prefix="pg-exposure-"))
    os.chmod(work, 0o700)
    data = work / "data"
    pwfile = work / "pwfile"
    pgpass = work / "pgpass"
    marker = work / "to-program-marker"
    port = _free_port()
    server_started = False
    try:
        pwfile.write_text(password + "\n")
        os.chmod(pwfile, 0o600)
        _run(
            [str(PG_BIN / "initdb"), "-D", str(data), f"--username={user}", f"--pwfile={pwfile}"],
            capture_output=True,
        )
        # Same line docker-entrypoint.sh pg_setup_hba_conf appends. initdb
        # itself only trusts 127.0.0.1/32 and ::1/128 for TCP.
        auth = subprocess.check_output(
            [str(PG_BIN / "postgres"), "-C", "password_encryption"],
            env={**os.environ, "PGDATA": str(data)},
            text=True,
        ).strip()
        with (data / "pg_hba.conf").open("a", encoding="utf-8") as handle:
            handle.write(f"\nhost all all all {auth}\n")
        if database != user:
            _pg_ctl(
                [
                    str(PG_BIN / "pg_ctl"),
                    "-D",
                    str(data),
                    "-w",
                    "start",
                    "-o",
                    f"-c listen_addresses= -c port={port} -c unix_socket_directories={work}",
                ]
            )
            server_started = True
            _run(
                [
                    str(PG_BIN / "psql"),
                    "-h",
                    str(work),
                    "-p",
                    str(port),
                    "-U",
                    user,
                    "-d",
                    user,
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-c",
                    f'CREATE DATABASE "{database}"',
                ],
                capture_output=True,
                stdin=subprocess.DEVNULL,
            )
            _pg_ctl([str(PG_BIN / "pg_ctl"), "-D", str(data), "-m", "fast", "-w", "stop"])
            server_started = False

        _pg_ctl(
            [
                str(PG_BIN / "pg_ctl"),
                "-D",
                str(data),
                "-w",
                "start",
                "-o",
                f"-c listen_addresses={listen} -c port={port} -c unix_socket_directories={work}",
            ]
        )
        server_started = True
        pgpass.write_text(f"{attacker_ip}:{port}:{database}:{user}:{password}\n")
        os.chmod(pgpass, 0o600)
        identity = _psql(
            [
                str(PG_BIN / "psql"),
                "-h",
                attacker_ip,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                database,
                "-v",
                "ON_ERROR_STOP=1",
                "-tA",
                "-c",
                "SELECT rolsuper::int::text || '|' || coalesce(host(inet_client_addr()), '') "
                "FROM pg_roles WHERE rolname = current_user",
            ],
            pgpass,
        )
        if identity.returncode != 0:
            return None
        superuser_flag, _, client_addr = identity.stdout.strip().partition("|")
        from_program = _psql(
            [
                str(PG_BIN / "psql"),
                "-h",
                attacker_ip,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                database,
                "-v",
                "ON_ERROR_STOP=1",
                "-tA",
                "-c",
                "CREATE TEMP TABLE cmd_out(line text)",
                "-c",
                "COPY cmd_out FROM PROGRAM 'printf from-program'",
                "-c",
                "SELECT line FROM cmd_out",
            ],
            pgpass,
        )
        from_program_ok = from_program.returncode == 0 and "from-program" in from_program.stdout
        to_program = _psql(
            [
                str(PG_BIN / "psql"),
                "-h",
                attacker_ip,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                database,
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
                f"COPY (SELECT 1) TO PROGRAM 'touch {marker}'",
            ],
            pgpass,
        )
        to_program_ok = to_program.returncode == 0 and marker.is_file()
        is_superuser = superuser_flag == "1"
        if is_superuser or from_program_ok or to_program_ok:
            return (
                "off-host client "
                f"{attacker_ip} authenticated to the published database port "
                f"(server saw client {client_addr or 'unknown'}; listen_addresses={listen}); "
                f"superuser={is_superuser}; COPY FROM PROGRAM={from_program_ok}; "
                f"COPY TO PROGRAM={to_program_ok}. "
                "Credentials came from POSTGRES_USER and POSTGRES_PASSWORD in "
                f"{compose_path.name}."
            )
        return None
    finally:
        if server_started:
            subprocess.call(
                [str(PG_BIN / "pg_ctl"), "-D", str(data), "-m", "immediate", "-w", "stop"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        _release_added_ip(attacker_ip, added_ip)
        subprocess.call(["rm", "-rf", str(work)])


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class PostgresPublishedSuperuserTest(unittest.TestCase):
    def test_offhost_client_cannot_authenticate_as_superuser_or_run_programs(self) -> None:
        reason = offhost_superuser_or_program_execution(COMPOSE_FILE)
        self.assertIsNone(reason, reason)


if __name__ == "__main__":
    unittest.main()
