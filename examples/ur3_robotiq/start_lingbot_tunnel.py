"""Check the target from the SSH environment, then keep a local forward in the foreground."""

import argparse
import shlex
import subprocess
import sys


def build_commands(args) -> tuple[list[str], list[str]]:
    destination = f"{args.ssh_user}@{args.ssh_host}"
    remote_host = args.remote_host.strip("[]")
    probe = """import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
print('SSH environment:', socket.gethostname(), 'target:', host, port, flush=True)
try:
    with socket.create_connection((host, port), timeout=5):
        pass
except OSError as exc:
    print('Remote target unavailable:', exc, file=sys.stderr)
    print('Start the inference service in this environment, or set --remote-host/--remote-port '
          'to the service address reachable from here.', file=sys.stderr)
    sys.exit(2)
print('Remote TCP target reachable. Verify WebSocket metadata with --connection_check_only=true.')
"""
    ssh = [
        "ssh",
        "-p",
        str(args.ssh_port),
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
    ]
    # SSH sends one shell command. Quote each token, including the Python source and host.
    remote_command = shlex.join(["python3", "-c", probe, remote_host, str(args.remote_port)])
    check = [*ssh, destination, remote_command]
    forwarding_host = f"[{remote_host}]" if ":" in remote_host else remote_host
    forward = f"127.0.0.1:{args.local_port}:{forwarding_host}:{args.remote_port}"
    tunnel = [*ssh, "-o", "ExitOnForwardFailure=yes", "-N", "-L", forward, destination]
    return check, tunnel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", default="183.147.142.40")
    parser.add_argument("--ssh-port", type=int, default=30044)
    parser.add_argument("--ssh-user", default="teamA")
    parser.add_argument("--remote-host", default="127.0.0.1")
    parser.add_argument("--remote-port", type=int, default=8006)
    parser.add_argument("--local-port", type=int, default=8006)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for port in (args.ssh_port, args.remote_port, args.local_port):
        if not 1 <= port <= 65535:
            parser.error("All ports must be in 1..65535.")
    for value in (args.ssh_host, args.ssh_user, args.remote_host):
        if not value or value.startswith("-") or "\n" in value or "\r" in value:
            parser.error("Invalid SSH user or host.")
    check, tunnel = build_commands(args)
    try:
        result = subprocess.run(check, check=False)
        if result.returncode:
            print("SSH/远端端口检查未通过；未建立隧道。请核对上方的 SSH 环境和目标地址。", file=sys.stderr)
            return result.returncode
        if args.check_only:
            return 0
        print(
            f"启动隧道：本机 127.0.0.1:{args.local_port} -> SSH 环境内 {args.remote_host}:{args.remote_port}"
        )
        print("保持此终端运行；另一个终端执行 connection_check_only，再执行 dry-run。", flush=True)
        return subprocess.run(tunnel, check=False).returncode
    except KeyboardInterrupt:
        return 130
    except FileNotFoundError:
        print("没有找到 ssh，请先安装 OpenSSH 客户端。", file=sys.stderr)
        return 127


if __name__ == "__main__":
    raise SystemExit(main())
