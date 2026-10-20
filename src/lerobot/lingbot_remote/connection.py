"""Connection diagnosis and bounded startup checks without touching robot hardware."""

import errno
import logging
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)


class RemoteConnectionError(ConnectionError):
    def __init__(self, endpoint: str, category: str, detail: str, hint: str):
        self.endpoint = endpoint
        self.category = category
        self.detail = detail
        self.hint = hint
        super().__init__(f"{endpoint}: {detail}；{hint}")

    def as_dict(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "category": self.category,
            "detail": self.detail,
            "hint": self.hint,
        }


def endpoint_uri(host: str, port: int) -> str:
    # Bare IPv6 addresses need brackets in a WebSocket URI.
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"ws://{host}:{port}"


def explain_connection_error(exc: Exception, endpoint: str, phase: str) -> RemoteConnectionError:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(exc, RemoteConnectionError):
        return exc
    if isinstance(exc, ConnectionRefusedError) or getattr(exc, "errno", None) == errno.ECONNREFUSED:
        category = "connection_refused"
        hint = "目标端口未监听。若使用 SSH 隧道，先确认本机隧道已建立并核对远端服务端口"
    elif status is not None:
        category = "http_status"
        hint = f"握手返回 HTTP {status}，请确认该端口提供 LingBot WebSocket 服务而非普通 HTTP 页面"
    elif "valid HTTP response" in str(exc) or type(exc).__name__ == "InvalidMessage":
        category = "invalid_handshake"
        hint = (
            "连接在 WebSocket 握手完成前被关闭。若 SSH 同时报 open failed / Connection refused，"
            "请检查 SSH 登录环境内 -L 目标地址的端口是否监听；服务可能未启动或在另一容器"
        )
    elif isinstance(exc, TimeoutError):
        category = "timeout"
        hint = f"{phase}超时。检查服务是否启动完成、隧道目标地址及网络连通性"
    elif phase == "metadata":
        category = "metadata_failed"
        hint = "WebSocket 已连接，但服务端 metadata 不可用；检查服务日志和 MsgPack 协议版本"
    else:
        category = "connection_failed"
        hint = "检查服务监听地址、SSH 隧道目标和端口；客户端无法启动远端未监听的服务"
    return RemoteConnectionError(endpoint, category, f"{type(exc).__name__}: {exc}", hint)


def wait_for_service(
    host: str,
    port: int,
    *,
    timeout_s: float = 5.0,
    connect_timeout_s: float = 5.0,
    startup_timeout_s: float = 30.0,
    check_once: bool = False,
    client_factory: Callable | None = None,
    emit: Callable = lambda *args, **kwargs: None,
) -> dict:
    """Verify the actual WebSocket handshake and metadata, not just a TCP listener."""
    if client_factory is None:
        from .client import make_client

        client_factory = make_client
    endpoint = endpoint_uri(host, port)
    deadline = time.monotonic() + startup_timeout_s
    attempts = 0
    retry_delay = 1.0
    while True:
        attempts += 1
        client = None
        remaining = max(0.1, deadline - time.monotonic())
        try:
            client = client_factory(
                host,
                port,
                min(timeout_s, remaining / 2),
                min(connect_timeout_s, remaining / 2),
            )
            metadata = client.get_server_metadata()
            emit("service_ready", endpoint=endpoint, attempts=attempts, metadata=metadata)
            logger.info("LingBot WebSocket and metadata verified at %s", endpoint)
            return metadata
        except Exception as exc:
            error = explain_connection_error(exc, endpoint, "连接检查")
            remaining = deadline - time.monotonic()
            emit("connection_check_failed", attempts=attempts, **error.as_dict())
            if check_once or remaining <= 0:
                if error is exc:
                    raise
                raise error from exc
            delay = min(retry_delay, remaining)
            logger.warning("LingBot 启动连接检查失败，%.1f 秒后重试：%s", delay, error)
            time.sleep(delay)
            if time.monotonic() >= deadline:
                if error is exc:
                    raise
                raise error from exc
            retry_delay = min(retry_delay * 2, 10.0)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    logger.debug("Error closing connection check", exc_info=True)
