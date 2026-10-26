"""Lazy construction avoids adding transport dependencies to recording imports."""


def make_client(
    host: str,
    port: int,
    timeout_s: float,
    connect_timeout_s: float,
    *,
    compression: str | None = None,
):
    from .websocket_client_policy import WebsocketClientPolicy

    return WebsocketClientPolicy(
        host, port, timeout_s=timeout_s, connect_timeout_s=connect_timeout_s, compression=compression
    )


def check_dependencies() -> None:
    try:
        from .websocket_client_policy import WebsocketClientPolicy  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Install examples/ur3_robotiq/requirements_lingbot_remote.txt in the robot environment. "
            "The client needs msgpack and websockets>=15."
        ) from exc
