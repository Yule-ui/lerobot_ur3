"""LingBot WebsocketClientPolicy protocol with bounded waits and explicit cleanup.

Adapted from Robbyant/lingbot-vla-v2/deploy/websocket_client_policy.py.
Only the inference worker may use this connection; there is one request in flight.
"""

import threading

from websockets.extensions.permessage_deflate import ClientPerMessageDeflateFactory
from websockets.sync.client import connect

from .connection import endpoint_uri, explain_connection_error
from .msgpack_numpy import Packer, unpackb


class WebsocketClientPolicy:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8006,
        *,
        timeout_s: float = 5.0,
        connect_timeout_s: float = 5.0,
        compression: str | None = None,
    ) -> None:
        if compression not in (None, "deflate"):
            raise ValueError("compression must be null or 'deflate'.")
        self._owner = threading.get_ident()
        self._timeout_s = timeout_s
        self._packer = Packer()
        endpoint = endpoint_uri(host, port)
        # Lossless compression runs on the networking thread, never the robot loop.
        extensions = (
            [ClientPerMessageDeflateFactory(compress_settings={"level": 3, "memLevel": 5})]
            if compression == "deflate"
            else None
        )
        try:
            self._ws = connect(
                endpoint,
                compression=None,
                extensions=extensions,
                max_size=16 * 1024 * 1024,
                proxy=None,
                open_timeout=connect_timeout_s,
                close_timeout=1.0,
                ping_interval=20.0,
                # The server runs inference synchronously in its event loop.
                # Cold compilation can block pong handling for as long as the
                # allowed request; don't let keepalive cut that request short.
                ping_timeout=max(20.0, timeout_s),
            )
        except Exception as exc:
            raise explain_connection_error(exc, endpoint, "handshake") from exc
        # Bound socket writes too; recv(timeout=...) alone doesn't bound send().
        self._ws.socket.settimeout(timeout_s)
        # Metadata is the first server message, before reset or infer.
        try:
            self._server_metadata = self._receive()
        except Exception as exc:
            self._ws.close()
            raise explain_connection_error(exc, endpoint, "metadata") from exc

    def _check_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("Only the inference worker may use the WebSocket connection.")

    def _receive(self) -> dict:
        response = self._ws.recv(timeout=self._timeout_s)
        if isinstance(response, str):
            raise RuntimeError(f"LingBot server error: {response}")
        result = unpackb(response)
        if not isinstance(result, dict):
            raise ValueError("LingBot response must be a dictionary.")
        return result

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def infer(self, obs: dict) -> dict:
        self._check_owner()
        self._ws.send(self._packer.pack(obs))
        return self._receive()

    def reset(self, robo_name: str) -> None:
        self.infer({"reset": True, "robo_name": robo_name})

    def close(self) -> None:
        self._check_owner()
        self._ws.close()
