import logging, argparse
import time, os
import uuid
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from . import msgpack_numpy


class WebsocketClientPolicy:
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = 10093,
        api_key: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        # 0.0.0.0 cannot be used as a connection target, here default 127.0.0.1
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._session_id = session_id or f"client-{uuid.uuid4().hex}"
        self._episode_id = f"episode-{uuid.uuid4().hex}"
        self._next_decision_id = 0
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self, timeout: float = 300) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        start_time = time.time()
        
        for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(k, None)
        
        while True:
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Failed to connect to server within {timeout} seconds")
            
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    open_timeout=150,
                    ping_interval=20,
                    ping_timeout=20,
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logging.info(f"Still waiting for server {self._uri} ...")
                time.sleep(2)

    def close(self) -> None:
        try:
            self._exchange(
                {
                    "type": "close",
                    "request_id": uuid.uuid4().hex,
                    "session_id": self._session_id,
                }
            )
        except Exception:
            # The connection itself still needs to be closed if the server is
            # old or has already disappeared.
            pass
        try:
            self._ws.close()
        except Exception:
            pass

    def _exchange(self, message: Dict) -> Dict:
        self._ws.send(self._packer.pack(message))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def reset(self, episode_id: Optional[str] = None) -> Dict:
        """Reset server-side TTT state and start a new trajectory."""
        self._episode_id = episode_id or f"episode-{uuid.uuid4().hex}"
        self._next_decision_id = 0
        response = self._exchange(
            {
                "type": "reset",
                "request_id": uuid.uuid4().hex,
                "session_id": self._session_id,
                "episode_id": self._episode_id,
            }
        )
        if not response.get("ok", False):
            # This keeps a new client usable with a pre-reset server.  The
            # episode id still accompanies subsequent inference messages.
            logging.warning("Inference server did not accept reset: %s", response)
        return response

    @override
    def predict_action(
        self,
        query_info: Dict,
        *,
        episode_id: Optional[str] = None,
        decision_id: Optional[str | int] = None,
        request_id: Optional[str] = None,
    ) -> Dict:
        # Keep policy inputs flat so this client also works with the previous
        # websocket server.  New protocol fields are ignored by old framework
        # predict_action implementations via **kwargs.
        message = dict(query_info)
        message["type"] = "predict_action"
        message["request_id"] = request_id or uuid.uuid4().hex
        message["session_id"] = self._session_id
        if episode_id is not None:
            self._episode_id = str(episode_id)
        message["episode_id"] = self._episode_id

        chosen_decision_id = (
            self._next_decision_id if decision_id is None else decision_id
        )
        message["decision_id"] = chosen_decision_id
        response = self._exchange(message)
        if response.get("ok", True) and decision_id is None:
            self._next_decision_id += 1
        return response

