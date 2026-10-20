# ZMQ version adapted for gr00t_wbc integration.

import logging
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import zmq

from . import msgpack_numpy


@dataclass
class EndpointHandler:
    """Handler for a server endpoint."""
    handler: Callable
    requires_input: bool = True


@dataclass
class RolloutSession:
    """Server-local state for one robot rollout.

    ``ttt_states`` contains GPU tensors and must never be included in a network
    response.  The small response cache makes inference idempotent when a REQ
    is retried with the same decision id.
    """

    episode_id: str | None = None
    ttt_states: Any = None
    batch_size: int | None = None
    decisions: OrderedDict[str, dict] | None = None

    def __post_init__(self) -> None:
        if self.decisions is None:
            self.decisions = OrderedDict()


class ZmqPolicyServer:
    """Serves a policy using the ZMQ REQ/REP pattern.

    This is a ZMQ-based alternative to WebsocketPolicyServer, providing
    compatibility with gr00t_wbc's inference client pattern.

    Usage:
        policy = YourPolicyClass()
        server = ZmqPolicyServer(policy, host="0.0.0.0", port=5556)
        server.run()
    """

    def __init__(
        self,
        policy,
        host: str = "*",
        port: int = 5556,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self.running = True
        self._rollout_sessions: dict[str, RolloutSession] = {}
        self._max_cached_decisions = 64

        # Initialize ZMQ context and socket
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{host}:{port}")

        # Register default endpoints
        self._endpoints: dict[str, EndpointHandler] = {}
        self.register_endpoint("ping", self._handle_ping, requires_input=False)
        self.register_endpoint("get_action", self._handle_inference, requires_input=True)
        self.register_endpoint("predict_action", self._handle_inference, requires_input=True)
        self.register_endpoint("reset", self._handle_reset, requires_input=True)
        self.register_endpoint("close", self._handle_close, requires_input=True)
        self.register_endpoint("kill", self._kill_server, requires_input=False)
        self.register_endpoint("get_metadata", self._get_metadata, requires_input=False)

    def register_endpoint(self, name: str, handler: Callable, requires_input: bool = True):
        """Register a new endpoint handler."""
        self._endpoints[name] = EndpointHandler(handler, requires_input)

    def _handle_ping(self) -> dict:
        """Handle ping request."""
        return {"status": "ok", "ok": True, "message": "Server is running"}

    def _kill_server(self) -> dict:
        """Handle kill request."""
        self._rollout_sessions.clear()
        self.running = False
        return {"status": "ok", "ok": True, "message": "Server shutting down"}

    def _get_metadata(self) -> dict:
        """Return server metadata."""
        return {"status": "ok", "ok": True, "data": self._metadata}

    @staticmethod
    def _session_id(data: dict) -> str:
        # Existing clients do not send a session id.  They continue to work via
        # one well-known default session and may reset it with an empty payload.
        return str(data.get("session_id", "__default__"))

    def _handle_reset(self, data: dict) -> dict:
        """Start a fresh episode from learned W0 for one rollout session."""
        session_id = self._session_id(data)
        episode_id = data.get("episode_id")
        self._rollout_sessions[session_id] = RolloutSession(
            episode_id=None if episode_id is None else str(episode_id)
        )
        return {
            "status": "ok",
            "ok": True,
            "type": "reset_result",
            "data": {"session_id": session_id, "episode_id": episode_id},
        }

    def _handle_close(self, data: dict) -> dict:
        """Release all GPU fast weights owned by one rollout session."""
        session_id = self._session_id(data)
        existed = self._rollout_sessions.pop(session_id, None) is not None
        return {
            "status": "ok",
            "ok": True,
            "type": "close_result",
            "data": {"session_id": session_id, "existed": existed},
        }

    def _get_rollout_session(self, data: dict) -> tuple[str, RolloutSession]:
        session_id = self._session_id(data)
        episode = data.get("episode_id")
        episode_id = None if episode is None else str(episode)
        session = self._rollout_sessions.get(session_id)
        if session is None:
            session = RolloutSession(episode_id=episode_id)
            self._rollout_sessions[session_id] = session
        elif episode_id is not None and episode_id != session.episode_id:
            # A new episode on the same robot/session must start from learned W0.
            session = RolloutSession(episode_id=episode_id)
            self._rollout_sessions[session_id] = session
            logging.info(
                "Reset TTT rollout state for session %s at episode %s",
                session_id,
                episode_id,
            )
        return session_id, session

    @staticmethod
    def _split_policy_result(result: Any) -> tuple[dict, Any]:
        if isinstance(result, tuple) and len(result) == 2:
            output, next_ttt_states = result
        else:
            # Compatibility with policies that do not implement persistent TTT.
            output, next_ttt_states = result, None
        if not isinstance(output, dict):
            raise TypeError(
                "policy.predict_action() must return a dict or "
                "(dict, next_ttt_states)"
            )
        return output, next_ttt_states

    def _handle_inference(self, data: dict) -> dict:
        """Run one robot decision and atomically commit its TTT fast weights."""
        try:
            if not isinstance(data, dict):
                raise TypeError(f"Inference data must be a dict, got {type(data)!r}")

            session_id, session = self._get_rollout_session(data)
            decision = data.get("decision_id")
            decision_id = None if decision is None else str(decision)
            if decision_id is not None and decision_id in session.decisions:
                return session.decisions[decision_id]

            policy_inputs = {
                key: value
                for key, value in data.items()
                if key not in {
                    "session_id",
                    "episode_id",
                    "decision_id",
                    "ttt_states",
                    "return_ttt_states",
                }
            }
            examples = policy_inputs.get("examples")
            batch_size = len(examples) if isinstance(examples, list) else None
            if (
                session.ttt_states is not None
                and batch_size is not None
                and session.batch_size is not None
                and batch_size != session.batch_size
            ):
                raise ValueError(
                    f"Session {session_id!r} changed batch size from "
                    f"{session.batch_size} to {batch_size}; reset the rollout first"
                )

            result = self._policy.predict_action(
                **policy_inputs,
                ttt_states=session.ttt_states,
                return_ttt_states=True,
            )
            output, next_ttt_states = self._split_policy_result(result)
            response = {
                "status": "ok",
                "ok": True,
                "type": "inference_result",
                "data": output,
            }

            # Validate the complete transport payload before committing W.  A
            # serialization failure must leave the previous state untouched.
            msgpack_numpy.packb(response)

            # Commit only after inference and response validation both succeed.
            session.ttt_states = next_ttt_states
            if batch_size is not None:
                session.batch_size = batch_size
            if decision_id is not None:
                session.decisions[decision_id] = response
                session.decisions.move_to_end(decision_id)
                while len(session.decisions) > self._max_cached_decisions:
                    session.decisions.popitem(last=False)

            return response
        except Exception as e:
            logging.exception("Policy inference error")
            return {
                "status": "error",
                "ok": False,
                "type": "inference_result",
                "error": {
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                },
            }

    def run(self):
        """Main server loop."""
        addr = self.socket.getsockopt_string(zmq.LAST_ENDPOINT)
        logging.info(f"ZMQ Server is ready and listening on {addr}")
        print(f"ZMQ Server is ready and listening on {addr}")
        print(
            f"[ZmqPolicyServer] unpackb={msgpack_numpy.unpackb} "
            f"keywords={getattr(msgpack_numpy.unpackb, 'keywords', None)}"
        )

        while self.running:
            try:
                # Receive request
                message = self.socket.recv()
                request = msgpack_numpy.unpackb(message)

                # Extract endpoint (default to "get_action")
                endpoint = request.get("endpoint", "get_action")

                # Route to handler
                if endpoint not in self._endpoints:
                    result = {
                        "status": "error",
                        "ok": False,
                        "error": {"message": f"Unknown endpoint: {endpoint}"},
                    }
                else:
                    handler = self._endpoints[endpoint]
                    if handler.requires_input:
                        data = request.get("data", {})
                        result = handler.handler(data)
                    else:
                        result = handler.handler()

                # Send response
                self.socket.send(msgpack_numpy.packb(result))

            except Exception as e:
                logging.exception(f"Error in ZMQ server: {e}")
                error_response = {
                    "status": "error",
                    "ok": False,
                    "error": {
                        "message": str(e),
                        "traceback": traceback.format_exc(),
                    },
                }
                try:
                    self.socket.send(msgpack_numpy.packb(error_response))
                except Exception:
                    pass

        # Cleanup
        self.socket.close()
        self.context.term()
        logging.info("ZMQ Server shutdown complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    raise NotImplementedError(
        "This module is not intended to be run directly. "
        "Use server_policy_zmq.py instead."
    )
