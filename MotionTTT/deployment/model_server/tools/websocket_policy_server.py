import asyncio
import logging
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import websockets
import websockets.asyncio.server
import websockets.frames

from . import msgpack_numpy


@dataclass
class RolloutSession:
    """GPU-resident TTT state and retry cache for one robot rollout."""

    episode_id: str | None = None
    ttt_states: Any = None
    batch_size: int | None = None
    decisions: OrderedDict[str, dict] | None = None

    def __post_init__(self) -> None:
        if self.decisions is None:
            self.decisions = OrderedDict()


class WebsocketPolicyServer:
    """Serve policy inference while keeping TTT fast weights server-side.

    Flat inference messages from existing clients remain supported. New
    clients may also provide session_id, episode_id and decision_id at the top
    level. A changed episode id resets the session to learned W0, and a
    repeated decision id returns the cached action without advancing W.
    """

    def __init__(
        self,
        policy,
        host: str = "0.0.0.0",
        port: int = 10093,
        idle_timeout: int = -1,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._idle_timeout = idle_timeout
        self._last_active = time.time()
        self._rollout_sessions: dict[str, RolloutSession] = {}
        self._max_cached_decisions = 64
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            if self._idle_timeout > 0:
                await self._idle_watchdog(server)
            else:
                await server.serve_forever()

    async def _idle_watchdog(self, server):
        while True:
            await asyncio.sleep(5)
            if time.time() - self._last_active > self._idle_timeout:
                logging.info(
                    "Idle timeout (%ss) reached, shutting down server.",
                    self._idle_timeout,
                )
                server.close()
                await server.wait_closed()
                break

    async def _handler(
        self,
        websocket: websockets.asyncio.server.ServerConnection,
    ):
        logging.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        connection_session_id = f"ws-{uuid.uuid4().hex}"
        touched_sessions: set[str] = set()

        await websocket.send(packer.pack(self._metadata))

        try:
            while True:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                self._last_active = time.time()
                ret = self._route_message(
                    msg,
                    default_session_id=connection_session_id,
                    touched_sessions=touched_sessions,
                )
                await websocket.send(packer.pack(ret))
        except websockets.ConnectionClosed:
            logging.info("Connection from %s closed", websocket.remote_address)
        except Exception:
            try:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
            finally:
                raise
        finally:
            # The connection owns every session it touched. This prevents GPU
            # fast weights leaking when a client disappears without close.
            for session_id in touched_sessions:
                self._rollout_sessions.pop(session_id, None)

    @staticmethod
    def _split_policy_result(result: Any) -> tuple[dict, Any]:
        if isinstance(result, tuple) and len(result) == 2:
            output, next_ttt_states = result
        else:
            # Compatibility with policies that have no persistent TTT state.
            output, next_ttt_states = result, None
        if not isinstance(output, dict):
            raise TypeError(
                "policy.predict_action() must return a dict or "
                "(dict, next_ttt_states)"
            )
        return output, next_ttt_states

    def _get_rollout_session(
        self,
        session_id: str,
        episode_id: str | None,
    ) -> RolloutSession:
        session = self._rollout_sessions.get(session_id)
        if session is None:
            session = RolloutSession(episode_id=episode_id)
            self._rollout_sessions[session_id] = session
        elif episode_id is not None and episode_id != session.episode_id:
            # A changed episode id is an implicit reset to learned W0.
            session = RolloutSession(episode_id=episode_id)
            self._rollout_sessions[session_id] = session
            logging.info(
                "Reset TTT rollout state for session %s at episode %s",
                session_id,
                episode_id,
            )
        return session

    def _route_message(
        self,
        msg: dict,
        default_session_id: str = "__default__",
        touched_sessions: set[str] | None = None,
    ) -> dict:
        """Route one request without ever serializing TTT fast weights."""
        if not isinstance(msg, dict):
            return {
                "status": "error",
                "ok": False,
                "type": "unknown",
                "request_id": "default",
                "error": {"message": f"Message must be a dict, got {type(msg)!r}"},
            }

        request_id = msg.get("request_id", "default")
        message_type = msg.get("type", "infer")
        session_id = str(msg.get("session_id", default_session_id))
        raw_episode_id = msg.get("episode_id")
        episode_id = (
            None if raw_episode_id is None else str(raw_episode_id)
        )
        if touched_sessions is not None:
            touched_sessions.add(session_id)

        if message_type == "ping":
            return {
                "status": "ok",
                "ok": True,
                "type": "ping",
                "request_id": request_id,
            }

        if message_type == "reset":
            self._rollout_sessions[session_id] = RolloutSession(
                episode_id=episode_id
            )
            return {
                "status": "ok",
                "ok": True,
                "type": "reset_result",
                "request_id": request_id,
                "data": {
                    "session_id": session_id,
                    "episode_id": episode_id,
                },
            }

        if message_type == "close":
            existed = self._rollout_sessions.pop(session_id, None) is not None
            if touched_sessions is not None:
                touched_sessions.discard(session_id)
            return {
                "status": "ok",
                "ok": True,
                "type": "close_result",
                "request_id": request_id,
                "data": {"session_id": session_id, "existed": existed},
            }

        if message_type not in {"infer", "predict_action"}:
            return {
                "status": "error",
                "ok": False,
                "type": "unknown",
                "request_id": request_id,
                "error": {
                    "message": f"Unsupported message type '{message_type}'"
                },
            }

        try:
            protocol_keys = {
                "type",
                "request_id",
                "session_id",
                "episode_id",
                "decision_id",
                "ttt_states",
                "return_ttt_states",
            }
            if "payload" in msg:
                payload = msg["payload"]
                if not isinstance(payload, dict):
                    raise TypeError(
                        f"Payload must be a dict, got {type(payload)!r}"
                    )
                policy_inputs = {
                    key: value
                    for key, value in payload.items()
                    if key not in protocol_keys
                }
            else:
                # Existing clients send policy inputs as a flat mapping.
                policy_inputs = {
                    key: value
                    for key, value in msg.items()
                    if key not in protocol_keys
                }

            session = self._get_rollout_session(session_id, episode_id)
            raw_decision_id = msg.get("decision_id")
            decision_id = (
                None if raw_decision_id is None else str(raw_decision_id)
            )
            if decision_id is not None and decision_id in session.decisions:
                output = session.decisions[decision_id]
                return {
                    "status": "ok",
                    "ok": True,
                    "type": "inference_result",
                    "request_id": request_id,
                    "data": output,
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
                    f"{session.batch_size} to {batch_size}; "
                    "reset the rollout first"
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
                "request_id": request_id,
                "data": output,
            }
            # Validate the exact network payload before advancing persistent W.
            msgpack_numpy.packb(response)

            # Commit only after the whole policy call and validation succeed.
            session.ttt_states = next_ttt_states
            if batch_size is not None:
                session.batch_size = batch_size
            if decision_id is not None:
                session.decisions[decision_id] = output
                session.decisions.move_to_end(decision_id)
                while len(session.decisions) > self._max_cached_decisions:
                    session.decisions.popitem(last=False)

            return response
        except Exception as error:
            logging.exception(
                "Policy inference error (request_id=%s)", request_id
            )
            return {
                "status": "error",
                "ok": False,
                "type": "inference_result",
                "request_id": request_id,
                "error": {"message": str(error)},
            }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    raise NotImplementedError(
        "This module is not intended to be run directly."
    )
