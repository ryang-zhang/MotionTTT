"""Behavior checks for paired TTT inference, masks and HTTP episode ownership."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_motion_ttt_training import _make_tiny_ttt_action_head
from serve_motionttt_simple import Rollouts, validate_ttt_fast_weights, request_fingerprint
from simple_eval_support import preprocess_state, restore_actions, task_preflight, TASKS, KNOWN_ERRORS
from DiT4DiT.model.modules.action_model.ActionDiT import DiTConfig
from DiT4DiT.model.modules.vlm.prompt_cache import _same_model_id


@pytest.fixture
def head():
    name = "DiT-Tiny-SIMPLE-AB-Test"
    torch.manual_seed(77)
    result = _make_tiny_ttt_action_head(name).eval()
    yield result
    DiTConfig.pop(name, None)


def predict(head, mode, states=None, mask=None, noise_seed=11):
    torch.manual_seed(noise_seed)
    return head.predict_action(torch.ones(1, 4, 6), torch.ones(1, 1, 4),
        ttt_states=states, return_ttt_states=True, ttt_update_mode=mode, action_mask=mask)


def test_modes_have_same_robot_clock_but_different_memory(head):
    original = {k: v.clone() for k, v in head.state_dict().items()}
    a, sa = predict(head, "per_decision")
    b, sb = predict(head, "per_denoise")
    assert [s.step for s in sa] == [1, 1] == [s.step for s in sb]
    assert any(not torch.equal(x.fast_weights[k], y.fast_weights[k])
               for x, y in zip(sa, sb) for k in x.fast_weights)
    assert not torch.equal(a, b)
    _, next_b = predict(head, "per_denoise", sb)
    assert [s.step for s in next_b] == [2, 2]
    assert all(torch.equal(v, head.state_dict()[k]) for k, v in original.items())


def test_accumulated_mode_carries_weights_but_holds_rope_position(head):
    layer = next(block.ttt for block in head.model.transformer_blocks if block.ttt is not None)
    trace = []
    original = layer.forward
    def observe(tokens, state=None):
        output, result = original(tokens, state)
        trace.append((state, result))
        return output, result
    layer.forward = observe
    predict(head, "per_denoise")
    assert len(trace) == 4 and trace[0][0] is None
    for previous, current in zip(trace, trace[1:]):
        assert current[0].step == 0
        assert all(torch.equal(previous[1].fast_weights[k], current[0].fast_weights[k])
                   for k in current[0].fast_weights)
    trace.clear()
    predict(head, "per_decision")
    assert all(state is None for state, _ in trace)


def test_one_denoise_step_makes_modes_identical(head):
    head.num_inference_timesteps = 1
    a, sa = predict(head, "per_decision")
    b, sb = predict(head, "per_denoise")
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    for x, y in zip(sa, sb):
        for key in x.fast_weights:
            torch.testing.assert_close(x.fast_weights[key], y.fast_weights[key], rtol=0, atol=0)


def test_soft_rtc_keeps_hard_prefix_and_decays_the_reference_suffix(head):
    reference = torch.linspace(-1.0, 1.0, 15).reshape(1, 5, 3)

    torch.manual_seed(91)
    hard, _ = head.predict_action(
        torch.ones(1, 4, 6), torch.ones(1, 1, 4), return_ttt_states=True,
        rtc_committed_actions=reference, rtc_soft_commit_steps=0,
    )
    torch.manual_seed(91)
    soft, _ = head.predict_action(
        torch.ones(1, 4, 6), torch.ones(1, 1, 4), return_ttt_states=True,
        rtc_committed_actions=reference, rtc_soft_commit_steps=4,
    )
    torch.manual_seed(91)
    free, _ = head.predict_action(
        torch.ones(1, 4, 6), torch.ones(1, 1, 4), return_ttt_states=True,
    )

    torch.testing.assert_close(hard, reference, rtol=0, atol=0)
    torch.testing.assert_close(soft[:, :1], reference[:, :1], rtol=0, atol=0)
    assert not torch.allclose(soft[:, 2:], reference[:, 2:])
    assert not torch.allclose(soft, hard)
    assert not torch.allclose(soft, free)
    with pytest.raises(ValueError, match="rtc_soft_commit_steps"):
        head.predict_action(
            torch.ones(1, 4, 6), torch.ones(1, 1, 4), return_ttt_states=True,
            rtc_committed_actions=reference, rtc_soft_commit_steps=5,
        )


@pytest.mark.parametrize("mode", ["per_decision", "per_denoise"])
def test_invalid_action_noise_cannot_change_body_or_memory(head, mode, monkeypatch):
    mask = torch.ones(1, 5, 3, dtype=torch.bool)
    mask[..., -1] = False
    actions, states = predict(head, mode, mask=mask)
    randn = torch.randn
    def corrupt(*args, **kwargs):
        noise = randn(*args, **kwargs)
        noise[..., -1] = float("nan")
        return noise
    monkeypatch.setattr(torch, "randn", corrupt)
    perturbed, perturbed_states = predict(head, mode, mask=mask)
    assert torch.isfinite(perturbed).all() and (perturbed[..., -1] == 0).all()
    torch.testing.assert_close(actions, perturbed, rtol=0, atol=0)
    for x, y in zip(states, perturbed_states):
        for key in x.fast_weights:
            torch.testing.assert_close(x.fast_weights[key], y.fast_weights[key], rtol=0, atol=0)


def test_state_matches_training_per_key_transform():
    from DiT4DiT.dataloader.gr00t_lerobot.transform.state_action import StateActionSinCosTransform
    raw = np.linspace(-1, 1, 32, dtype=np.float32)[None]
    blocks = {"left_arm": raw[:,14:21], "right_arm": raw[:,21:28],
              "left_hand": raw[:,:7], "right_hand": raw[:,7:14],
              "rpy": raw[:,28:31], "height": raw[:,31:32]}
    data = {"state." + k: torch.from_numpy(v.copy()) for k, v in blocks.items()}
    transform = StateActionSinCosTransform(apply_to=list(data))
    expected = np.concatenate(list(transform(data).values()), axis=-1)
    actual = preprocess_state(raw)
    np.testing.assert_allclose(actual[:,:64], expected, atol=1e-7)
    assert actual.shape == (1,68) and (actual[:,64:] == 0).all()


@pytest.mark.parametrize("coalesce", [False, True])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_finite_memory_validation_checks_every_layer_and_parameter(coalesce, bad_value):
    from types import SimpleNamespace

    states = [SimpleNamespace(fast_weights={str(k): torch.ones(2, 3) for k in range(4)})
              for _ in range(8)]
    validate_ttt_fast_weights(states, coalesce=coalesce)
    # Include the last parameter of the last layer: aggregation must retain all checks.
    for layer, key in [(0, "0"), (3, "2"), (7, "3")]:
        states[layer].fast_weights[key][1, 2] = bad_value
        with pytest.raises(ValueError, match="Non-finite TTT fast weights"):
            validate_ttt_fast_weights(states, coalesce=coalesce)
        states[layer].fast_weights[key][1, 2] = 1


def test_action_restoration_respects_channel_semantics():
    lo = np.arange(36, dtype=np.float32)
    stats = {"min": lo.tolist(), "max": (lo+2).tolist(), "mask": [True]*36}
    actions = restore_actions(np.zeros((50,38), np.float32), stats)
    # Psi-flat first two hand blocks come from model channels 14..27;
    # torso roll begins at channel 28 and remains at 28.
    assert actions[0,0] == 15 and actions[0,14] == 1
    assert actions[0,20] == 7 and actions[0,28] == 29


@dataclass
class FakeState:
    step: int


def request(decision=0, sid="s", episode="0"):
    return {"history": {"session_id": sid, "episode_id": episode, "decision_id": decision},
            "instruction": "test", "state": {"states": np.zeros((1,32))},
            "image": {"rgb_head_stereo_left": np.zeros((2,2,3), np.uint8)}}


def test_request_fingerprint_preserves_identity_without_array_encoding():
    original = request()
    reordered = dict(reversed(list(original.items())))
    reordered["history"] = dict(reversed(list(original["history"].items())))
    reordered["image"] = {"rgb_head_stereo_left": np.asfortranarray(original["image"]["rgb_head_stereo_left"])}
    assert request_fingerprint(original) == request_fingerprint(reordered)
    for field in ("image", "state", "instruction", "history", "dtype", "shape"):
        changed = request()
        if field == "image":
            changed["image"]["rgb_head_stereo_left"][-1, -1, -1] = 1
        elif field == "state":
            changed["state"]["states"][0, -1] = .01
        elif field == "instruction":
            changed["instruction"] += " "
        elif field == "history":
            changed["history"]["episode_id"] = "other"
        elif field == "dtype":
            changed["state"]["states"] = changed["state"]["states"].astype(np.float32)
        else:
            changed["state"]["states"] = changed["state"]["states"].reshape(2, 16)
        assert request_fingerprint(changed) != request_fingerprint(original), field


def test_http_reuses_connections_and_policy_worker_survives_reconnect_and_error(monkeypatch):
    import socket
    import threading
    from types import SimpleNamespace
    import requests
    import serve_motionttt_simple as service
    from simple_eval_support import encode_numpy

    calls, connections = [], []
    class ObservedHandler(service.Handler):
        def setup(self):
            super().setup()
            connections.append(self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))

    monkeypatch.setattr(service, "Handler", ObservedHandler)
    def predict(req, states, seed, rtc_reference=None):
        calls.append(threading.current_thread())
        if req["instruction"] == "fail":
            raise RuntimeError("test failure before commit")
        actions = np.zeros((50, 36))
        return actions, [FakeState(1 if states is None else states[0].step + 1)], actions

    server = service.MotionTttServer(("127.0.0.1", 0), SimpleNamespace(predict=predict, info={}))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    client = requests.Session()
    client.trust_env = False
    base = f"http://127.0.0.1:{server.server_port}"
    def act(index, instruction="test"):
        req = request(index)
        req["instruction"] = instruction
        return client.post(base + "/act", json=encode_numpy(req), timeout=5)

    try:
        client.post(base + "/reset", json={"session_id": "s", "episode_id": "0", "seed": 42}, timeout=5).raise_for_status()
        for decision in (0, 1):
            response = act(decision)
            response.raise_for_status()
            assert response.raw.version == 11
            assert response.json()["ttt_step"] == decision + 1
        assert connections == [1]  # Reset and two actions reused one TCP connection.
        client.close()
        client = requests.Session()
        client.trust_env = False
        first = act(2)
        first.raise_for_status()
        assert act(2).content == first.content and len(calls) == 3
        assert act(3, "fail").status_code == 500
        assert server.rollouts.sessions["s"].decision == 3
        response = act(3)
        response.raise_for_status()
        assert response.json()["ttt_step"] == 4
        assert len(connections) == 3  # Initial, reconnect, reconnect after error.
        assert all(flag == 1 for flag in connections)
        assert all(thread is calls[0] for thread in calls)
        assert calls[0] is not threading.current_thread()
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        worker.join()
    assert not calls[0].is_alive()


def test_sessions_are_idempotent_atomic_and_do_not_reopen_old_episodes():
    calls = []
    def model(req, states, seed, rtc_reference=None):
        calls.append(seed)
        if req["instruction"] == "bad":
            raise RuntimeError("model failed")
        actions = np.zeros((50, 36))
        return actions, [FakeState(1 if states is None else states[0].step + 1)], actions
    service = Rollouts(model)
    service.handle("/reset", {"session_id":"s", "episode_id":"0", "seed":42})
    first = service.handle("/act", request())
    assert service.handle("/act", request()) == first and len(calls) == 1
    changed = request(); changed["instruction"] = "changed"
    with pytest.raises(ValueError, match="different observation"):
        service.handle("/act", changed)
    bad = request(1); bad["instruction"] = "bad"
    with pytest.raises(RuntimeError):
        service.handle("/act", bad)
    assert service.sessions["s"].decision == 1
    service.handle("/act", request(1))
    service.handle("/reset", {"session_id":"next", "episode_id":"1", "seed":43})
    with pytest.raises(ValueError, match="closed"):
        service.handle("/act", request(2))
    with pytest.raises(ValueError, match="reopen"):
        service.handle("/reset", {"session_id":"s", "episode_id":"0", "seed":42})
    service.handle("/act", request(sid="next", episode="1"))
    assert service.sessions["next"].states[0].step == 1


def test_rollouts_reference_window_includes_hard_and_soft_rtc_steps():
    references = []
    normalized = np.arange(50, dtype=np.float32)[:, None] * np.ones((1, 36), np.float32)

    def model(req, states, seed, rtc_reference=None):
        references.append(None if rtc_reference is None else np.array(rtc_reference, copy=True))
        actions = normalized.copy()
        return actions, [FakeState(1 if states is None else states[0].step + 1)], normalized

    service = Rollouts(model, rtc_commit_steps=8, rtc_soft_commit_steps=12)
    service.handle("/reset", {"session_id": "s", "episode_id": "0", "seed": 42})
    service.handle("/act", request())
    second = request(1)
    second["history"]["step_index"] = 30
    service.handle("/act", second)
    assert references[0] is None
    assert references[1].shape == (20, 36)
    np.testing.assert_array_equal(references[1][:, 0], np.arange(30, 50))


def test_migration_alias_is_explicit_and_rejects_unrelated_models(tmp_path):
    new = tmp_path / "new"; new.mkdir()
    assert not _same_model_id("/missing/old/model", str(new))
    assert _same_model_id("/missing/old/model", str(new), {"/missing/old/model": str(new)})
    assert not _same_model_id("/missing/unrelated/model", str(new), {"/missing/old/model": str(new)})


def test_http_client_retries_committed_decision_without_double_update(monkeypatch):
    import threading
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace
    import requests
    from serve_motionttt_simple import Handler
    sys.path.insert(0, '/home/ruiyangz/eval/SIMPLE/src')
    from simple.baselines.motionttt_common import MotionTttClient
    from tools.run_motionttt_simple_eval import check_port_available
    calls = []
    def predict(req, states, seed, rtc_reference=None):
        calls.append(seed)
        actions = np.zeros((50, 36))
        return actions, [FakeState(1 if states is None else states[0].step + 1)], actions
    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.policy = SimpleNamespace(info={})
    server.rollouts = Rollouts(predict)
    worker = threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    with pytest.raises(OSError):
        check_port_available(server.server_port)
    client = MotionTttClient('127.0.0.1', server.server_port)
    real_post = client.http.post
    dropped = False
    def lose_first_act_response(url, **kwargs):
        nonlocal dropped
        result = real_post(url, **kwargs)
        if url.endswith('/act') and not dropped:
            dropped = True
            raise requests.Timeout('response lost after memory commit')
        return result
    monkeypatch.setattr(client.http,'post',lose_first_act_response)
    try:
        client.reset_episode(0)
        args = ({'rgb_head_stereo_left':np.zeros((2,2,3),np.uint8)}, 'test',
                {'states':np.zeros((1,32))}, {})
        actions, _, _ = client.query_action(*args)
        assert actions.shape == (50,36) and client.decision == 1 and len(calls) == 1
        client.reset_episode(1)
        client.query_action(*args)
        assert client.decision == 1 and len(calls) == 2
        client.close_episode()
        assert not server.rollouts.sessions
    finally:
        client.http.close()
        server.shutdown(); server.server_close(); worker.join()
    # Mode switching must tolerate the previous server's TIME_WAIT sockets.
    check_port_available(server.server_port)


def test_report_compares_paired_episodes_and_excludes_prompt_errors(tmp_path):
    from tools.run_motionttt_simple_eval import summarize, write_json
    jobs = [{'status':'READY'}, {'status':'ERROR'}]
    write_json(tmp_path/'run_manifest.json',{'settings':{'episodes':2,'smoke':False},'jobs':jobs})
    for mode, values in [('per_decision',[True,False]),('per_denoise',[False,True])]:
        folder = tmp_path/mode/'jobs'/'task'/'dr-level-0'
        write_json(folder/'result.json',{'mode':mode,'status':'COMPLETED'})
        write_json(tmp_path/mode/'jobs'/'bad_task'/'dr-level-0'/'result.json',
                   {'mode':mode,'status':'ERROR','expected_error':True})
        records = [{'mode':mode,'task':'task','level':'0','episode':str(i),'success':v} for i,v in enumerate(values)]
        (folder/'episodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in records))
    result = summarize(tmp_path)
    assert result['comparison']['paired_episodes'] == 2
    assert result['comparison']['A_only_success'] == 1 == result['comparison']['B_only_success']
    assert all(row['success_rate'] == .5 and row['coverage'] == 1 for row in result['modes'].values())
    assert all(row['expected_prompt_errors'] == 1 for row in result['modes'].values())


def test_actual_preflight_accepts_audited_tasks_with_exact_cached_prompts():
    root = Path('/home/ruiyangz/eval/SIMPLE/data/evals/simple-eval')
    cache = Path('/mnt/ssd2/ruiyangz/motionwam/trained_models/prompt_cache/cosmos25_ttt_pretrain_seq512_bf16')
    if not root.exists() or not cache.exists():
        pytest.skip("Local SIMPLE metadata unavailable")
    errors = []
    for task in TASKS:
        for level in range(3):
            row = task_preflight(root/task/f'dr-level-{level}',task,cache)
            if task == 'G1WholebodyBendPickAndPlaceTeleop-v0':
                assert row['status'] == 'READY'
                assert row['prompt_source'] == 'episode_task'
                assert all(e['policy_prompt'] == 'bend to grasp the cracker box and drop it in the basket.'
                           and e['prompt_cached'] for e in row['evidence'])
                assert all(e['environment_language'] == 'bend the robot and pick up the {}, then place it on the table.'
                           for e in row['evidence'])
            if task == 'G1WholebodyOpenFaucetTeleop-v0':
                assert row['status'] == 'READY'
                assert row['prompt_source'] == 'episode_task'
                assert all(e['policy_prompt'] == 'turn the faucet'
                           and e['prompt_cached'] for e in row['evidence'])
                assert all(e['environment_language'] == 'move forward to the faucet and open it'
                           for e in row['evidence'])
            if task == 'G1WholebodyPickAndBendPlaceMP-v0':
                assert row['status'] == 'READY'
                assert row['prompt_source'] == 'episode_task'
                assert all(e['policy_prompt'] == 'pick up the cracker box, turn 180, and drop it in the cushion.'
                           and e['prompt_cached'] for e in row['evidence'])
                assert all(e['environment_language'] == 'pick the object from table1, locomote to table2, and place it on table2.'
                           for e in row['evidence'])
            if task == 'G1WholebodyXMovePickTeleop-v0':
                assert row['status'] == 'READY'
                assert row['prompt_source'] == 'episode_task'
                assert all(e['policy_prompt'] == 'move forward to pick up the cracker box'
                           and e['prompt_cached'] for e in row['evidence'])
                assert all(e['environment_language'] == 'bend to pick up the {}'
                           for e in row['evidence'])
            if row['status'] == 'ERROR':
                errors.append(row)
    assert not errors
    assert not KNOWN_ERRORS
