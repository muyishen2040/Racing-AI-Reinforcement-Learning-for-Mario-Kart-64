import random
from types import SimpleNamespace

import numpy as np
import pytest
import lz4.frame

torch = pytest.importorskip("torch")
pytest.importorskip("tensorboard")
import multitrack_sac
from multitrack_sac import BalancedReplay, TRAIN_COURSES, ProgressStall, save_checkpoint, restore_checkpoint
from train_sac import Config


def agent():
    actor = torch.nn.Linear(2, 1)
    critic = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)
    alpha = torch.zeros(1, requires_grad=True)
    return SimpleNamespace(config=Config(memory_len=8), device=torch.device('cpu'),
        actor=SimpleNamespace(actor_net=actor, optimizer=torch.optim.Adam(actor.parameters())),
        critic=SimpleNamespace(critic_net=critic, target_net=target, optimizer=torch.optim.Adam(critic.parameters())),
        entropy=SimpleNamespace(log_alpha=alpha, optimizer=torch.optim.Adam([alpha])))


def test_balanced_replay_caps_tracks_and_samples_equally():
    replay = BalancedReplay(TRAIN_COURSES, 8)
    for index, course in enumerate(TRAIN_COURSES):
        for _ in range(4):
            replay.push(course, np.zeros((1,), dtype=np.uint8), np.zeros(5, dtype=np.float32), index, np.ones((1,), dtype=np.uint8), False)
    assert len(replay) == 8
    random.seed(1)
    batch = replay.sample(8, torch.device('cpu'))
    assert sorted(batch[2].flatten().tolist()) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_multitrack_recovery_restores_weights_and_each_replay_bucket(tmp_path):
    a = agent()
    replay = BalancedReplay(TRAIN_COURSES, 8)
    for index, course in enumerate(TRAIN_COURSES):
        replay.push(course, np.array([index], dtype=np.uint8), np.zeros(5, dtype=np.float32), index, np.array([index], dtype=np.uint8), False)
    path = tmp_path / 'latest.pt'
    save_checkpoint(path, a, replay, 7, 123, {}, 3)
    state = torch.load(path, map_location='cpu', weights_only=False)
    restored, restored_replay = agent(), BalancedReplay(TRAIN_COURSES, 8)
    restore_checkpoint(state, restored, restored_replay)
    assert (state['episode'], state['step'], state['block_episodes']) == (7, 123, 3)
    assert [len(restored_replay.buckets[c]) for c in TRAIN_COURSES] == [1, 1, 1, 1]
    for a_param, b_param in zip(a.actor.actor_net.parameters(), restored.actor.actor_net.parameters()):
        torch.testing.assert_close(a_param, b_param)
    assert not path.with_name('latest.pt.tmp').exists()


def test_legacy_replay_is_compressed_losslessly_and_new_checkpoint_round_trips(tmp_path):
    original = agent()
    replay = BalancedReplay(TRAIN_COURSES, 8)
    path = tmp_path / 'latest.pt'
    save_checkpoint(path, original, replay, 7, 123, {}, 3)
    state = torch.load(path, map_location='cpu', weights_only=False)
    frame = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    next_frame = np.flip(frame, axis=2).copy()
    state['format'] = 'mk64-multitrack-v1'
    state.pop('replay_encoding')
    state['replay_by_course'][TRAIN_COURSES[0]] = [(frame, np.zeros(5, dtype=np.float32), 1.0, next_frame, False)]
    migrated = BalancedReplay(TRAIN_COURSES, 8)
    restore_checkpoint(state, agent(), migrated)
    obs, _, _, next_obs, _ = migrated.sample(1, torch.device('cpu'))
    np.testing.assert_allclose(obs.numpy()[0] * 255, frame, atol=1e-5)
    np.testing.assert_allclose(next_obs.numpy()[0] * 255, next_frame, atol=1e-5)
    save_checkpoint(path, original, migrated, 7, 123, {}, 3)
    state2 = torch.load(path, map_location='cpu', weights_only=False)
    assert state2['format'] == 'mk64-multitrack-v3'
    restored = BalancedReplay(TRAIN_COURSES, 8)
    restore_checkpoint(state2, agent(), restored)
    obs, _, _, next_obs, _ = restored.sample(1, torch.device('cpu'))
    np.testing.assert_allclose(obs.numpy()[0] * 255, frame, atol=1e-5)
    np.testing.assert_allclose(next_obs.numpy()[0] * 255, next_frame, atol=1e-5)


def test_shared_frames_are_retained_and_released_on_eviction():
    replay = BalancedReplay(TRAIN_COURSES, 4)
    frame = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    action = np.zeros(5, dtype=np.float32)
    replay.push(TRAIN_COURSES[0], frame, action, 1.0, frame, False)
    assert len(replay.frame_store) == 4
    replay.push(TRAIN_COURSES[0], frame, action, 2.0, frame, False)
    assert len(replay.frame_store) == 4
    replacement = np.full_like(frame, 250)
    replay.push(TRAIN_COURSES[0], replacement, action, 3.0, replacement, False)
    assert len(replay.frame_store) == 1
    obs, _, reward, next_obs, _ = replay.sample(1, torch.device('cpu'))
    assert reward.item() == 3.0
    np.testing.assert_allclose(obs.numpy()[0] * 255, replacement, atol=1e-5)
    np.testing.assert_allclose(next_obs.numpy()[0] * 255, replacement, atol=1e-5)


def test_stall_detector_waits_full_window_and_allows_forward_progress():
    detector = ProgressStall(window=3, minimum_progress=0.001)
    assert [detector.observe(p) for p in (0.0, 0.0, 0.0)] == [False, False, False]
    assert detector.observe(0.0)
    moving = ProgressStall(window=3, minimum_progress=0.001)
    assert not any(moving.observe(p) for p in (0.0, 0.02, 0.04, 0.06, 0.08))


def test_evaluation_stops_on_stall_without_adding_penalty(monkeypatch):
    class FakeEnv:
        def __init__(self): self.closed = False
        def reset(self): return np.zeros((4, 128, 128), dtype=np.uint8), {'progress': 0.0}
        def step(self, action): return np.zeros((4, 128, 128), dtype=np.uint8), 0.0, False, False, {'progress': 0.0}
        def close(self): self.closed = True
    env = FakeEnv()
    monkeypatch.setattr(multitrack_sac, 'make_pixel_env', lambda *a, **kw: env)
    actor = lambda state: (torch.zeros((1, 2)), None, torch.zeros((1, 3)))
    fake = SimpleNamespace(device=torch.device('cpu'), actor=SimpleNamespace(actor_net=actor))
    result = multitrack_sac.evaluate_single_policy(fake, Config(), 2500, lambda: False, stall_window=3)
    assert result == (0.0, 0.0, False, 3, 'stalled')
    assert env.closed
