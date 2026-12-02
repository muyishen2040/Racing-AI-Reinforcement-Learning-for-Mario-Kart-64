from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorboard")
pytest.importorskip("lz4.frame")

from multitrack_sac import ProtectedReplay, TRAIN_COURSES, restore_checkpoint, save_checkpoint
from train_sac import Config
from colab.build_protected_checkpoint import build


def fake_agent():
    actor, critic, target = (torch.nn.Linear(2, 1) for _ in range(3))
    alpha = torch.zeros(1, requires_grad=True)
    return SimpleNamespace(config=Config(memory_len=8), device=torch.device("cpu"),
        actor=SimpleNamespace(actor_net=actor, optimizer=torch.optim.Adam(actor.parameters())),
        critic=SimpleNamespace(critic_net=critic, target_net=target, optimizer=torch.optim.Adam(critic.parameters())),
        entropy=SimpleNamespace(log_alpha=alpha, optimizer=torch.optim.Adam([alpha])))


def push(buffer, course, reward):
    frame = np.array([[reward]], dtype=np.uint8)
    buffer.push(course, frame, np.zeros(5, dtype=np.float32), float(reward), frame, False)


def test_sampling_balances_course_and_source_and_preserves_experts():
    replay = ProtectedReplay(TRAIN_COURSES, 8, 4)
    for index, course in enumerate(TRAIN_COURSES):
        push(replay.expert, course, index)
    # During warmup an empty online bucket falls back to its own experts.
    push(replay, TRAIN_COURSES[0], 10)
    rewards = replay.sample(16, torch.device("cpu"))[2].flatten().tolist()
    assert sorted(rewards) == sorted([0] * 2 + [10] * 2 + [1] * 4 + [2] * 4 + [3] * 4)
    for index, course in enumerate(TRAIN_COURSES):
        for _ in range(4):
            push(replay, course, 10 + index)
    rewards = replay.sample(16, torch.device("cpu"))[2].flatten().tolist()
    assert sorted(rewards) == sorted([x for index in range(4) for x in (index, index, index + 10, index + 10)])
    assert [len(replay.expert.buckets[c]) for c in TRAIN_COURSES] == [1] * 4
    assert [len(replay.online.buckets[c]) for c in TRAIN_COURSES] == [2] * 4


def test_protected_checkpoint_roundtrip_keeps_experts_and_online(tmp_path):
    replay = ProtectedReplay(TRAIN_COURSES, 8, 4)
    for index, course in enumerate(TRAIN_COURSES):
        push(replay.expert, course, index)
        push(replay, course, index + 10)
    original = fake_agent()
    path = tmp_path / "latest.pt"
    save_checkpoint(path, original, replay, 7, 123, {}, 3)
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["format"] == "mk64-multitrack-v4"
    restored = ProtectedReplay(TRAIN_COURSES, 8, 4)
    target = fake_agent()
    restore_checkpoint(state, target, restored)
    assert [len(restored.expert.buckets[c]) for c in TRAIN_COURSES] == [1] * 4
    assert [len(restored.online.buckets[c]) for c in TRAIN_COURSES] == [1] * 4
    assert sorted(restored.sample(8, torch.device("cpu"))[2].flatten().tolist()) == [0, 1, 2, 3, 10, 11, 12, 13]
    for a, b in zip(original.actor.actor_net.parameters(), target.actor.actor_net.parameters()):
        torch.testing.assert_close(a, b)


def test_build_protected_checkpoint_retains_experts_and_resets_student(tmp_path):
    buckets = {course: [object()] * 3 for course in TRAIN_COURSES}
    seed = {"format": "mk64-multitrack-v3", "replay_encoding": "shared_lz4_frames_v1",
            "train_courses": TRAIN_COURSES, "held_out": ("MarioRaceway", "KalimariDesert"),
            "step": 0, "episode": 0, "replay_by_course": buckets, "replay_frame_store": {b"x": 1},
            "config": {"checkpoint_dir": "old"}, "log_alpha": torch.zeros(1),
            "actor_optimizer": {"state": {}}, "critic_optimizer": {"state": {}}, "entropy_optimizer": {"state": {}}}
    teacher = {"version": 1, "step": 1234, "config": {"course": "LuigiRaceway", "actor_activation": "leaky_relu"},
               "actor": {"a": torch.tensor(1)}, "critic": {"c": torch.tensor(2)}}
    result = build(seed, teacher, tmp_path, 0.05)
    assert result["format"] == "mk64-multitrack-v4"
    assert result["expert_capacity"] == 12
    assert result["config"]["actor_activation"] == "leaky_relu"
    assert [len(result["expert_replay_by_course"][c]) for c in TRAIN_COURSES] == [3] * 4
    assert all(not result["replay_by_course"][c] for c in TRAIN_COURSES)
    assert result["actor"]["a"].item() == 1 and result["critic"]["c"].item() == 2
    assert result["log_alpha"].exp().item() == pytest.approx(0.05)
    assert seed["format"] == "mk64-multitrack-v3" and seed["config"]["checkpoint_dir"] == "old"
