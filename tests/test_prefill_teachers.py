import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorboard")
pytest.importorskip("lz4.frame")

from colab.prefill_teachers import load_teacher, teacher_action


def test_teacher_action_has_valid_hybrid_controls():
    class Actor:
        def __call__(self, state):
            assert state.shape == (1, 4, 8, 8)
            assert state.max().item() <= 1.0
            return torch.zeros(1, 2), torch.ones(1, 2), torch.zeros(1, 3)

    action = teacher_action(Actor(), np.full((4, 8, 8), 255, np.uint8), torch.device("cpu"))
    assert action.shape == (5,)
    assert np.all(np.abs(action[:2]) <= 80)
    assert set(action[2:]).issubset({0.0, 1.0})


def test_rejects_teacher_for_wrong_course(tmp_path):
    path = tmp_path / "teacher.pt"
    torch.save({"actor": {}, "config": {"course": "MooMooFarm"}}, path)
    with pytest.raises(ValueError, match="does not match"):
        load_teacher(path, "LuigiRaceway", torch.device("cpu"))
