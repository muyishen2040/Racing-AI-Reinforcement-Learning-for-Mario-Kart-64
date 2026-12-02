import pytest

torch = pytest.importorskip('torch')
from src.model import ActorNet


def test_legacy_actor_keeps_relu_and_weight_layout():
    legacy = ActorNet(80)
    improved = ActorNet(80, activation='leaky_relu')
    assert isinstance(legacy.conv_layers[5], torch.nn.ReLU)
    assert isinstance(improved.conv_layers[5], torch.nn.LeakyReLU)
    improved.load_state_dict(legacy.state_dict(), strict=True)
    assert legacy.state_dict().keys() == improved.state_dict().keys()


def test_leaky_actor_allows_gradient_through_negative_final_convolution():
    actor = ActorNet(80, activation='leaky_relu')
    convolution = actor.conv_layers[4]
    activation = actor.conv_layers[5]
    with torch.no_grad():
        convolution.weight.fill_(-0.01)
        convolution.bias.fill_(-1.0)
    x = torch.ones((1, 64, 14, 14), requires_grad=True)
    preactivation = convolution(x)
    assert torch.all(preactivation < 0)
    activation(preactivation).sum().backward()
    assert x.grad.abs().sum().item() > 0
    assert convolution.weight.grad.abs().sum().item() > 0


def test_actor_rejects_unknown_activation():
    with pytest.raises(ValueError, match='Unknown actor activation'):
        ActorNet(80, activation='unknown')
