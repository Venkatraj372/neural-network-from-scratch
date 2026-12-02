"""Run: pytest -q"""
import numpy as np

from nn import SGD, Adam, Dense, Dropout, Network, ReLU, SoftmaxCrossEntropy, gradient_check, softmax, train


def tiny_net(seed=0, dropout=0.0):
    rng = np.random.default_rng(seed)
    layers = [Dense(10, 8, rng=rng), ReLU()]
    if dropout:
        layers.append(Dropout(dropout, rng=rng))
    layers += [Dense(8, 6, rng=rng), ReLU(), Dense(6, 3, rng=rng)]
    return Network(layers)


def test_backprop_matches_numerical_gradients():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(20, 10)), rng.integers(0, 3, 20)
    assert gradient_check(tiny_net(), X, y, n_checks=40) < 1e-6


def test_softmax_is_stable_and_sums_to_one():
    p = softmax(np.array([[1000.0, 1001.0, 1002.0], [-5.0, 0.0, 5.0]]))
    assert np.all(np.isfinite(p))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_cross_entropy_of_uniform_prediction_is_log_k():
    loss = SoftmaxCrossEntropy().forward(np.zeros((4, 10)), np.array([0, 3, 5, 9]))
    assert np.isclose(loss, np.log(10))      # why a collapsed network sits at loss 2.303


def test_dropout_is_identity_at_inference_and_preserves_scale_in_training():
    d = Dropout(0.5, rng=np.random.default_rng(0))
    x = np.ones((2000, 50))
    assert np.array_equal(d.forward(x, training=False), x)
    assert abs(d.forward(x, training=True).mean() - 1.0) < 0.02   # inverted dropout keeps the mean


def test_network_learns_a_separable_problem():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1500, 10))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)       # 3 classes: 0, 1, 2
    for opt_cls, kwargs in [(Adam, {"lr": 0.01}), (SGD, {"lr": 0.1, "momentum": 0.9})]:
        net = tiny_net()
        train(net, opt_cls(net.parameters(), **kwargs), X[:1200], y[:1200], X[1200:], y[1200:], epochs=30,
              batch_size=64)
        assert (net.predict(X[1200:]) == y[1200:]).mean() > 0.9


def test_zero_init_keeps_hidden_neurons_identical():
    rng = np.random.default_rng(3)
    net = Network([Dense(5, 4, init="zeros"), ReLU(), Dense(4, 3, init="zeros")])
    X, y = rng.normal(size=(64, 5)), rng.integers(0, 3, 64)
    opt = SGD(net.parameters(), lr=0.5)
    for _ in range(20):
        net.loss_and_backward(X, y)
        opt.step()
    W = net.layers[0].W
    assert np.allclose(W, W[:, [0]])          # symmetry is never broken
