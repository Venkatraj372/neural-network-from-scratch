"""
A small neural-network library in pure NumPy: layers, backpropagation and optimisers.

Every layer has:
    forward(x)       -> output, caching what backward() will need
    backward(grad)   -> gradient w.r.t. its input, storing gradients w.r.t. its parameters
Backpropagation is just the chain rule, applied layer by layer from the loss back to the input.
"""
import numpy as np


class Dense:
    """y = x @ W + b"""

    def __init__(self, n_in, n_out, init="he", rng=None):
        rng = rng or np.random.default_rng()
        if init == "he":          # keeps activation variance stable through ReLU layers
            self.W = rng.normal(0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        elif init == "zeros":     # a classic mistake: every neuron stays identical (symmetry)
            self.W = np.zeros((n_in, n_out))
        elif init == "small":
            self.W = rng.normal(0, 0.01, size=(n_in, n_out))
        else:
            raise ValueError(init)
        self.b = np.zeros(n_out)
        self.params = {"W": self.W, "b": self.b}
        self.grads = {"W": np.zeros_like(self.W), "b": np.zeros_like(self.b)}

    def forward(self, x, training=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad_out):
        # dL/dW = xᵀ · dL/dy ;  dL/db = Σ dL/dy ;  dL/dx = dL/dy · Wᵀ
        self.grads["W"][...] = self.x.T @ grad_out
        self.grads["b"][...] = grad_out.sum(axis=0)
        return grad_out @ self.W.T


class ReLU:
    params, grads = {}, {}

    def forward(self, x, training=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_out):
        return grad_out * self.mask       # gradient passes only where the input was positive


class Dropout:
    """Randomly zero a fraction of activations during training (regularisation)."""
    params, grads = {}, {}

    def __init__(self, rate=0.2, rng=None):
        self.rate = rate
        self.rng = rng or np.random.default_rng()

    def forward(self, x, training=True):
        if not training or self.rate == 0:
            self.mask = None
            return x
        # inverted dropout: scale at train time so nothing changes at test time
        self.mask = (self.rng.random(x.shape) >= self.rate) / (1 - self.rate)
        return x * self.mask

    def backward(self, grad_out):
        return grad_out if self.mask is None else grad_out * self.mask


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)     # subtract the max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxCrossEntropy:
    """Softmax + cross-entropy combined. Their joint gradient is simply (probs − one_hot) / n."""

    def forward(self, logits, y):
        self.probs = softmax(logits)
        self.y = y
        n = len(y)
        return float(-np.log(self.probs[np.arange(n), y] + 1e-12).mean())

    def backward(self):
        n = len(self.y)
        grad = self.probs.copy()
        grad[np.arange(n), self.y] -= 1
        return grad / n


class Network:
    def __init__(self, layers):
        self.layers = layers
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def loss_and_backward(self, x, y):
        loss = self.loss_fn.forward(self.forward(x, training=True), y)
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return loss

    def predict_proba(self, x, batch=10_000):
        return np.vstack([softmax(self.forward(x[i:i + batch], training=False)) for i in range(0, len(x), batch)])

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def parameters(self):
        for layer in self.layers:
            for name in layer.params:
                yield layer.params[name], layer.grads[name]

    def n_params(self):
        return sum(p.size for p, _ in self.parameters())


# ---------------- optimisers ----------------
class SGD:
    def __init__(self, params, lr=0.1, momentum=0.0):
        self.params = list(params)
        self.lr, self.momentum = lr, momentum
        self.velocity = [np.zeros_like(p) for p, _ in self.params]

    def step(self):
        for (p, g), v in zip(self.params, self.velocity):
            v *= self.momentum
            v -= self.lr * g
            p += v                    # in-place, so the layer's arrays are updated


class Adam:
    """Per-parameter adaptive learning rates: momentum (m) + RMS scaling (v), with bias correction."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        for (p, g), m, v in zip(self.params, self.m, self.v):
            if self.wd:
                g = g + self.wd * p
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train(net, opt, X, y, X_val, y_val, epochs=10, batch_size=128, rng=None, verbose=False):
    rng = rng or np.random.default_rng(0)
    history = {"train_loss": [], "val_acc": [], "train_acc": []}
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        losses = []
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            losses.append(net.loss_and_backward(X[idx], y[idx]))
            opt.step()
        history["train_loss"].append(float(np.mean(losses)))
        history["val_acc"].append(float((net.predict(X_val) == y_val).mean()))
        history["train_acc"].append(float((net.predict(X[:10_000]) == y[:10_000]).mean()))
        if verbose:
            print(f"      epoch {epoch + 1:>2}  loss {history['train_loss'][-1]:.4f}  "
                  f"val acc {history['val_acc'][-1]:.4f}")
        if not np.isfinite(history["train_loss"][-1]):
            break                      # diverged
    return history


def gradient_check(net, X, y, eps=1e-5, n_checks=20, rng=None):
    """Compare backprop gradients with numerical ones: (L(w+ε) − L(w−ε)) / 2ε.
    Returns the largest relative error; below ~1e-6 means backprop is correct."""
    rng = rng or np.random.default_rng(0)
    net.loss_and_backward(X, y)
    analytic = [g.copy() for _, g in net.parameters()]
    worst = 0.0
    for (p, _), g_a in zip(net.parameters(), analytic):
        for _ in range(n_checks):
            idx = tuple(rng.integers(s) for s in p.shape)
            old = p[idx]
            p[idx] = old + eps
            plus = net.loss_fn.forward(net.forward(X, training=False), y)
            p[idx] = old - eps
            minus = net.loss_fn.forward(net.forward(X, training=False), y)
            p[idx] = old
            g_n = (plus - minus) / (2 * eps)
            denom = max(abs(g_n) + abs(g_a[idx]), 1e-12)
            worst = max(worst, abs(g_n - g_a[idx]) / denom)
    return worst
