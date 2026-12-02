"""
Day 7 of 30 Days of AI: a neural network from scratch (pure NumPy) on MNIST.

1. Gradient check: prove backpropagation is correct
2. Depth: softmax regression vs 1 hidden layer vs 2 hidden layers + dropout
3. Initialisation: zeros vs tiny random vs He
4. Learning rate: too small, about right, too big
5. What the network learned: first-layer weights, mistakes, confusion matrix

Run:  python train.py   (about 2-3 minutes on a laptop CPU)
"""
import gzip
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nn import SGD, Adam, Dense, Dropout, Network, ReLU, gradient_check, train

BASE = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {
    "X_train": ("train-images-idx3-ubyte.gz", 16), "y_train": ("train-labels-idx1-ubyte.gz", 8),
    "X_test": ("t10k-images-idx3-ubyte.gz", 16), "y_test": ("t10k-labels-idx1-ubyte.gz", 8),
}
SEED = 0


def load_mnist():
    os.makedirs("data", exist_ok=True)
    out = {}
    for key, (name, offset) in FILES.items():
        path = os.path.join("data", name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE + name, path)
        raw = np.frombuffer(gzip.open(path).read(), dtype=np.uint8, offset=offset)
        out[key] = raw.reshape(-1, 784) / 255.0 if key.startswith("X") else raw.astype(int)
    return out


def mlp(sizes, init="he", dropout=0.0, seed=SEED):
    rng = np.random.default_rng(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Dense(a, b, init=init, rng=rng))
        if i < len(sizes) - 2:                 # no activation after the output layer
            layers.append(ReLU())
            if dropout:
                layers.append(Dropout(dropout, rng=rng))
    return Network(layers)


def main():
    os.makedirs("plots", exist_ok=True)
    d = load_mnist()
    # hold out the last 5,000 training images for validation; the test set is used once per model
    X_tr, y_tr = d["X_train"][:55_000], d["y_train"][:55_000]
    X_val, y_val = d["X_train"][55_000:], d["y_train"][55_000:]
    X_te, y_te = d["X_test"], d["y_test"]
    print(f"MNIST: {len(X_tr):,} train / {len(X_val):,} validation / {len(X_te):,} test, 28×28 = 784 pixels\n")
    results = {}

    # ---------- 1. gradient check ----------
    rng = np.random.default_rng(SEED)
    small = mlp([20, 16, 12, 10])
    err = gradient_check(small, rng.normal(size=(32, 20)), rng.integers(0, 10, 32), n_checks=30)
    results["gradient_check_max_rel_error"] = err
    print(f"1) Gradient check (backprop vs numerical): max relative error {err:.1e} "
          f"-> {'PASS' if err < 1e-6 else 'FAIL'}\n")

    # ---------- 2. depth ----------
    print("2) Architectures (Adam, lr 0.001, batch 128, 15 epochs)")
    configs = [
        ("Softmax regression (no hidden layer)", [784, 10], 0.0),
        ("1 hidden layer (128)", [784, 128, 10], 0.0),
        ("2 hidden layers (256-128) + dropout 0.2", [784, 256, 128, 10], 0.2),
    ]
    depth_rows, curves, nets = [], {}, {}
    for name, sizes, dp in configs:
        net = mlp(sizes, dropout=dp)
        h = train(net, Adam(net.parameters(), lr=1e-3), X_tr, y_tr, X_val, y_val, epochs=15,
                  rng=np.random.default_rng(SEED))
        test_acc = float((net.predict(X_te) == y_te).mean())
        depth_rows.append({"model": name, "params": net.n_params(), "val_acc": round(h["val_acc"][-1], 4),
                           "train_acc": round(h["train_acc"][-1], 4), "test_acc": round(test_acc, 4)})
        curves[name], nets[name] = h, net
        print(f"   {name:<42}{net.n_params():>9,} params   train {h['train_acc'][-1]:.4f}   "
              f"val {h['val_acc'][-1]:.4f}   TEST {test_acc:.4f}")
    results["architectures"] = depth_rows
    best_name = configs[-1][0]
    best = nets[best_name]

    # ---------- 3. initialisation ----------
    print("\n3) Initialisation (3 hidden layers 256-128-64, SGD + momentum, lr 0.05, 5 epochs)")
    init_rows, init_curves = [], {}
    for init in ["zeros", "small", "he"]:
        net = mlp([784, 256, 128, 64, 10], init=init)
        h = train(net, SGD(net.parameters(), lr=0.05, momentum=0.9), X_tr, y_tr, X_val, y_val, epochs=5,
                  rng=np.random.default_rng(SEED))
        init_curves[init] = h
        init_rows.append({"init": init, "val_acc_by_epoch": [round(a, 4) for a in h["val_acc"]]})
        print(f"   {init:<6} val acc by epoch: " + "  ".join(f"{a:.3f}" for a in h["val_acc"]))
    results["initialisation"] = init_rows

    # ---------- 4. learning rate ----------
    print("\n4) Learning rate (1 hidden layer, plain SGD, 5 epochs)")
    lr_rows, lr_curves = [], {}
    for lr in [0.001, 0.1, 5.0]:
        net = mlp([784, 128, 10])
        with np.errstate(all="ignore"):
            h = train(net, SGD(net.parameters(), lr=lr), X_tr, y_tr, X_val, y_val, epochs=5,
                      rng=np.random.default_rng(SEED))
        lr_curves[lr] = h
        lr_rows.append({"lr": lr, "train_loss_by_epoch": [round(l, 4) if np.isfinite(l) else None for l in h["train_loss"]],
                        "final_val_acc": round(h["val_acc"][-1], 4)})
        losses = "  ".join(f"{l:.3f}" if np.isfinite(l) else "nan" for l in h["train_loss"])
        print(f"   lr {lr:<6} loss by epoch: {losses}   -> val acc {h['val_acc'][-1]:.3f}")
    results["learning_rate"] = lr_rows

    # ---------- 5. what did it learn? ----------
    pred = best.predict(X_te)
    proba = best.predict_proba(X_te)
    wrong = np.where(pred != y_te)[0]
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y_te, pred), 1)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top_confusions = sorted(((int(off[i, j]), i, j) for i in range(10) for j in range(10) if off[i, j]), reverse=True)[:5]
    per_digit = (np.diag(cm) / cm.sum(1)).round(4)
    print(f"\n5) Best model makes {len(wrong)} mistakes on 10,000 test digits")
    print("   Most common confusions: " + ", ".join(f"{t}→{p} ({c})" for c, t, p in top_confusions))
    print(f"   Hardest digit: {int(per_digit.argmin())} ({per_digit.min():.1%}), "
          f"easiest: {int(per_digit.argmax())} ({per_digit.max():.1%})")
    results.update({"test_errors": int(len(wrong)), "top_confusions": [[t, p, c] for c, t, p in top_confusions],
                    "per_digit_accuracy": per_digit.tolist()})

    # ---------------- plots ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, h in curves.items():
        axes[0].plot(range(1, 16), h["train_loss"], label=name)
        axes[1].plot(range(1, 16), h["val_acc"], label=name)
    axes[0].set_title("Training loss")
    axes[0].set_yscale("log")
    axes[1].set_title("Validation accuracy")
    axes[1].set_ylim(0.9, 1.0)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig("plots/architectures.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for init, h in init_curves.items():
        axes[0].plot(range(1, 6), h["val_acc"], "o-", label={"zeros": "All zeros", "small": "Tiny random (σ=0.01)",
                                                             "he": "He init (σ=√(2/n_in))"}[init])
    axes[0].set_title("Initialisation (4-layer net, SGD)")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    for lr, h in lr_curves.items():
        loss = [l if np.isfinite(l) else np.nan for l in h["train_loss"]]
        axes[1].plot(range(1, len(loss) + 1), loss, "o-", label=f"lr = {lr}")
    axes[1].set_title("Learning rate (plain SGD)")
    axes[1].set_ylabel("Training loss")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig("plots/init_and_learning_rate.png", dpi=150)
    plt.close(fig)

    W = best.layers[0].W
    fig, axes = plt.subplots(3, 8, figsize=(9, 3.6))
    strongest = np.argsort(-np.abs(W).sum(0))[:24]
    for ax, j in zip(axes.ravel(), strongest):
        w = W[:, j].reshape(28, 28)
        lim = np.abs(w).max()
        ax.imshow(w, cmap="RdBu", vmin=-lim, vmax=lim)
        ax.axis("off")
    fig.suptitle("What first-layer neurons look for (red = positive weight, blue = negative)")
    fig.tight_layout()
    fig.savefig("plots/first_layer_weights.png", dpi=150)
    plt.close(fig)

    confident_wrong = wrong[np.argsort(-proba[wrong].max(1))][:16]
    fig, axes = plt.subplots(2, 8, figsize=(9, 2.9))
    for ax, i in zip(axes.ravel(), confident_wrong):
        ax.imshow(X_te[i].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"true {y_te[i]} → {pred[i]}\n{proba[i].max():.0%} sure", fontsize=8)
        ax.axis("off")
    fig.suptitle("The model's most confident mistakes")
    fig.tight_layout()
    fig.savefig("plots/confident_mistakes.png", dpi=150)
    plt.close(fig)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results.json and plots/")


if __name__ == "__main__":
    main()
