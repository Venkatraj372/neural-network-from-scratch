# Day 7 / 30 — A Neural Network from Scratch (NumPy, Backprop and All)

A fully connected neural network written in pure NumPy, with no PyTorch or TensorFlow: dense layers, ReLU, dropout, softmax cross-entropy, **backpropagation**, and the SGD and Adam optimisers. Trained on MNIST handwritten digits, it reaches **98.32% test accuracy**.

Then four experiments on what makes neural networks train, or fail to.

Part of my **30 Days of AI** series, and the end of week 1 (ML fundamentals). Previous: [Day 1](https://github.com/Venkatraj372/linear-regression-from-scratch) · [Day 2](https://github.com/Venkatraj372/logistic-regression-from-scratch) · [Day 3](https://github.com/Venkatraj372/decision-tree-random-forest-from-scratch) · [Day 4](https://github.com/Venkatraj372/feature-engineering-sklearn-pipelines) · [Day 5](https://github.com/Venkatraj372/customer-segmentation-kmeans-pca) · [Day 6](https://github.com/Venkatraj372/insurance-fraud-detection)

## 1. Proving backprop is right: gradient check

For a sample of weights, compare the gradient from backpropagation with a numerical estimate, (L(w + ε) − L(w − ε)) / 2ε.

**Maximum relative error: 1.9 × 10⁻⁷ → PASS.** Anything below about 10⁻⁶ means the calculus in the code is correct.

## 2. Hidden layers matter

Adam (lr 0.001), batch size 128, 15 epochs. 55,000 training images, 5,000 for validation, and 10,000 test images used once per model.

| Model | Parameters | Train acc | Val acc | **Test acc** |
|---|---|---|---|---|
| Softmax regression (no hidden layer) | 7,850 | 93.3% | 94.4% | 92.73% |
| 1 hidden layer (128 ReLU) | 101,770 | 99.8% | 98.2% | 97.84% |
| **2 hidden layers (256-128) + dropout 0.2** | 235,146 | 99.8% | 98.4% | **98.32%** |

![Architectures](plots/architectures.png)

Softmax regression is Day 2's logistic regression extended to 10 classes: a straight-line boundary in pixel space. One hidden layer cuts the error rate by **70%** (7.3% → 2.2%). Dropout keeps the deeper network's training loss from racing to zero, and it generalises best.

## 3. Initialisation: all zeros never learns

Four-layer network (256-128-64), SGD with momentum, lr 0.05:

| Initialisation | Val acc after epoch 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| All zeros | 10.6% | 10.6% | 10.6% | 10.6% | 10.6% |
| Tiny random (σ = 0.01) | 17.1% | 94.8% | 96.6% | 97.1% | 97.3% |
| **He (σ = √(2 / n_in))** | **97.0%** | 97.7% | 97.7% | 96.9% | 98.0% |

- **All zeros:** every neuron in a layer computes the same thing and gets the same gradient, so they stay identical forever. The network is stuck at chance level (one class, 10.6%).
- **Tiny random weights** shrink the signal layer after layer, so the first epoch is nearly wasted.
- **He initialisation** scales weights to the layer's input size so signals keep a steady size through ReLU layers, giving 97% after a single epoch.

## 4. Learning rate: too small, right, too big

One hidden layer, plain SGD:

| Learning rate | Loss after 5 epochs | Val acc |
|---|---|---|
| 0.001 (too small) | 1.168, still falling slowly | 81.3% |
| **0.1** | **0.156** | **96.6%** |
| 5.0 (too big) | 2.321, stuck | 9.9% |

![Initialisation and learning rate](plots/init_and_learning_rate.png)

At lr = 5.0, one huge early update pushed every neuron's input negative, and **all 128 hidden ReLU neurons died**: they output zero for every image, so their gradient is zero and they never recover. The network can then only predict equal probabilities for all 10 digits, and the loss sits at ln(10) = 2.303. At lr = 0.1, no neurons died.

## 5. What the network learned

![First-layer weights](plots/first_layer_weights.png)

Each first-layer neuron becomes a 28×28 pattern detector for strokes, curves and loops in particular positions (red pixels push the neuron up, blue push it down).

The best model makes **168 mistakes in 10,000 test digits**. The most common confusions are 9 → 4 and 7 → 2 (8 each), then 5 → 3 and 4 → 9 (7 each). The hardest digit is 7 (97.7% correct) and the easiest is 1 (99.6%).

![Confident mistakes](plots/confident_mistakes.png)

Several of the most confident mistakes are genuinely ambiguous even to a human. Note that 100% confidence on a wrong answer is a known weakness: neural network probabilities are often overconfident.

## What I learned

1. **Backprop is just the chain rule,** applied layer by layer in reverse. Each layer only needs to know its own local gradient.
2. **Softmax + cross-entropy has a beautiful gradient:** (predicted probabilities − one-hot labels) / n. It's the same shape as Days 1 and 2.
3. **Always gradient-check a hand-written backward pass.** A sign error can still "train," just badly.
4. **Initialisation breaks symmetry and sets signal scale.** Zeros never learn; He init is the standard for ReLU.
5. **The learning rate is the most important hyperparameter.** Too high can kill a network permanently (dead ReLUs), not just slow it down.
6. **Adam needs less tuning than SGD** because it adapts the step size for every weight.

## How it works

```
forward:   x → Dense(W1, b1) → ReLU → Dropout → Dense(W2, b2) → ReLU → Dropout → Dense(W3, b3) → softmax → p
loss:      L = −mean(log p[true class])

backward:  dL/dlogits = (p − one_hot) / n
           Dense:  dW = xᵀ · grad,   db = Σ grad,   dx = grad · Wᵀ
           ReLU:   dx = grad × (x > 0)
           Dropout: dx = grad × mask

Adam:      m = β1·m + (1 − β1)·g;   v = β2·v + (1 − β2)·g²
           w −= lr · m̂ / (√v̂ + ε)   (m̂, v̂ bias-corrected)
```

## Run it

```bash
pip install -r requirements.txt
python train.py   # about 2 minutes on a laptop CPU; downloads MNIST (~11 MB) on the first run
pytest -q         # 6 tests: gradient check, stable softmax, ln(10) loss, dropout, learning, symmetry
```

## Files

- `nn.py`: `Dense`, `ReLU`, `Dropout`, `SoftmaxCrossEntropy`, `Network`, `SGD`, `Adam`, `train`, `gradient_check`
- `train.py`: all five experiments and plots
- `test_nn.py`: unit tests
- `CONCEPTS.md`: study notes and interview questions

Dataset: MNIST (LeCun, Cortes & Burges), 70,000 28×28 grayscale digits, loaded from a [GitHub mirror](https://github.com/fgnt/mnist).
