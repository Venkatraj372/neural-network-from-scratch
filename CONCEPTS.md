# Day 7 — Core concepts

## 1. The neuron and the layer
A neuron computes a weighted sum of its inputs plus a bias, then applies a non-linear activation: a = f(w · x + b). A dense (fully connected) layer does this for many neurons at once: A = f(XW + b). Stacking layers lets the network build complex features out of simpler ones.

## 2. Why non-linear activations?
Without them, stacked layers collapse into one linear function (W2(W1x) = (W2W1)x), so depth adds nothing. Common choices:
- **ReLU (max(0, x)):** simple, fast, doesn't saturate for positive inputs. The default for hidden layers.
- **Sigmoid and tanh:** squash values, but their gradients vanish at the extremes.
- **GELU / SiLU:** smooth variants used in transformers.

## 3. Softmax and cross-entropy
Softmax turns raw scores (logits) into probabilities that sum to 1. Cross-entropy, −log p(true class), punishes confident wrong answers heavily. Combined, their gradient with respect to the logits is (p − one_hot) / n. Subtracting the max logit before exponentiating avoids overflow.

## 4. Backpropagation
The chain rule applied from the loss backward through every layer. Each layer receives dL/d(output), computes the gradients for its own parameters, and passes dL/d(input) to the layer before it. One backward pass costs roughly as much as two forward passes, which is what makes training large networks feasible.

## 5. Gradient checking
Numerical gradient = (L(w + ε) − L(w − ε)) / 2ε. Compare it with the backprop gradient by relative error: below 10⁻⁷ is excellent, 10⁻⁵ is suspicious, and anything larger is a bug. Use it in tests, not during training, since it's very slow.

## 6. Weight initialisation
- **Zeros:** every neuron is identical forever (the symmetry problem).
- **Too small:** activations shrink layer by layer and gradients vanish.
- **Too large:** activations explode.
- **Xavier/Glorot** (σ = √(1 / n_in), or √(2 / (n_in + n_out))) suits tanh and sigmoid.
- **He** (σ = √(2 / n_in)) suits ReLU, which zeroes half its inputs, hence the factor of 2.

## 7. Optimisers
- **SGD:** w −= lr · g, on mini-batches. Noisy but cheap.
- **Momentum:** accumulates a velocity, which smooths noise and speeds through ravines.
- **Adam:** momentum plus per-parameter scaling by recent gradient size (RMSProp), with bias correction for the first steps. A robust default; lr 1e-3 often just works.
- **Learning-rate schedules** (step decay, cosine, warm-up) help the final convergence.

## 8. Learning rate
Too small means slow progress. Too large means the loss oscillates or diverges, and with ReLU it can kill neurons permanently: a dead ReLU outputs 0 for every input, so its gradient is 0 and it never recovers. To find a good value, try a range on a log scale (1e-4 … 1) or run a learning-rate range test.

## 9. Mini-batches, epochs and batch size
An epoch is one pass over the training data. Mini-batches (e.g. 128) balance gradient accuracy against speed and use vectorised hardware efficiently. Shuffle every epoch.

## 10. Regularisation in neural networks
- **Dropout:** randomly zero activations during training; "inverted" dropout scales by 1/(1 − rate) so inference needs no change.
- **L2 weight decay**, **early stopping** on validation loss, **data augmentation** (shifts and rotations for images), and **batch normalisation** (also speeds up training).

## 11. Overfitting signs
Training accuracy near 100% while validation stalls (the 1-hidden-layer net: 99.8% train vs 98.2% val). Watch the train/validation gap, not just the loss.

## 12. Calibration
Networks are often overconfident: "100% sure" on wrong answers. Fixes include temperature scaling and label smoothing. Calibration matters whenever probabilities drive decisions, as with Day 6's fraud scores.

## Interview questions to practise
1. Walk through forward and backward propagation for a two-layer network.
2. Derive the gradient of softmax + cross-entropy with respect to the logits.
3. Why do we need non-linear activation functions?
4. What happens if you initialise all weights to zero? Why is He init used with ReLU?
5. What is a dead ReLU, and how can you prevent it? (Lower lr, Leaky ReLU, good init, batch norm.)
6. Compare SGD, momentum and Adam.
7. How do you know your backprop implementation is correct?
8. What does dropout do, and why is it turned off at inference?
9. Your training loss is stuck at 2.303 on a 10-class problem. What does that mean?
10. How do you diagnose overfitting vs underfitting in a neural network?
