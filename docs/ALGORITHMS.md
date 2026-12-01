# Algorithm notes

## Representation

An IDX image is 784 row-major unsigned bytes. `Dataset::input` maps byte `p` to `float(p) / 255.0`, preserving MNIST's light strokes on a dark background. Pixels remain stored as bytes between batches, avoiding a permanent 188 MiB float copy of the training set.

Custom PGM images are divided by their declared `maxval`. Prediction can invert polarity and resize/fit a drawing; IDX training/evaluation do not apply those custom-image transformations.

## Network

The default architecture contains 109,386 trainable parameters:

| Connection | Weights | Biases | Activation |
| --- | ---: | ---: | --- |
| 784 → 128 | 100,352 | 128 | ReLU |
| 128 → 64 | 8,192 | 64 | ReLU |
| 64 → 10 | 640 | 10 | Softmax |

For a dense layer with input vector `a`, input width `I`, and output width `O`:

```text
z[o] = b[o] + sum_i(a[i] * W[i * O + o])
a_next[o] = max(0, z[o])             # hidden layers
```

Weights are input-major: each input's outgoing weights are contiguous. Forward propagation and gradient accumulation skip zero inputs/activations. Batch workspaces allocate per layer/batch, rather than per neuron. All matrix operations are ordinary C++ loops.

Hidden-layer weights use a zero-mean normal distribution with variance `2 / I`; output weights use variance `1 / I`. Biases start at zero.

## Stable Softmax and loss

For the output logits `z`:

```text
m = max(z)
p[k] = exp(z[k] - m) / sum_j(exp(z[j] - m))
loss = (m - z[true_label]) + log(sum_j(exp(z[j] - m)))
```

The loss is computed from logits with log-sum-exp, not from a clipped probability. Softmax exponentials and loss accumulation use double intermediates; parameters/activations are floats. Non-finite inputs, activations, model parameters, and Adam updates are rejected.

## Backpropagation

The combination of Softmax and cross-entropy gives:

```text
delta_output[k] = p[k] - (k == true_label ? 1 : 0)
dW[i,o] += a_previous[i] * delta[o]
db[o] += delta[o]
delta_previous[i] = sum_o(W[i,o] * delta[o]) * (a_previous[i] > 0)
```

The previous-layer expression is used for hidden ReLU layers. ReLU's derivative is zero at and below zero. All gradients are computed with the current parameters before any parameters are updated. Batch gradients are divided by the actual number of samples in the batch.

`NeuralNetwork::gradients` exposes the same analytical gradients used by training, allowing independent numerical checks through the public parameter API.

## Adam

Adam operates on each mean mini-batch gradient `g`:

```text
t += 1                             # once per mini-batch, across all epochs
m = 0.9 * m + 0.1 * g
v = 0.999 * v + 0.001 * g * g
m_hat = m / (1 - 0.9^t)
v_hat = v / (1 - 0.999^t)
parameter -= learning_rate * m_hat / (sqrt(v_hat) + 1e-8)
```

Weights and biases both have first/second moment state. The optimizer counter does not reset at epoch boundaries. The application starts a fresh model/optimizer for every `train` command. Model files contain inference parameters, not optimizer or shuffle state, so loading a model is not an exact continuation of training.

Reference: Kingma and Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

## Validation and testing

The training dataset is shuffled with the supplied seed. By default, the last 10% of that shuffled order is held out, and only the other 90% is updated. Training samples are reshuffled each epoch.

After every epoch, validation uses fixed current parameters. Model selection maximizes validation accuracy and uses validation loss to break exact accuracy ties. After training, the selected parameters are restored. With a zero validation split, the final epoch is retained.

The original MNIST test split is evaluated separately after model selection. Reports identify actual-label rows and predicted-label columns. Test metrics use a complete fixed model and do not alter its parameters.

## Numerical verification

`tests/test_network.cpp` checks every parameter in a small two-hidden-layer network using central differences:

```text
numerical_gradient[i] = (loss(theta + epsilon_i) - loss(theta - epsilon_i)) / (2 * epsilon)
```

The fixture keeps hidden units away from the ReLU kink and includes inactive hidden units and negative inputs. It also checks mean batch gradients against individual gradients, Adam bias correction across multiple updates, a known forward result, extreme logits, and learning XOR. These checks complement the measured MNIST result.
