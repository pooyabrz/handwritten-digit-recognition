# Included model

`mnist_mlp.hdr` is a model trained by this C++ implementation. You can use it without downloading a dataset:

```bash
./build/digit_recognizer predict --model models/mnist_mlp.hdr --image examples/seven.pgm
```

## Model card

| Property | Value |
| --- | --- |
| Task | Single handwritten digit classification, classes 0–9 |
| Architecture | 784 → 128 ReLU → 64 ReLU → 10 Softmax |
| Parameters | 109,386 |
| Training source | Original MNIST training IDX split via the CVDF mirror |
| Training / validation samples | 54,000 / 6,000, shuffled holdout from the 60,000 training images |
| Epochs | 10 |
| Batch size | 32 |
| Adam learning rate | 0.001 |
| Adam beta1 / beta2 / epsilon | 0.9 / 0.999 / 1e-8 |
| Seed | 42 for initialization and training shuffle |
| Selected epoch | 8, highest validation accuracy; ties broken by validation loss |
| Selected validation accuracy | 97.6167% |
| Test source | Original MNIST test IDX split, separate from training/validation |
| Test accuracy | **97.87%**, 9,787 correct out of 10,000 |
| Format | Version 1, little-endian float32 with payload CRC-32 |
| File size | 437,596 bytes |
| SHA-256 | `42180d28d9f6b7b1aead1465c2bb3612e750b3e6a65bf44ec9d9e035deda2554` |
| Run date | 2026-12-01 |

The test dataset was evaluated after validation-based checkpoint selection. It did not control parameter updates or selection of the saved epoch. No data augmentation or external ML/image library was used.

The model expects 28 × 28 grayscale inputs, light strokes on a black background, scaled to [0, 1]. Prediction supports polarity correction and optional fitting for custom drawings. Performance on photographs, unusual fonts, severe rotations, and other distributions has not been measured. Softmax scores are uncalibrated. Blank image rejection is an input check, not an out-of-distribution detector.

The model file saves inference parameters only. Loading resets Adam state; exact training resumption is not supported. The default `train` output, `trained_model.hdr`, is ignored by Git so experiments do not replace this included model unless you explicitly select its path.

For reproducible configuration, dataset checksums, evaluation commands, and complete confusion counts, see [results](../reports/RESULTS.md), [training CSV](../reports/mnist_training.csv), and [data instructions](../data/README.md).
