# Example digit

`seven.pgm` is an original synthetic drawing in ASCII P2 PGM format. It contains a single light digit on a black 28 × 28 canvas. It is included to make a no-download demonstration possible.

```bash
./build/digit_recognizer predict --model models/mnist_mlp.hdr --image examples/seven.pgm
```

Observed output: **7**, confidence **99.97%**. The sample is not a benchmark and was not used for training or validation.

You can open/edit a P2 file as text: the header declares the width, height, and maximum gray value; the remaining integers are row-major pixel intensities. A program that exports real grayscale PGM is preferable for drawing custom digits. Renaming a PNG or JPEG to `.pgm` does not convert it.

For an original MNIST test image after downloading data:

```bash
./build/digit_recognizer export --index 0 --output examples/mnist_sample.pgm
./build/digit_recognizer predict --model models/mnist_mlp.hdr --image examples/mnist_sample.pgm
```

The export prints the true label. The exported image already has MNIST preprocessing, so omit `--fit`.
