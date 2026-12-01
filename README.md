# Handwritten Digit Recognition in C++

A command-line handwritten digit classifier built from scratch in **C++17 using only the C++ Standard Library**. No OpenCV, Eigen, BLAS, TensorFlow, PyTorch, or external test framework.

The included model achieved **97.87% accuracy (9,787 / 10,000)** on the official MNIST test split. Training used 54,000 samples, with 6,000 held out for validation. See the [measured results](reports/RESULTS.md), [training history](reports/mnist_training.csv), and [confusion matrix](reports/mnist_confusion_matrix.csv).

## Features

- An MLP with configurable hidden layers; default: **784 → 128 → 64 → 10**.
- He/Xavier-style initialization, ReLU, stable Softmax, cross-entropy, backpropagation, and mini-batch Adam.
- A native big-endian MNIST IDX reader with header, dimension, label, and file-length checks.
- P2/P5 PGM input, including 16-bit binary pixels, bilinear resizing, polarity correction, and optional digit fitting/centering.
- Validation-based model selection, training CSV logs, test accuracy, and a 10 × 10 confusion matrix.
- Portable model files with architecture metadata, parameter-count validation, and CRC-32 integrity checks.
- Interactive menu plus scriptable `train`, `predict`, `evaluate`, and `export` commands.
- Six automated test suites and GitHub Actions for Linux, Windows, and macOS.

## Build

You need a C++17 compiler and CMake 3.16 or newer. GCC 9+, a recent Clang/Apple Clang, or Visual Studio 2019+ are suitable toolchains. CMake is a build tool; the application and tests use no third-party libraries. There are no package downloads or `FetchContent` dependencies in the build.

Run all commands from this repository's root directory.

### Linux / macOS

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

With CMake 3.16–3.19, use `(cd build && ctest --output-on-failure)` in place of `ctest --test-dir`.

### Windows (Visual Studio Developer PowerShell)

```powershell
cmake -S . -B build
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

With a Visual Studio generator, the executable is `build\Release\digit_recognizer.exe`. With a single-configuration generator such as Ninja, it is directly in `build`.

### Build without CMake

```bash
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Iinclude src/*.cpp -o digit_recognizer
```

Use a Release/optimized build for training. The implementation is single-threaded and does not require a GPU.

## Try the included model

You can run this demo without downloading MNIST:

```bash
./build/digit_recognizer predict --model models/mnist_mlp.hdr --image examples/seven.pgm
```

Observed result with the included model:

```text
Predicted digit: 7
Confidence: 99.97%
```

On Windows:

```powershell
.\build\Release\digit_recognizer.exe predict --model models/mnist_mlp.hdr --image examples/seven.pgm
```

The example is an original synthetic drawing. Confidence is the largest Softmax output; it is not a calibrated probability that the answer is correct. The classifier always chooses one of ten digits, so unusual images can receive confident incorrect predictions.

To open the interactive menu:

```bash
./build/digit_recognizer
```

## Download MNIST

The dataset is not bundled. Download and decompress the four IDX files into `data/`. The [data instructions](data/README.md) include source links, checksums, and a PowerShell alternative.

On Linux/macOS, using the optional system tools `curl` and `gzip`:

```bash
mkdir -p data
for name in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl --fail --location --output "data/$name.gz" "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" || exit 1
  gzip -df "data/$name.gz" || exit 1
done
```

The application reads the **uncompressed** IDX files. Gzip decompression and HTTP downloading are outside the C++ application, since neither is provided by the C++ Standard Library.

## Train

Defaults match the PRD: 10 epochs, batch size 32, learning rate 0.001, Adam, hidden layers 128 and 64.

```bash
./build/digit_recognizer train
```

This reads the training IDX files, reserves 10% for validation, writes `reports/training.csv`, and saves `models/trained_model.hdr`. Validation samples are never used for gradient updates. The saved model is the epoch with the highest validation accuracy, with lower validation loss breaking ties. The test split is not used during training or checkpoint selection.

To reproduce the included model's configuration:

```bash
./build/digit_recognizer train \
  --images data/train-images-idx3-ubyte \
  --labels data/train-labels-idx1-ubyte \
  --hidden 128,64 --epochs 10 --batch-size 32 \
  --learning-rate 0.001 --seed 42 --validation-split 0.1 \
  --model models/reproduced.hdr --csv reports/reproduced_training.csv
```

A quick experiment using fewer samples:

```bash
./build/digit_recognizer train --limit 2000 --epochs 3 --hidden 64,32
```

Training from a small subset is useful for a smoke test; the full-dataset accuracy does not apply to that run. Use `--validation-split 0` to train on all loaded samples and save the final epoch.

Training loss and accuracy are accumulated **before each mini-batch update**, across a changing model. Validation metrics are computed after the epoch using its fixed parameters. CSV accuracies are fractions in `[0, 1]`; console accuracies are percentages. A partial final batch is averaged by its actual sample count.

Initialization and shuffling use a configurable seed. Runs are reproducible with the same toolchain/build settings; standard-library random distributions/shuffling and floating-point arithmetic can differ across platforms. The measured result is from the included model, not an accuracy guarantee for every run or custom image.

## Evaluate

Evaluate your trained model on the separate test split:

```bash
./build/digit_recognizer evaluate --model models/trained_model.hdr
```

Evaluate the included model:

```bash
./build/digit_recognizer evaluate \
  --model models/mnist_mlp.hdr \
  --csv reports/rechecked_confusion.csv \
  --report reports/rechecked_evaluation.txt
```

Output includes total/correct/incorrect counts, accuracy, mean cross-entropy, and a confusion matrix with **actual labels in rows and predictions in columns**. Defaults save `reports/confusion_matrix.csv` and `reports/evaluation.txt`. `--limit N` evaluates a prefix and must not be reported as a full-test-set result.

## Predict your own digit

Save a grayscale image as PGM (`P2` or `P5`), with one digit in the image. PNG and JPEG files are not supported.

```bash
./build/digit_recognizer predict \
  --model models/mnist_mlp.hdr --image my_digit.pgm --fit
```

Preprocessing options:

| Option | Behavior |
| --- | --- |
| Default | Normalize intensities and bilinearly resize to 28 × 28. Existing 28 × 28 pixels are preserved. |
| `--polarity auto` | Default: invert when the mean border intensity exceeds 0.5. |
| `--polarity light-on-dark` | Preserve polarity; white/light strokes represent ink. |
| `--polarity dark-on-light` | Invert dark strokes on a white/light background. |
| `--fit` | Find pixels above 0.1, crop their bounding box, preserve aspect ratio within 20 × 20, pad to 28 × 28, then translate the center of mass to (13.5, 13.5). |

Use `--fit` for a custom drawing with margins or a different size. Omit it for an already prepared MNIST-like 28 × 28 image. Auto polarity is a border heuristic; specify a polarity for tightly cropped or unusual backgrounds. Blank images are rejected. This model was trained on MNIST, so photographs, unusual fonts, severe rotation, and multiple digits are outside its tested distribution.

Export a real MNIST test sample to check the full image workflow:

```bash
./build/digit_recognizer export --index 0 --output examples/mnist_sample.pgm
./build/digit_recognizer predict --model models/mnist_mlp.hdr --image examples/mnist_sample.pgm
```

The export command prints the true label. It accepts explicit `--images` and `--labels` paths, and its index is zero-based.

## Command reference

```bash
./build/digit_recognizer --help
./build/digit_recognizer train --help
```

| Command | Main options |
| --- | --- |
| `train` | `--images`, `--labels`, `--model`, `--epochs`, `--batch-size`, `--learning-rate`, `--hidden`, `--seed`, `--validation-split`, `--limit`, `--csv` |
| `predict` | `--image` (required), `--model`, `--polarity`, `--fit` |
| `evaluate` | `--images`, `--labels`, `--model`, `--limit`, `--csv`, `--report` |
| `export` | `--images`, `--labels`, `--index`, `--output` |

The default model path for train/predict/evaluate is `models/trained_model.hdr`. Specify `--model models/mnist_mlp.hdr` to use the bundled model. Paths are relative to the working directory; quote paths containing spaces. Unknown, duplicated, missing, and invalid options produce errors. Exit codes: `0` success, `1` file/runtime failure, `2` invalid command/options. Output artifacts at selected paths are replaced on a successful write.

## Source layout

| Location | Responsibility |
| --- | --- |
| `include/`, `src/Dataset.cpp` | IDX reading and byte-to-float normalization |
| `src/ImageProcessor.cpp` | PGM parsing, resizing, polarity, fitting, PGM export |
| `src/Activation.cpp` | ReLU, stable Softmax, log-sum-exp cross-entropy |
| `src/NeuralNetwork.cpp` | Initialization, forward/backward passes, batch gradients, Adam |
| `src/Trainer.cpp` | Split, shuffle, mini-batches, checkpoint selection, training logs |
| `src/Evaluation.cpp` | Accuracy, mean loss, confusion matrix, CSV output |
| `src/ModelManager.cpp` | Model serialization, integrity validation, safe replacement |
| `src/main.cpp` | Strict CLI parsing and interactive menu |
| `tests/` | Parser, numerical, persistence, training, and CLI tests |
| `models/`, `reports/`, `examples/` | Verified model, measured results, runnable sample |

See [algorithm notes](docs/ALGORITHMS.md), the [model format](docs/MODEL_FORMAT.md), [requirements mapping](docs/REQUIREMENTS.md), and the [model card](models/README.md).

## Tests and sanitizers

The tests do not download data or require MNIST. They use small generated fixtures, and their checks remain enabled in Release builds.

```bash
ctest --test-dir build --output-on-failure
```

On supported GCC/Clang platforms:

```bash
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DHDR_ENABLE_SANITIZERS=ON
cmake --build build-sanitize --parallel
ctest --test-dir build-sanitize --output-on-failure
```

Coverage includes a central-difference gradient check of every parameter in a small multilayer network, averaged batch gradients, Adam bias correction across multiple updates, XOR learning, malformed IDX/PGM/model files, binary whitespace preservation, 16-bit PGM samples, serialization round trips, validation-based selection, and full CLI workflows.

The GitHub workflow builds/tests on Linux, Windows, and macOS and adds a Linux sanitizer job. The included verification report distinguishes local results from configured CI coverage.

## Put it on GitHub

Extract the archive, open this folder, and create an empty GitHub repository. Then:

```bash
git init
git add .
git commit -m "Implement handwritten digit recognition in standard C++"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your repository's URL. The ignore rules exclude downloaded data and build products, while keeping the supplied model and measured reports. Review the MIT license and contributor name before publishing under your account.

## References and license

- [MNIST dataset and IDX format mirror maintained by CVDF](https://github.com/cvdfoundation/mnist).
- [PGM specification](https://netpbm.sourceforge.net/doc/pgm.html).
- Kingma and Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

Original C++ source, tests, and synthetic example are provided under the [MIT License](LICENSE). MNIST is a separate dataset attributed to Yann LeCun, Corinna Cortes, and Christopher J. C. Burges; its authors' notices apply to the dataset. It is not included in this repository.
