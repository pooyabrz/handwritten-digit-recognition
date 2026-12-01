# Measured MNIST results

Run date: **2026-12-01**.

## Result

| Metric | Measured value |
| --- | ---: |
| Test images | 10,000 |
| Correct predictions | 9,787 |
| Incorrect predictions | 213 |
| Test accuracy | **97.87%** |
| Mean test cross-entropy | 0.083351 |
| Selected epoch | 8 of 10 |
| Selected validation accuracy | 97.6167% |

This is a full evaluation of the original MNIST test split, not a synthetic fixture or a subset. The checkpoint was selected using the validation split only. The reported confusion matrix accounts for all 10,000 test images.

Files:

- [Complete training history](mnist_training.csv), with fractional accuracy and epoch timings.
- [Evaluation output](mnist_evaluation.txt), including all confusion matrix counts.
- [Confusion matrix CSV](mnist_confusion_matrix.csv), actual-label rows, predicted-label columns.
- [Pretrained model and provenance](../models/README.md).
- [Automated verification](VERIFICATION.md).

## Configuration

The network was 784/128/64/10, with ReLU hidden layers and Softmax output. It used the default ten epochs, batch size 32, Adam learning rate 0.001, and seed 42. A seeded shuffle reserved 6,000 of the 60,000 training images for validation; 54,000 images were updated each epoch. No augmentation was applied. The model from epoch 8 had the best validation accuracy and was restored before saving.

The run used GCC 14.2.0 on Linux x86_64 with `-std=c++17 -O3`, using only the C++ Standard Library. Summed epoch time was about 21.37 seconds in this execution environment; loading, build, and report writing are excluded. This is an environment-specific measurement, not a desktop performance promise.

## Reproduce

Download/decompress the files described in [data/README.md](../data/README.md), then run from the project root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

./build/digit_recognizer train \
  --images data/train-images-idx3-ubyte \
  --labels data/train-labels-idx1-ubyte \
  --hidden 128,64 --epochs 10 --batch-size 32 \
  --learning-rate 0.001 --seed 42 --validation-split 0.1 \
  --model models/reproduced.hdr --csv reports/reproduced_training.csv

./build/digit_recognizer evaluate \
  --images data/t10k-images-idx3-ubyte \
  --labels data/t10k-labels-idx1-ubyte \
  --model models/reproduced.hdr \
  --csv reports/reproduced_confusion.csv --report reports/reproduced_evaluation.txt
```

To verify exactly the bundled model, change the evaluation model path to `models/mnist_mlp.hdr`. Different standard libraries, compiler settings, or hardware can change training's random sequences and floating-point results; the included file fixes the measured model's parameters.
