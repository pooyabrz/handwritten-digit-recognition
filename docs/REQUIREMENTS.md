# PRD implementation mapping

## Functional requirements

| ID | Implementation | Verification |
| --- | --- | --- |
| FR-01 | P2/P5 grayscale PGM, resize to 28 × 28, normalization and input validation | `prediction` suite and CLI demo |
| FR-02 | Native IDX image/label parser; no gzip or image-library dependency | `dataset` suite and full MNIST run |
| FR-03 | Row-major 784-element inputs in [0, 1] | Dataset/PGM normalization and round-trip tests |
| FR-04 | Configurable MLP; default 784/128/64/10; initialization, ReLU, Softmax, forward/backward passes | Known forward result and all-parameter numerical gradient check |
| FR-05 | Mini-batch Adam, mean cross-entropy, configurable epochs/rate/batch, per-epoch accuracy/loss | Adam reference calculations, XOR, synthetic training, full MNIST run |
| FR-06 | Argmax digit and Softmax confidence; all ten class probabilities | `prediction` suite and `examples/seven.pgm` |
| FR-07 | Versioned portable binary format with CRC, architecture, and finite parameter checks | `model` round trips and malformed/corrupted file tests |
| FR-08 | Sample counts, correct/incorrect predictions, accuracy, loss, 10 × 10 confusion matrix | Known evaluation fixture and full 10,000-sample evaluation |

## Acceptance criteria

| ID | Evidence |
| --- | --- |
| AC-01 | GCC 14.2 C++17 builds; CMake has no third-party library dependencies |
| AC-02 | All four official MNIST IDX files were loaded in training/evaluation |
| AC-03 | Automated 784-element normalization checks |
| AC-04 | Known forward-propagation probabilities and stable Softmax tests |
| AC-05 | Numerical gradients, Adam weight/bias updates, loss reduction, and learned XOR |
| AC-06 | Ten complete epochs on 54,000 training samples, with 6,000 held out |
| AC-07 | Exact parameter/probability round trips and verified bundled model |
| AC-08 | End-to-end PGM prediction; bundled synthetic seven recognized as 7 |
| AC-09 | Full-test accuracy, incorrect count, and confusion matrix included |
| AC-10 | **97.87%** accuracy on 10,000 MNIST test images, exceeding 95% |

## Implementation decisions

- Both the requested menu and command-line subcommands are available.
- Variable-size custom PGM images can be resized; optional `--fit` adds aspect-preserving cropping/centering. IDX images must already be 28 × 28.
- Default model selection uses a validation split of the training data. The test dataset is reserved for final evaluation. This avoids selecting epochs with test results.
- Persistence saves inference parameters and architecture as required; exact optimizer-state resumption is outside this version.
- Dataset downloading/decompression is a setup step. The application itself remains standard-library-only.
- Linux was verified locally. Windows/macOS build/test jobs are configured in GitHub Actions and have not been executed in this local session.
- Accuracy is measured for the included model on MNIST. Other toolchains, seeds, training limits, or custom images can produce different results.

The excluded features from the PRD remain outside this project: no GUI, camera, multi-digit segmentation, CNN, letters, words, web application, or GPU backend.
