# Verification record

Verified on **2026-12-01**, Linux x86_64, GCC 14.2.0, C++17.

## Release build

The project was compiled both directly with GCC and through the supplied CMake configuration. The final CMake build enabled `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` and completed without compiler warnings.

All six CTest suites passed:

| Suite | Checks |
| --- | --- |
| `dataset` | Big-endian IDX headers; normalized 784-element inputs; limits; counts, dimensions, invalid labels, missing/truncated/oversized files |
| `network` | Known forward result; stable Softmax/extreme logits; every-parameter central differences; mean batch gradients; three-step Adam reference; XOR learning; invalid inputs/configuration |
| `prediction` | P2/P5 parsing; binary whitespace; CRLF; 16-bit samples; resize/normalization round trip; polarity; fitting/centering; known prediction and confusion counts; malformed/blank images |
| `model` | Exact parameter/probability round trip; replacement; CRC mismatch; truncation; trailing data; invalid signature/version/dimensions/counts; non-finite parameters even with valid CRC |
| `training` | Synthetic digit-pattern learning; held-out validation; partial final batch; best-accuracy epoch selection; saved model; final-epoch policy; invalid options |
| `cli` | Train → save → load → evaluate; IDX export → PGM predict; output artifacts; interactive menu; invalid/duplicated/missing options and error exit codes |

Tests use generated fixtures and do not require a downloaded dataset. Assertions are explicit runtime checks, so Release optimization does not disable them.

## Sanitizers

The Debug build used AddressSanitizer and UndefinedBehaviorSanitizer. All six suites passed with:

```bash
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize --output-on-failure
```

LeakSanitizer cannot operate under the tracing used by this execution environment, so leak detection was disabled for the local run. No leak-check result is claimed. The GitHub workflow does not disable leak detection.

## Full MNIST run and demo

- Loaded the original 60,000 training images and labels from the checked archives.
- Trained ten epochs on 54,000 samples with a 6,000-sample validation holdout.
- Restored and saved epoch 8 using validation accuracy only.
- Loaded the saved model and evaluated all 10,000 test images: **9,787 correct, 213 incorrect, 97.87% accuracy**.
- Verified the final CMake executable produces the same evaluation report/confusion matrix for the bundled model.
- Exported test index 0 to PGM, loaded it through the PGM prediction path, and recognized the actual digit 7.
- Recognized the supplied original synthetic `examples/seven.pgm` as 7 with 99.97% Softmax confidence.

The included [results](RESULTS.md), [training CSV](mnist_training.csv), [evaluation output](mnist_evaluation.txt), and [confusion matrix](mnist_confusion_matrix.csv) are measured artifacts from this run.

## Portability scope

The implementation uses only standard C++17 facilities. GitHub Actions is configured to compile and run the suites on Linux, Windows, and macOS, with an additional Linux sanitizer job. Windows and macOS jobs were not executed in this local session; their status will be available after pushing the repository and running its workflow.
