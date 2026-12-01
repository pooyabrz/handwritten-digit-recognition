# Model file format, version 1

Models are portable little-endian binary files. The filename extension is conventional; `.hdr` is used here. Both the writer and reader require IEEE-754 32-bit `float`, checked at compile time. No C++ structs are dumped to disk, avoiding padding and host-endianness dependence.

## Header

| Byte offset | Size | Type | Meaning |
| ---: | ---: | --- | --- |
| 0 | 8 | Bytes | `48 44 52 4D 4C 50 0D 0A` (`HDRMLP` followed by CR LF) |
| 8 | 4 | uint32 LE | Version: `1` |
| 12 | 8 | uint64 LE | Number of bytes in the following payload |
| 20 | 4 | uint32 LE | CRC-32 of the entire payload |

CRC uses polynomial `0xEDB88320`, initial value `0xFFFFFFFF`, and final bitwise complement. It detects accidental corruption; it is not an authentication mechanism.

## Payload

| Order | Type | Meaning |
| --- | --- | --- |
| 1 | uint32 LE | Architecture length `K`, including input/output layers |
| 2 | `K` × uint32 LE | Layer widths |
| 3 | uint64 LE | Total number of parameters `P` |
| 4 | `P` × float32 LE | Weight and bias values |

Parameter ordering for each connection, in forward layer order:

1. All weights, with index `input_index * output_width + output_index`.
2. All output-neuron biases for that connection.

For architecture widths `n[0..K-1]`:

```text
P = sum_l(n[l-1] * n[l] + n[l])      for l = 1..K-1
payload_bytes = 4 + 4*K + 8 + 4*P
file_bytes = 24 + payload_bytes
```

The default network has `K = 4`, `P = 109386`, and a **437,596-byte** model file.

## Validation

The reader checks the signature, version, exact payload length, CRC, layer count, layer widths, expected parameter count, exact remaining byte count, and finiteness of every parameter. Extra trailing data is rejected.

Implementation limits:

- File size: at most 64 MiB.
- Architecture length: 2–8.
- Layer width: 1–4096; output width: 2–256.
- Total parameters: at most 10,000,000.
- Digit application: exactly 784 inputs and 10 outputs.

The generic network supports smaller architectures for experiments/tests; the digit CLI validates the digit-specific endpoints after loading.

## Saving and replacement

The writer creates a same-directory temporary file, verifies the write/close, then renames it to the destination. On platforms that permit replacement through rename, this is a single replacement operation. If replacement of an existing file is refused, the old file is moved to a backup, the new file is moved into place, and the previous file is restored if replacement fails. This fallback is not crash-atomic; an interrupted replacement may leave the previous model at a `.backup-*` path. Temporary files are cleaned up on ordinary error paths.

The file contains architecture and parameters only. Adam moments, update count, epochs, validation indices, and random-generator state are not persisted. Loaded networks start with a fresh optimizer state.
