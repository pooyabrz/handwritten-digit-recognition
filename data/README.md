# MNIST data

Put the following **uncompressed** files in this directory:

| File | Samples | Size in bytes |
| --- | ---: | ---: |
| `train-images-idx3-ubyte` | 60,000 | 47,040,016 |
| `train-labels-idx1-ubyte` | 60,000 | 60,008 |
| `t10k-images-idx3-ubyte` | 10,000 | 7,840,016 |
| `t10k-labels-idx1-ubyte` | 10,000 | 10,008 |

The C++ reader implements IDX parsing itself. Images must have magic 2051 and dimensions 28 × 28; labels must have magic 2049 and values 0–9. Header integers are big-endian. Image/label counts and exact file sizes are validated. A `--limit` loads only the image prefix while still checking file lengths and all labels.

## Downloads

Use the [CVDF MNIST mirror](https://github.com/cvdfoundation/mnist), which links the following gzip archives:

- [Training images](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz)
- [Training labels](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz)
- [Test images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz)
- [Test labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz)

Extract each `.gz` archive; do not rename a compressed file to remove `.gz`. The program deliberately does not implement a gzip decoder or network client.

SHA-256 hashes of the compressed archives used for the bundled model:

| Archive | SHA-256 |
| --- | --- |
| `train-images-idx3-ubyte.gz` | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
| `train-labels-idx1-ubyte.gz` | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |
| `t10k-images-idx3-ubyte.gz` | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
| `t10k-labels-idx1-ubyte.gz` | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |

## PowerShell download and extraction

Run from the repository root. This helper uses PowerShell/.NET, not a C++ dependency:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
$names = @('train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
           't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte')
foreach ($name in $names) {
    $archivePath = Join-Path (Get-Location) "data/$name.gz"
    $outputPath = Join-Path (Get-Location) "data/$name"
    Invoke-WebRequest "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" -OutFile $archivePath
    $inputStream = [System.IO.File]::OpenRead($archivePath)
    try {
        $gzipStream = [System.IO.Compression.GZipStream]::new(
            $inputStream, [System.IO.Compression.CompressionMode]::Decompress)
        try {
            $outputStream = [System.IO.File]::Create($outputPath)
            try { $gzipStream.CopyTo($outputStream) }
            finally { $outputStream.Dispose() }
        } finally { $gzipStream.Dispose() }
    } finally { $inputStream.Dispose() }
    Remove-Item $archivePath
}
```

The training command defaults to a shuffled 54,000/6,000 training/validation split. Use the original 10,000-image test set only for final evaluation. Do not select hyperparameters or the best epoch by repeatedly checking the test split.

MNIST is credited to Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. The raw dataset is intentionally excluded from Git. Consult the dataset source for its authors' notices.
