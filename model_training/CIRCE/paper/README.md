# From drift circles to curling tracks with CIRCE at FCC-ee

The reference result uses **default CIRCE at epoch 14** with exponential
moving average (EMA) weights and five-pass hit reassignment. The network
predicts four coordinates and one seed logit per hit. Clustering operates
on the coordinates and the sigmoid of the logit.

## Additional files

| File | Contents |
| --- | --- |
| [1 · Numerical tables and plots](Additional%20file%201.pdf) | Tables S1–S12 and Figs. S1–S2, including counts, uncertainties and preliminary GGTF points digitised from the supplied plots |
| [2 · Data and code](Additional%20file%202.zip) | Plot inputs, event displays, clustering, validation grid, statistical checks, figure scripts and LaTeX sources for files 1 and 3 |
| [3 · Additional notes](Additional%20file%203.pdf) | Clustering choices, example tracks, CPU and ONNX benchmarks, and the rotation study |

Extract file 2 and follow its README to reproduce the plots and tables.
Its `plot-data/eos.csv` links to the original CERN EOS files, split into
980 training, 20 validation and 100 evaluation files. The 50,000 evaluation
events are 100 detector simulations of each of 500 generator collisions.
The experimental C++ benchmark uses the [pinned native inference code](https://github.com/andread3vita/MLBased-FCC-TrackFinder-training/tree/ae2d0a4d093b1d66478529f25fc51a3162c2fe51/model_training/CIRCE).

## Inference checkpoints

| Blocks / multivector / scalar channels | Parameters | Completed epochs | Other uses |
| --- | ---: | --- | --- |
| Small 6 / 8 / 96 | 693,102 | [8](weights/small-epoch08.ckpt), [16](weights/small-epoch16.ckpt) | [Step 100,000](weights/small-step100000.ckpt) for ONNX timings only |
| Default 8 / 12 / 64 | 759,822 | [8](weights/default-epoch08.ckpt), **[14](weights/default-epoch14.ckpt)**, [16](weights/default-epoch16.ckpt) | Epoch 16 for the CPU timing comparisons in Tables C1 and C2 |
| Large 10 / 16 / 64 | 1,333,878 | [8](weights/large-epoch08.ckpt) | Matched-epoch size comparison |

Each checkpoint includes the input geometry settings, architecture, EMA
tensors and algebra buffers. Both state dictionaries expose the EMA weights
for compatibility with the evaluation and export tools. Optimiser and
trainer state are omitted. Use these files for inference.

[weights.json](weights.json) maps each file to its original training checkpoint
in `plot-data/checkpoints.json` inside file 2. File hashes differ after export.
The EMA digest covers the sorted tensor names (UTF-8) followed individually
by their contiguous tensor bytes. [SHA256SUMS](SHA256SUMS) covers the
distributed files.

## Run one event

Use the [CIRCE environment](../setup_env.sh) and run from
`model_training/CIRCE` so the model can find its algebra tables. Set
`IDEA_PARQUET` to the directory containing the converted evaluation files.
The first two commands check the downloads and load all seven models on CPU.

```bash
(cd paper && sha256sum -c SHA256SUMS)
python -m paper.checkpoints
python -m zipfile -e "paper/Additional file 2.zip" paper/esm2
python - <<'PY'
import os
import torch
from paper.checkpoints import load_model
from paper.esm2.supplement.clustering import cluster
from src.dataset.parquet_dataset import IDEAParquetDataset

torch.set_num_threads(4)
data = IDEAParquetDataset(os.environ["IDEA_PARQUET"], seed_list=[1], max_hits_per_event=None)
hits = data[0]["features"]
model = load_model()  # default-epoch14.ckpt
with torch.inference_mode():
    pred = model(hits, [len(hits)])
labels = cluster(pred[:, :4].numpy(), pred[:, 4].sigmoid().numpy())
print(len(hits), "hits,", len(set(labels) - {-1}), "track candidates")
PY
```

Labels are in input hit order. A value of −1 means unassigned. For the
single-pass comparison, pass `method="baseline"` to `cluster`.
See the [ONNX instructions](../docs/ONNX_CPU_BENCHMARKS.md) to export any
of these checkpoints. Apply the same clustering to the ONNX predictions.
