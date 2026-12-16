# Neural Networks Project · Error Tolerant Associative Memory

This project implements Chapter 6 ETAM Eqs. (7–12) on binarized MNIST. Part I uses 784 image neurons with clipped 5×5 neighborhoods. Part II adds 96 template neurons and starts synchronous recall with 96 literal zeros. Both parts use the same stratified 55,000-image fit and 5,000-image holdout. The calibration and supervised cue sections are additional experiments with their own controls.

| Experiment | Reported result |
| --- | --- |
| Part I, clean image recall | 99.72% pixel accuracy and 44.22% exact recovery |
| Part II, strict whole-state ETAM | 24.42% held-out digit accuracy and 429 exact templates |
| Bitmap-ridge calibration, one-pass correlation | 81.16% on the holdout and 82.47% on the official test |
| Matched bitmap-ridge controls, official test | 78.25% with Hebbian fields and 84.29% directly from pixels |
| Supervised continuous cues with ETAM | 99.48% on the holdout and 99.53% on the official test |
| Supervised cue ensemble alone, analog readout | 99.44% on the holdout and 99.63% on the official test |

## Setup and core experiment

Use Python 3.11 and run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m etam.verify --samples-per-letter 1000 --flip-counts 10 20 30 40 \
  --output etam_results/chapter_verification.json
python -m etam
python -m etam --part 2 --seed 2027 --output-dir etam_results/replication
```

The loader downloads and verifies the required MNIST archives on first use and caches them in `data/mnist`. Pixel intensities above 127 are encoded as +1 and the rest as −1. The training commands select CUDA when available. Use `--device cpu` or `--device cuda:0` to select a device explicitly and `--part 1` or `--part 2` to run a single part.

## Additional experiments and report figures

Run these after the core experiments. The convolutional cue experiment trains two encoders for each seed and benefits from a GPU. The figure scripts use DejaVu Sans Mono to render the code panels.

```bash
python -m etam.calibrate --official-test
python -m etam.calibrate --seed 2027
python -m etam.compare_fields
python -m etam.compare_feedback
python -m etam.improve
python -m etam.improve --seed 2027 --skip-official-test
python -m etam.diagnostics
python etam_report/make_tables.py
python etam_report/make_figures.py
python etam_report/make_diagnostics_figures.py
python -m etam.tsne
```

## Source and outputs

| Path | Purpose |
| --- | --- |
| `etam/__main__.py` | Run both assigned experiments and save results |
| `etam/data.py` | Prepare the holdouts, digit templates, and Chapter 6 letter fixture |
| `etam/model.py` | Set connection masks and fit masked Hebbian and ETAM weights |
| `etam/recall.py` | Run synchronous recall and measure reconstruction and classification |
| `etam/verify.py` | Check toy cases and reproduce the Chapter 6 letter experiment |
| `etam/calibrate.py` | Fit and evaluate one-pass field calibration |
| `etam/compare_feedback.py` | Isolate image updates and template feedback in the saved zero-cue ETAM fits |
| `etam/compare_fields.py` | Compare the same ridge readout on pixels, Hebbian fields, and ETAM fields |
| `etam/improve.py` | Evaluate supplementary denoising and supervised template cues |
| `etam/diagnostics.py` | Measure trajectories, partial cues, margins, and geometric robustness |
| `etam/tsne.py` | Plot neighborhoods in the saved template fields |
| `tsne_plot.py` | Shared t-SNE rendering and neighborhood statistics |
| `hw1/data.py` | Shared IDX reader, checksum verification, and MNIST caching |
| `etam_report/make_*.py` | Rebuild the LaTeX result tables, figures, and code panels |

Experiment JSON, model weights, and split indices are written under `etam_results/`. The report scripts write `etam_report/tables.tex` and the plots in `etam_report/figures/`.

The [project sheet](https://www.csie.ntu.edu.tw/~cyliou/red/appendix_paper_j.15.pdf), [Chapter 6](https://www.csie.ntu.edu.tw/~cyliou/red/NN/Classinfo/ETAM.pdf), and [ETAM demos](https://www.csie.ntu.edu.tw/~cyliou/red/demo/hairy/index.html) describe the assigned model. Chapter 6 Fig. 7 shows letters A–J. The MNIST experiments use original decimal bitmaps, and the chapter verification uses the published letters.
