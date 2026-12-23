# Revisiting Adaptive Multiscale Attention (AMA) for Tabular Data

Final project for CS531 Data Science. It reproduces, fairly benchmarks and tests the explanations of
Dentamaro et al., *An Interpretable Adaptive Multiscale Attention Deep Neural Network for Tabular Data*, IEEE TNNLS 36(4), 2025.

- Report: [docs/report.pdf](docs/report.pdf)
- Slides: [docs/slides.pptx](docs/slides.pptx)

LLM use is declared in the report, in the section "Declaration of LLM use".

## Setup (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126   # without a GPU: drop --index-url
pip install -r requirements.txt
pytest
```

`requirements-lock.txt` lists the exact versions used. Datasets are downloaded and cached in `data/raw/` on the first run.

Quick demo (a few seconds per model): `python -m src.eval.quick_run`

Nested cross-validation demo, the RQ2 pipeline with 3 Optuna trials instead of 20 (about 30 s): `python -m src.eval.demo_nested`

## Reproducing the results

| Step | Command | Output |
|---|---|---|
| Exploratory analysis | `python -m src.data.eda` | `figures/eda_*.png` |
| RQ1, RQ2, RQ4 (CPU) | `python -m src.eval.run_all --workers 5` | `results/rq*_log.csv` |
| RQ1, RQ2, RQ4 (AMA on Arrhythmia, GPU) | `python -m src.eval.run_all --gpu --workers 2` | `results/rq*_log_gpu.csv` |
| RQ3 | `python -m src.interpret.rq3 run` (then `stability`, `table7`) `--workers 5` | `results/rq3_*.csv` |
| RQ4 diagnostics | `python -m src.eval.init_diagnostics` | `results/rq4_*.csv` |
| Tables and figures for RQ1, RQ2, RQ4 | `python -m src.eval.analyze` | `results/`, `figures/` |
| Tables and figures for RQ3 | `python -m src.interpret.analyze` | `results/`, `figures/` |
| Cross-check of the paper's Table VII | `python -m src.interpret.table7_triples` | `results/rq3_table7_triples.csv` |
| Diagrams and slide figures | `python -m src.diagrams`, `python -m src.slide_figures` | `figures/diagram_*.png`, `figures/slide_*.png` |
| Report | `python report/build_report.py`, then `python tools/render.py docs/report.docx` | `docs/report.docx`, `.pdf` |
| Slides | `python report/build_slides.py`, then `python tools/render.py docs/slides.pptx` | `docs/slides.pptx`, `.pdf` |

Experiments save their results after every fold. After an interruption, run the same command again to continue.
`rq3 stability` and `rq3 table7` are short and always start from the beginning.
Each process that loads PyTorch needs about 1 GB of memory, so lower `--workers` on a small machine.
Building the report and the PDFs requires Microsoft Office on Windows.

## Structure

```
src/data/       data loading, exploratory analysis, synthetic data, in-fold preprocessing
src/models/     AMA architecture, training loop, configuration and search space of every model
src/eval/       nested cross-validation, statistical tests, analysis of RQ1, RQ2, RQ4
src/interpret/  explanation methods and faithfulness experiments (RQ3)
configs/        values transcribed from the paper (Tables II, V, VII)
report/         report text and the scripts that build the Word file and the slides
tests/          unit tests
```
