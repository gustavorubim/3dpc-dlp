# PC3D-SSL: self-supervised learning on 3D point clouds

Research implementation of MoCo v2 for raw 3D point clouds, comparing PointNet and a lightweight Set Transformer on ModelNet40 under limited supervision.

[Final report](FINAL_REPORT.md) · [Experiment guide](docs/experiment-guide.md) · [Contributing](CONTRIBUTING.md)

## Results reported in the project

The checked-in [final report](FINAL_REPORT.md) reports **71.0% vs. 59.6% linear-probe accuracy at 10% labels** for pretrained versus randomly initialized PointNet. Full-label fine-tuning reached 88.3%. These are experimental results from the study, not a fresh reproduction or a guarantee on other datasets.

![Label-efficiency study](figures/label_efficiency.png)

The project also evaluates retrieval, corruption robustness and 20 augmentation configurations. See the report for protocols, results and limitations.

## Quick start

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/) are required. The default Linux/Windows environment uses the configured CUDA wheel index; macOS uses the platform's standard PyTorch wheels.

```bash
git clone https://github.com/gustavorubim/3dpc-dlp.git
cd 3dpc-dlp
uv sync --extra dev
uv run pytest tests/ -v
```

A reduced training run (still downloads the dataset and performs training):

```bash
uv run python scripts/run_pipeline.py --quick
```

See [experiment guide](docs/experiment-guide.md) for full training, configuration overrides, ablations and hardware notes. The [default config](configs/default.yaml) and [ablation config](configs/augmentation_ablation.yaml) define the workflows.

## Data and reuse

[ModelNet40](https://modelnet.cs.princeton.edu/) is external research data, downloaded on first use. Check its terms before redistributing data or derived artifacts. No repository-wide license is declared; contact the rights holders before reuse or redistribution.

## Repository map

- [src/pc3d_ssl/](src/pc3d_ssl/): encoders, data and SSL implementation.
- [scripts/](scripts/): training, evaluation, plots and ablations.
- [tests/](tests/): synthetic unit tests (no ModelNet40 download).
- [figures/](figures/): existing report figures.
