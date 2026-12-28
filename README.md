# Univariate BifurcationGAN

A GAN for **univariate time-series augmentation** whose generator follows **Hopf-bifurcation dynamics**: a learnable bifurcation parameter lets the model represent both steady and oscillatory regimes. This repository benchmarks it against standard GAN baselines on 15 datasets from the [aeon](https://www.aeon-toolkit.org/) archive.

## Models

| Model | Role |
|---|---|
| **BifurcationGAN** | Proposed: Hopf-bifurcation dynamics in the generator |
| Vanilla GAN, WGAN, WGAN-GP | GAN baselines |
| TTS-GAN | Time-series GAN baseline |
| Diffusion-TS | Diffusion baseline (`train_diffusion_ts.py`) |

Datasets: ECG5000, FordB, CBF, ScreenType, StrawBerry, Yoga, EOGHorizonSignal, Fungi, GestureMidAirD1, InsectEPGRegularTrain, MelbournePedestrian, PigCVP, PowerCons, SemgHandMovement, GunPointAgeSpan.

## Quick start

```bash
git clone https://github.com/avokhuese/Univariate-BifurcationGAN.git
cd Univariate-BifurcationGAN
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python test_bifurcation_gan_minimal.py          # ~1 min smoke test on synthetic data
python run_univariate.py --list                 # available datasets and models
python run_univariate.py --mode train --dataset ECG5000 --model bifurcation_gan --epochs 100
python main_univariate_pipeline.py           # full benchmark (hours)
```

`run_univariate.py --help` lists the other modes (evaluation, ablation, visualisation, export).

## Repository layout

| File | Purpose |
|---|---|
| `config_univariate.py` | Datasets, architecture and training settings |
| `models_univariate.py`, `baseline_models_univariate.py` | BifurcationGAN and baselines |
| `gan_framework_univariate.py` | Training framework |
| `data_loader_univariate*.py` | aeon loading, cleaning and windowing |
| `evaluation_univariate.py` | FID, MMD, precision/recall and quality metrics |
| `main_univariate_pipeline.py`, `run_univariate.py` | Benchmark pipeline and CLI |

## The BifurcationGAN family

| Repository | What it contains |
|---|---|
| [Oscillatory-BifurcationGAN](https://github.com/avokhuese/Oscillatory-BifurcationGAN) | OB-GAN (coupled oscillators + Hopf dynamics), 6 baselines, ablation and training-dynamics studies |
| [Univariate-BifurcationGAN](https://github.com/avokhuese/Univariate-BifurcationGAN) | BifurcationGAN benchmark on 15 univariate aeon datasets, incl. a Diffusion-TS comparison |
| [Multivariate-BifurcationGAN](https://github.com/avokhuese/Multivariate-BifurcationGAN) | BifurcationGAN benchmark on 15 multivariate aeon datasets |
| [bifurcationGAN](https://github.com/avokhuese/bifurcationGAN) | Original exploratory notebook and pretrained weights |

## Citation

```bibtex
@article{victor2025bifurcationgan,
  title  = {BifurcationGAN: Dynamical Systems-Inspired Generative Models for Robust Time-Series Augmentation},
  author = {Victor, Alexander Okhuese and Ali, Muhammad Intizar},
  year   = {2025}
}
```

Datasets come from the aeon toolkit (Middlehurst et al., *JMLR* 25(289), 2024); please cite it as well.

## Commercial use

The code is released under the licence in this repository. For production use (hosted training, a maintained Python package, privacy/fidelity reporting, or a paid pilot on your own data), contact the author via the [GitHub profile](https://github.com/avokhuese).

Licence: MIT (see `Licence.txt`).
