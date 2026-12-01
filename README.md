# HERO-Net

**Heterogeneous Evidential Reconstruction and Uncertainty-Aware Temporal Forecasting for Charging Station Cold-Start**

Official implementation of HERO-Net, an inductive cold-start forecaster for public EV charging stations. Given only the past 72 hours of *observed* stations in a city together with static multi-modal context (geographic distance, street-view imagery, remote sensing), HERO-Net reconstructs the missing history of unobserved (cold-start) stations and forecasts the next 24 hours for **every** station.

## Method

HERO-Net couples two components:

1. **Heterogeneous evidential reconstruction (three graph experts + equal-weight fusion).** A shared time-conditioned geographic edge weight propagates three heterogeneous evidence streams over the station graph — DIST (neighbor load-history encoding), SVI (street-view semantics), RS (remote-sensing built environment). Each expert outputs a per-dimension Gaussian (μ, R) in a shared latent load space; the fused reconstruction is the equal-weight mean, whose variance R reflects cross-expert disagreement.
2. **Routed uncertainty-modulated GRU (UM-GRU).** AAS (observed) stations are routed to a plain GRU with their true history; VS (cold-start) stations follow a two-layer prior GRU driven only by static context and time encodings, followed by a Bayesian-style posterior update gated by a relative credibility gate that compares the reconstruction against the prior. Separate prediction heads per role avoid gradient interference.

Cold-start protocol: MoGERNN-style **random masking** — every training batch randomly masks ~30% of the high-quality stations as virtual cold-start (VS) targets whose history is zeroed, while all stations keep supervision on future horizons. AAS/VS are per-batch roles, not fixed station identities.

## Repository layout

```
code/
  model/            HERO-Net model definition
    config.py         ModelConfig (dimensions, P/F, switches)
    layers.py         shared building blocks (MLP, FiLM, SharedProj, Decoder)
    experts.py        three graph experts (DIST / SVI / RS) + shared edge weights
    fusion.py         expert fusion (mean_fusion = released configuration)
    um_gru.py         UM-GRU cell (prior GRU + credibility-gated posterior)
    model.py          ColdStartForecaster (full forward)
  data/
    build_dataset.py  raw-data → {city}.pt builder (needs proprietary raw data)
    city_dataset.py   CityWindowDataset + per-batch random-mask collate
    *.pt              pretrained checkpoints (8 cities)
  train.py          training entry
  eval.py           grouped AAS/VS evaluation entry
```

## Installation

Python ≥ 3.9 with `torch`, `numpy`, `pandas` (developed with torch 2.8, numpy 1.26, CUDA 12.8; evaluation also runs on CPU).

```bash
pip install -r requirements.txt
```

## Data

The load records come from a single charging-network operator (2023 hourly kWh of public stations across eight Chinese cities) and **cannot be redistributed**; they are therefore not part of this repository. The pipeline is released so that the method can be replayed on any compatible dataset.

A city dataset is a single `{city_pinyin}.pt` dict consumed by `data/city_dataset.py`. Key fields:

| field | shape | meaning |
|---|---|---|
| `x_norm`, `x_raw` | (N, T) | normalized / raw hourly load (log1p-zscore) |
| `tau` | (T, 16) | time-of-week encodings |
| `e_svi`, `e_rs` | (N, 32), (N, 64) | street-view / remote-sensing station embeddings |
| `dist_all` | (N, N) | pairwise distances (m) |
| `high_source` | (N,) | quality-filtered station pool used by the protocol |
| `active_mask`, `order_mask` | (N, T) | supervised (in-lifespan) hours / hours with orders |
| `windows_train/val/test` | (W,) | window start indices, temporal 70/15/15 split |
| `config` | dict | `P=72`, `F=24`, `stride`, feature dims |

`data/build_dataset.py` shows how such a file is assembled from raw inputs (point registry, hourly load exports, SVI segmentation proportions, DINO satellite features) — adapt the paths at the top of the file to your own data layout. **Note:** `build_dataset.py` expects the raw-input directories two levels above `code/` (mirroring the internal layout); when using your own data, either replicate that layout or edit the `ROOT`/`DATA` path constants.

## Usage

City names are passed in Chinese (`--city 成都`), matching the internal `CITY_PINYIN` mapping in `train.py` / `eval.py`.

**Train** (released configuration: routed split-head UM-GRU + mean fusion):

```bash
cd code
python train.py --city 杭州 --temporal um_gru_routed_split \
    --expert_ablation mean_fusion --epochs 50 --bs 32 \
    --mask_rate 0.3 --rec_loss_weight 0.01 --run_suffix meanab
```

(Chengdu uses `--bs 64`; see the paper for the protocol. A single run peaks at ≈4 GB GPU memory.)

**Evaluate** with the released checkpoints (already in `code/data/`):

```bash
python eval.py --city 杭州 --temporal um_gru_routed_split \
    --expert_ablation mean_fusion --run_suffix meanab
```

Outputs `data/{city}_eval_*.json` with VS / AAS MAE, RMSE, MAPE. Baseline comparisons and analysis variants (`--baseline`, `nocs_variant`, `noenv_variant`) referenced by the entry scripts are not part of this release.

## Pretrained weights

`code/data/{city}_model_best_um_gru_routed_split_expert_mean_fusion_meanab.pt` — best-validation checkpoints for the eight cities (≈2 MB each). Each file is a dict with the `state_dict`, the pickled `ModelConfig`, and the checkpoint epoch; loading requires this repository's `model.config` module (`torch.load(..., weights_only=False)`).

## Citation

The paper is under review; the citation entry will be added upon acceptance. If you use this code before then, please cite this repository.

## License

Released for academic research purposes.
