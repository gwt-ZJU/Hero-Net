# -*- coding: utf-8 -*-
"""分组评估 (AAS / VS), 对齐 MoGERNN 论文 Table2 口径。

加载 {pinyin}_model_best{tag}.pt, 在 test split 上分组:
  - AAS (Always Available Sensor) = source 站: 历史保留 (训练时观测到)。
  - VS  (Virtual Sensor)          = target 站: 历史置零 (模拟未观测)。
分别报 MAPE / MAE / RMSE (MAPE 在真实 kWh 空间, 仅 |y|>阈值处)。

用法:
  python code/eval.py --city 成都 --temporal um_gru
  python code/eval.py --city 成都 --temporal gru
"""
import sys
import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from functools import partial

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "baselines"))
from model.config import ModelConfig
from model.model import ColdStartForecaster
try:  # 分析变体不随本仓库发布 (nocs_variant / noenv_variant 不可用)
    from model.model_v_nocs import NoCSVariant
    from model.model_v_noenv import NoEnvVariant
except ImportError:
    NoCSVariant = NoEnvVariant = None
from data.city_dataset import CityWindowDataset, collate_dict
from train import denorm
try:  # 对比基线不随本仓库发布 (--baseline 不可用)
    from baselines import (
        IGNNK, FUNS, O_kriging_ED, TGCN, GMSDR, INCREASE, UIGNN,
        TemporalGRU, TemporalLSTM, TemporalTransformer,
        ASTGRN, AMGCN, DASGCN, ResiDualNet, KARN,
    )
except ImportError:
    pass

CITY_PINYIN = {"成都": "chengdu", "重庆": "chongqing", "广州": "guangzhou",
               "杭州": "hangzhou", "南京": "nanjing", "三亚": "sanya",
               "深圳": "shenzhen", "苏州": "suzhou", "武汉": "wuhan", "西安": "xian"}


def group_metrics(mu, y, w, nmu, nsig, mape_min_kwh=1.0):
    """给一组 (mu, y, w) 算 MAPE/MAE/RMSE。w 为监督掩码 (active * group)。
    全部在真实 kWh 空间算 MAE/RMSE/MAPE, 与论文口径一致。"""
    dev = y.device
    nmu, nsig = nmu.to(dev), nsig.to(dev)
    y_raw = denorm(y, nmu, nsig).clamp(min=0)
    mu_raw = denorm(mu, nmu, nsig).clamp(min=0)
    err = (y_raw - mu_raw).abs() * w
    n = w.sum().item() + 1e-9
    mae = err.sum().item() / n
    rmse = (((y_raw - mu_raw).pow(2) * w).sum().item() / n) ** 0.5
    ape_m = w * (y_raw > mape_min_kwh).float()
    ape = ((y_raw - mu_raw).abs() / (y_raw + 1e-6)) * ape_m
    mape = (ape.sum().item() / (ape_m.sum().item() + 1e-9)) * 100.0
    return {"mape": mape, "mae": mae, "rmse": rmse, "n": float(w.sum().item())}


def run_eval(model, loader, device, norm_stats, mape_min_kwh=1.0):
    """在 test split 上分组累加。source=AAS, target=VS。
    用拼接全量再算指标 (避免逐 batch 平均的偏差)。"""
    model.eval()
    nmu, nsig = norm_stats
    mus_all, ys_all = [], []
    wm_aas_all, wm_vs_all = [], []
    with torch.no_grad():
        for batch in loader:
            for k in ["x", "tau", "dist", "e_svi", "e_rs", "q_feat", "y",
                      "y_mask", "obs_mask"]:
                batch[k] = batch[k].to(device)
            ym = batch["y_mask"].float()
            obs_mask = batch["obs_mask"].float()       # (B,N) True=source
            out = model(batch)
            # 主模型返回 dict, baseline 直接返回 tensor (B,N,F)
            mu = out["mu_pred"] if isinstance(out, dict) else out
            y = batch["y"]                             # (B,N,F)
            src_m = obs_mask.unsqueeze(-1)              # AAS
            tgt_m = (1 - obs_mask).unsqueeze(-1)        # VS
            mus_all.append(mu.cpu()); ys_all.append(y.cpu())
            wm_aas_all.append((ym * src_m).cpu())
            wm_vs_all.append((ym * tgt_m).cpu())
    mu = torch.cat(mus_all); y = torch.cat(ys_all)
    w_aas = torch.cat(wm_aas_all); w_vs = torch.cat(wm_vs_all)
    aas = group_metrics(mu, y, w_aas, nmu.cpu(), nsig.cpu(), mape_min_kwh)
    vs = group_metrics(mu, y, w_vs, nmu.cpu(), nsig.cpu(), mape_min_kwh)
    return {"AAS": aas, "VS": vs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="成都")
    ap.add_argument("--temporal", default="um_gru",
                    choices=["nocs_variant", "noenv_variant",
                             "um_gru", "gru", "um_gru_no_eta", "um_gru_routed", "um_gru_routed_split"],
                    help="主模型时序开关; 仅当 --baseline 为空时使用")
    ap.add_argument("--expert_ablation", default="none",
                    choices=["none", "no_innovation1", "no_dist", "no_svi", "no_rs",
                             "mean_fusion", "no_disagreement",
                             "mean_no_dist", "mean_no_svi", "mean_no_rs",
                             "precision_fusion", "gate_fusion", "attn_fusion"],
                    help="专家级消融; 仅当 --baseline 为空时使用")
    ap.add_argument("--baseline", default=None,
                    choices=["ignnk", "funs", "okriging_ed",
                             "tgcn", "gmsdr", "increase", "uignn",
                             "temporal_gru", "temporal_lstm",
                             "temporal_transformer",
                             "astgrn", "amgcn", "dasgcn", "residualnet", "karn"],
                    help="若指定, 评估对应 baseline(忽略 --temporal)")
    ap.add_argument("--method", default="okriging", choices=["okriging", "knn"])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--mask_rate", type=float, default=0.3)
    ap.add_argument("--mape_min_kwh", type=float, default=1.0,
                    help="MAPE 仅在真实负荷>此值处算(规避真0除零)")
    ap.add_argument("--run_suffix", default="",
                    help="追加到输出 json 名的后缀, 用于区分实验版本")
    ap.add_argument("--ckpt_suffix", default="",
                    help="baseline ckpt 后缀, 如 _v2fair (加载 {city}_{btag}{suffix}_best.pt)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pinyin = CITY_PINYIN[args.city]
    pt_path = CODE / "data" / f"{pinyin}.pt"
    ptdata = torch.load(pt_path, weights_only=False)
    norm_stats = (ptdata["norm_mu"].to(device), ptdata["norm_sigma"].to(device))
    P, F_out = ptdata["config"]["P"], ptdata["config"]["F"]

    if args.baseline is None:
        # 主模型 (UM-GRU / GRU)
        tag = f"_{args.temporal}" if args.temporal != "um_gru" else ""
        if args.expert_ablation != "none":
            tag = tag + f"_expert_{args.expert_ablation}"
        if args.run_suffix:
            suffix = args.run_suffix if args.run_suffix.startswith("_") else f"_{args.run_suffix}"
            tag = tag + suffix
        model_name = f"ColdStartForecaster({args.temporal}, expert={args.expert_ablation})"
        ckpt_path = CODE / "data" / f"{pinyin}_model_best{tag}.pt"
        ck = torch.load(ckpt_path, weights_only=False, map_location=device)
        cfg = ck["cfg"]
        cfg.temporal = args.temporal
        cfg.expert_ablation = args.expert_ablation
        if args.temporal == "nocs_variant":
            model = NoCSVariant(cfg).to(device)
        elif args.temporal == "noenv_variant":
            model = NoEnvVariant(cfg).to(device)
        else:
            model = ColdStartForecaster(cfg).to(device)
        model.load_state_dict(ck["model"])
        print(f"[ckpt] {ckpt_path} (ep{ck.get('epoch','?')}, val_nll={ck.get('val_nll','?'):.4f})")
        out_suffix = tag
    else:
        # baseline
        btag = args.baseline + (f"_{args.method}" if args.baseline == "okriging_ed" else "")
        # --ckpt_suffix: 加载带后缀的 ckpt (如 _v2fair), 修复 run_suffix 只改输出名不改加载路径的错配
        ckpt_path = CODE / "data" / f"{pinyin}_{btag}{args.ckpt_suffix}_best.pt"
        ck = torch.load(ckpt_path, weights_only=False, map_location=device)
        if args.baseline == "ignnk":
            model = IGNNK(P, F_out).to(device)
        elif args.baseline == "funs":
            model = FUNS(P, F_out).to(device)
        elif args.baseline == "tgcn":
            model = TGCN(P, F_out).to(device)
        elif args.baseline == "gmsdr":
            model = GMSDR(P, F_out).to(device)
        elif args.baseline == "increase":
            model = INCREASE(P, F_out).to(device)
        elif args.baseline == "uignn":
            model = UIGNN(P, F_out).to(device)
        elif args.baseline == "temporal_gru":
            model = TemporalGRU(P, F_out).to(device)
        elif args.baseline == "temporal_lstm":
            model = TemporalLSTM(P, F_out).to(device)
        elif args.baseline == "astgrn":
            model = ASTGRN(P, F_out, n_nodes=int(ptdata["high_source"].sum())).to(device)
        elif args.baseline == "amgcn":
            model = AMGCN(P, F_out).to(device)
        elif args.baseline == "dasgcn":
            model = DASGCN(P, F_out).to(device)
        elif args.baseline == "residualnet":
            model = ResiDualNet(P, F_out).to(device)
        elif args.baseline == "karn":
            model = KARN(P, F_out).to(device)
        elif args.baseline == "temporal_transformer":
            model = TemporalTransformer(P, F_out).to(device)
        else:
            model = O_kriging_ED(P, F_out, method=args.method).to(device)
        model.load_state_dict(ck["model"])
        model_name = btag
        print(f"[ckpt] {ckpt_path} (ep{ck.get('epoch','?')})")
        out_suffix = f"_{btag}"
        if args.run_suffix:
            suffix = args.run_suffix if args.run_suffix.startswith("_") else f"_{args.run_suffix}"
            out_suffix = out_suffix + suffix

    ds_te = CityWindowDataset(pt_path, split="test", mask_rate=args.mask_rate, seed=2)
    ds_te._fixed_mask = ds_te.sample_batch_mask_fixed()
    dl = DataLoader(ds_te, batch_size=args.bs, shuffle=False, collate_fn=partial(collate_dict, dataset=ds_te),
                    num_workers=0)
    print(f"[data] test windows={len(ds_te)} N={ds_te.N} mask_rate={args.mask_rate}")

    res = run_eval(model, dl, device, norm_stats, args.mape_min_kwh)
    print(f"\n===== {args.city} ({model_name}) test 分组评估 =====")
    print(f"{'group':<6} {'MAPE':>8} {'MAE':>8} {'RMSE':>8} {'n_samples':>12}")
    for g in ["AAS", "VS"]:
        r = res[g]
        print(f"{g:<6} {r['mape']:>8.2f} {r['mae']:>8.3f} {r['rmse']:>8.3f} {int(r['n']):>12}")

    out = CODE / "data" / f"{pinyin}_eval{out_suffix}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"city": args.city, "model": model_name,
                   "ckpt": str(ckpt_path), "mask_rate": args.mask_rate,
                   "mape_min_kwh": args.mape_min_kwh, "results": res}, f,
                  indent=2, ensure_ascii=False)
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
