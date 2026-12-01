# -*- coding: utf-8 -*-
"""训练 ColdStartForecaster (2023版): predNLL + predMAE, 全 epoch 跑完所有窗口, 不加权。

loss 在 active 小时算(含真0); 指标分 MAE_all / MAE_pos / MAE_zero (无 F1)。
用法: python code/train.py --city 成都 --epochs 30
"""
import sys
import time
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

CODE = Path(__file__).resolve().parent
LOG_DIR = CODE.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE))
from model.config import ModelConfig
from model.model import ColdStartForecaster
try:  # 分析变体不随本仓库发布 (nocs_variant / noenv_variant 不可用)
    from model.model_v_nocs import NoCSVariant
    from model.model_v_noenv import NoEnvVariant
except ImportError:
    NoCSVariant = NoEnvVariant = None
from data.city_dataset import CityWindowDataset, collate_dict

CITY_PINYIN = {"成都": "chengdu", "重庆": "chongqing", "广州": "guangzhou",
               "杭州": "hangzhou", "南京": "nanjing", "三亚": "sanya",
               "深圳": "shenzhen", "苏州": "suzhou", "武汉": "wuhan", "西安": "xian"}


def pred_nll(mu, sigma, y, mask):
    """高斯 NLL, 在 mask(active) 处算, 不加权。"""
    var = sigma.pow(2) + 1e-6
    nll = 0.5 * ((y - mu).pow(2) / var + var.log()) * mask
    return nll.sum() / (mask.sum() + 1e-6)


def pred_mae(mu, y, mask):
    """MAE, 在 mask 处算 (与 pred_nll 同口径, 供分组 loss 复用)。"""
    return ((y - mu).abs() * mask).sum() / (mask.sum() + 1e-6)


def rec_latent_loss(z_tilde, h_full, R_tilde, target_mask, rec_var_cap=1.0,
                    detach_var_in_quotient=True):
    """Target-only latent reconstruction supervision.

    z_tilde: (B, N, P, d), model reconstructed latent history
    h_full:  (B, N, P, d), latent history encoded from x_full (detached target)
    R_tilde: (B, N, P, d), latent reconstruction variance
    target_mask: (B, N), True for target/VS stations

    防逃监督 (codex 审查):
      - 分母用 clamp(max=cap).detach(): 不让梯度通过增大 var 降 loss, 同时限幅防爆。
      - log() 用只 clamp_min 的 R (保留梯度): 惩罚过小 var, 且 R>cap 时仍能拉回。
      - 归一化含 P: 避免 rec_loss 被放大 P 倍 (与 (z-h)² 量级匹配)。
    """
    w = target_mask.unsqueeze(-1).unsqueeze(-1).float()    # (B,N,1,1)
    var = R_tilde.clamp_min(1e-6)                          # 保留梯度, 仅下限
    var_for_quotient = var.clamp(max=rec_var_cap).detach() if detach_var_in_quotient \
                       else var.clamp(max=rec_var_cap)
    nll = 0.5 * (((z_tilde - h_full).pow(2) / var_for_quotient) + var.log()) * w
    # 归一化: 按 target 站×时刻×维 的有效元素数 (含 P)
    P = z_tilde.size(2)
    return nll.sum() / (w.sum() * P * z_tilde.size(-1) + 1e-6)


def denorm(y_norm, norm_mu, norm_sigma):
    """归一化(log1p 空间标准化)负荷 -> 真实 kWh: expm1(y*σ+μ)。"""
    return torch.expm1(y_norm * norm_sigma + norm_mu)


def run_epoch(model, loader, optimizer, device, train=True,
              step_log_every=50, epoch_tag="", logger=None, norm_stats=None,
              mape_min_kwh=1.0, source_loss_weight=0.1, rec_loss_weight=0.05):
    """norm_stats: (norm_mu, norm_sigma) 标量 tensor, 用于 MAPE 反归一化。
    MAPE 在真实负荷 > mape_min_kwh 处算(规避真0除零, 与论文排除 original missing 口径近似)。"""
    model.train() if train else model.eval()
    # 累加 |err|*mask 用于分档 MAE; 另加 RMSE(norm 空间) / MAPE(真实kWh 空间)
    tot_err_all = tot_err_pos = tot_err_zero = 0.0
    tot_n_all = tot_n_pos = tot_n_zero = 0
    tot_nll_sum = tot_nll_n = 0.0
    tot_se = 0.0                 # squared error (norm 空间) * w
    tot_ape_sum = 0.0            # |y-ŷ|/|y| * w (真实 kWh, 仅 y>阈值处)
    tot_ape_n = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    n_steps = len(loader)
    with ctx:
        for si, batch in enumerate(loader):
            for k in ["x", "x_full", "tau", "dist", "e_svi", "e_rs", "q_feat", "y", "obs_mask"]:
                batch[k] = batch[k].to(device)
            ym = batch["y_mask"].to(device).float()      # active (含真0)
            yo = batch["y_order"].to(device).float()     # 有订单 (正负荷)
            # MoGERNN: target 站(被mask)为主目标; source 站加辅助校准 (修 σ 塌缩: AAS 分支原本无监督)
            target_mask = (~batch["obs_mask"]).float()   # (B, N) target=1
            source_mask = batch["obs_mask"].float()      # (B, N) source=1
            # 广播到 (B, N, F)
            w_tgt = ym * target_mask.unsqueeze(-1)        # (B, N, F) 主目标
            w_src = ym * source_mask.unsqueeze(-1)        # (B, N, F) 辅助校准
            w = w_tgt                                     # 指标累加仍按 target 口径(与历史可比)
            out = model(batch)
            mu, sigma = out["mu_pred"], out["sigma_pred"]  # (B, N, F)
            y = batch["y"]
            # 分组 loss: 各自归一化, source 权重由 args.source_loss_weight 控制
            # (split_head 时 source 有独立 head, 提权到 0.5 让 source 分支充分训练; 否则 0.1 不压过 VS)
            loss_nll = pred_nll(mu, sigma, y, w_tgt)
            loss_mae = pred_mae(mu, y, w_tgt)
            loss_nll_src = pred_nll(mu, sigma, y, w_src)
            loss_mae_src = pred_mae(mu, y, w_src)
            slw = source_loss_weight
            loss = (loss_nll + 0.1 * loss_mae) + slw * (loss_nll_src + 0.1 * loss_mae_src)
            if rec_loss_weight > 0:
                with torch.no_grad():
                    x_full = batch["x_full"].unsqueeze(-1)
                    tau_exp = batch["tau"].unsqueeze(1).expand(-1, batch["x_full"].size(1), -1, -1)
                    h_full = model.shared_proj(model.enc_x_raw(torch.cat([x_full, tau_exp], dim=-1)))
                loss_rec = rec_latent_loss(out["z_tilde"], h_full, out["R_tilde"], target_mask)
                loss = loss + rec_loss_weight * loss_rec
            else:
                loss_rec = torch.tensor(0.0, device=device)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            # 分档 MAE 累加 (只在 target 站)
            err = (y - mu).abs()
            tot_err_all += (err * w).sum().item(); tot_n_all += w.sum().item()
            pos_m = w * yo
            tot_err_pos += (err * pos_m).sum().item(); tot_n_pos += pos_m.sum().item()
            zero_m = w * (1 - yo)
            tot_err_zero += (err * zero_m).sum().item(); tot_n_zero += zero_m.sum().item()
            tot_nll_sum += loss_nll.item() * w.sum().item(); tot_nll_n += w.sum().item()
            # RMSE (归一化空间, 与 MAE 同口径)
            tot_se += ((y - mu).pow(2) * w).sum().item()
            # MAPE (真实 kWh 空间, 仅 |y_raw|>阈值 处)
            if norm_stats is not None:
                nmu, nsig = norm_stats
                y_raw = denorm(y, nmu.to(y.device), nsig.to(y.device)).clamp(min=0)
                mu_raw = denorm(mu, nmu.to(y.device), nsig.to(y.device)).clamp(min=0)
                ape_m = w * (y_raw > mape_min_kwh).float()
                ape = ((y_raw - mu_raw).abs() / (y_raw + 1e-6)) * ape_m
                tot_ape_sum += ape.sum().item(); tot_ape_n += ape_m.sum().item()
            # step 级实时日志 (仅 train)
            if train and (si % step_log_every == 0 or si == n_steps - 1):
                line = (f"  {epoch_tag} step {si+1}/{n_steps} | "
                        f"loss={loss.item():.4f} nll={loss_nll.item():.4f} "
                        f"mae={loss_mae.item():.4f} rec={loss_rec.item():.4f} | "
                        f"mu=[{mu.min():.2f},{mu.max():.2f}] "
                        f"sig=[{sigma.min():.2f},{sigma.max():.2f}]")
                print(line, flush=True)
                if logger:
                    logger.write(line + "\n"); logger.flush()
    return {
        "nll": tot_nll_sum / max(tot_nll_n, 1),
        "mae_all": tot_err_all / max(tot_n_all, 1),
        "mae_pos": tot_err_pos / max(tot_n_pos, 1),
        "mae_zero": tot_err_zero / max(tot_n_zero, 1),
        "rmse": (tot_se / max(tot_n_all, 1)) ** 0.5,
        "mape": (tot_ape_sum / max(tot_ape_n, 1)) * 100.0 if tot_ape_n > 0 else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="成都")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64,
                    help="MoGERNN 大 batch (B=64/128), 充分利用GPU")
    ap.add_argument("--mask_rate", type=float, default=0.3,
                    help="MoGERNN式mask比例: 优质站里此比例当target(被mask), 其余当source")
    ap.add_argument("--step_log_every", type=int, default=50, help="每N步打印一次step日志")
    ap.add_argument("--temporal", default="um_gru",
                    choices=["nocs_variant", "noenv_variant",
                             "um_gru", "gru", "um_gru_no_eta", "um_gru_routed",
                             "um_gru_routed_split"],
                    help="时序单元: um_gru(创新点2) / gru(普通GRU) / "
                         "um_gru_no_eta(去η/q归因) / um_gru_routed(硬路由) / "
                         "um_gru_routed_split(硬路由+source/target双head)")
    ap.add_argument("--expert_ablation", default="none",
                    choices=["none", "no_innovation1", "no_dist", "no_svi", "no_rs",
                             "mean_fusion", "no_disagreement",
                             "mean_no_dist", "mean_no_svi", "mean_no_rs",
                             "precision_fusion", "gate_fusion", "attn_fusion"],
                    help="专家级消融: none=完整创新点1; no_innovation1=距离邻居均值替代; "
                         "no_dist/no_svi/no_rs=删除单专家; mean_fusion=简单平均; "
                         "no_disagreement=去专家分歧膨胀; "
                         "precision_fusion/gate_fusion/attn_fusion=融合方式对比变体")
    ap.add_argument("--num_workers", type=int, default=4,
                    help="DataLoader 并行预取 worker 数 (0=主进程同步)")
    ap.add_argument("--max_windows_per_epoch", type=int, default=0,
                    help="每 epoch 最多抽样的窗口数 (0=全量)。MoGERNN 每 batch 随机 mask, "
                         "子采样不破坏范式, 用于加速")
    ap.add_argument("--source_loss_weight", type=float, default=0.1,
                    help="source(AAS) loss 权重。split_head 时建议 0.5 让 source 充分训练")
    ap.add_argument("--rec_loss_weight", type=float, default=0.05,
                    help="target 历史重构监督权重(0 关闭)。")
    ap.add_argument("--vs_split", default=None,
                    help="AAS/VS 实验: 传 data/{city}_aas_vs_split.json 路径则训练只用 AAS 站")
    ap.add_argument("--run_suffix", default="",
                    help="追加到日志和模型文件名的后缀, 用于保留不同轮数/实验版本")
    ap.add_argument("--seed", type=int, default=0,
                    help="训练mask随机种子 (0=默认, 多种子重复实验用1,2,3,4)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pinyin = CITY_PINYIN[args.city]

    # 日志文件 (同时写 stdout 和文件, 实时 flush); 文件名含 temporal 区分消融
    tag = f"_{args.temporal}" if args.temporal != "um_gru" else ""
    if args.expert_ablation != "none":
        tag = tag + f"_expert_{args.expert_ablation}"
    aasvs_tag = "_aasvs" if args.vs_split else ""
    tag = tag + aasvs_tag
    if args.run_suffix:
        suffix = args.run_suffix if args.run_suffix.startswith("_") else f"_{args.run_suffix}"
        tag = tag + suffix
    log_path = LOG_DIR / f"{pinyin}_train_bs{args.bs}_mr{args.mask_rate}{tag}.log"
    logger = open(log_path, "w", encoding="utf-8", buffering=1)
    def log(msg):
        print(msg, flush=True)
        logger.write(msg + "\n"); logger.flush()

    log(f"[device] {device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pinyin = CITY_PINYIN[args.city]
    pt_path = CODE / "data" / f"{pinyin}.pt"
    _ptdata = torch.load(pt_path, weights_only=False)
    cfg_data = _ptdata["config"]
    # 归一化统计 (log1p 空间 μ/σ) 用于 MAPE 反归一化
    norm_stats = (_ptdata["norm_mu"].to(device), _ptdata["norm_sigma"].to(device))
    cfg = ModelConfig(P=cfg_data["P"], F=cfg_data["F"],
                      d_s=cfg_data["d_s"], d_r=cfg_data["d_r"],
                      d_time=cfg_data["d_time"], temporal=args.temporal,
                      expert_ablation=args.expert_ablation)
    if args.temporal == "nocs_variant":
        model = NoCSVariant(cfg).to(device)
    elif args.temporal == "noenv_variant":
        model = NoEnvVariant(cfg).to(device)
    else:
        model = ColdStartForecaster(cfg).to(device)
    log(f"[model] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M  "
        f"P={cfg.P} F={cfg.F} temporal={cfg.temporal} expert_ablation={cfg.expert_ablation}")

    ds_tr = CityWindowDataset(pt_path, split="train", mask_rate=args.mask_rate, seed=args.seed,
                              vs_mode="train" if args.vs_split else None,
                              vs_split_path=args.vs_split)
    ds_va = CityWindowDataset(pt_path, split="val", mask_rate=args.mask_rate, seed=args.seed+1,
                              vs_mode="train" if args.vs_split else None,
                              vs_split_path=args.vs_split)
    N_high = ds_tr.N
    n_tgt = max(1, int(round(N_high * args.mask_rate)))
    log(f"[data] train windows={len(ds_tr)} (全量遍历)  val={len(ds_va)}  "
        f"N_high(优质全站)={N_high}  mask_rate={args.mask_rate} "
        f"(每batch ~{n_tgt}target/~{N_high-n_tgt}source)  B={args.bs}  "
        f"train_steps/epoch={len(ds_tr)//args.bs+1}")
    log(f"[log] 实时日志写入 {log_path}")
    from torch.utils.data import Subset
    import random as _random
    # 窗口子采样 (加速): 每 epoch 只抽 max_windows_per_epoch 个窗口, MoGERNN 每 batch
    # 随机 mask, 子采样不破坏训练范式。
    ds_tr_use = ds_tr
    collate_ds_tr = ds_tr
    if args.max_windows_per_epoch > 0 and args.max_windows_per_epoch < len(ds_tr):
        idxs = _random.Random(0).sample(range(len(ds_tr)), args.max_windows_per_epoch)
        ds_tr_use = Subset(ds_tr, idxs)
        log(f"[speed] 子采样 train: {len(ds_tr)} -> {len(ds_tr_use)} 窗口")
    nw = args.num_workers
    # per-batch 共享 mask: collate 传 dataset 采样 batch 内共享的 target (对齐 MoGERNN 论文)
    from functools import partial
    dl_tr = DataLoader(ds_tr_use, batch_size=args.bs, shuffle=True,
                       collate_fn=partial(collate_dict, dataset=collate_ds_tr),
                       num_workers=nw, pin_memory=(device.type == "cuda"),
                       persistent_workers=(nw > 0))
    # val 用固定 mask (避免模型选择被随机mask噪声影响): 缓存一组固定 obs_mask
    ds_va._fixed_mask = ds_va.sample_batch_mask_fixed()
    dl_va = DataLoader(ds_va, batch_size=args.bs, shuffle=False,
                       collate_fn=partial(collate_dict, dataset=ds_va),
                       num_workers=nw, pin_memory=(device.type == "cuda"),
                       persistent_workers=(nw > 0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float("inf")          # 选模型综合分 (mae 主 + nll 软约束)
    best_val_mae = float("inf")      # 单独记录 best target MAE (供日志)
    nll_ref = None                   # NLL 基准 (第1个 val epoch), 用于软约束防 σ 塌缩假性最优
    for ep in range(args.epochs):
        t0 = time.time()
        log(f"===== epoch {ep+1}/{args.epochs} (train) =====")
        tr = run_epoch(model, dl_tr, optimizer, device, train=True,
                       step_log_every=args.step_log_every,
                       epoch_tag=f"ep{ep+1:02d}", logger=logger, norm_stats=norm_stats,
                       source_loss_weight=args.source_loss_weight,
                       rec_loss_weight=args.rec_loss_weight)
        va = run_epoch(model, dl_va, None, device, train=False, norm_stats=norm_stats,
                       source_loss_weight=args.source_loss_weight,
                       rec_loss_weight=args.rec_loss_weight)
        # 选模型: val target MAE 为主判据; NLL 软约束 (σ 塌缩时 NLL 假性下降, 用加性惩罚抑制)
        if nll_ref is None:
            nll_ref = va["nll"]
        nll_pen = 0.05 * max(0.0, va["nll"] - nll_ref)
        score = va["mae_all"] + nll_pen
        flag = " *best*" if score < best_val else ""
        if score < best_val:
            best_val = score
            best_val_mae = va["mae_all"]
            # 保存最优
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "epoch": ep+1, "val_nll": va["nll"], "val_mae": va["mae_all"]},
                       CODE / "data" / f"{pinyin}_model_best{tag}.pt")
        dt = time.time() - t0
        n_win_tr = len(ds_tr)
        ms_per_win = dt * 1000.0 / max(n_win_tr, 1)   # 每窗口均摊毫秒(含val)
        gpu_mem_gb = (torch.cuda.max_memory_allocated(device) / 1e9
                      if device.type == "cuda" else 0.0)
        log(f"ep{ep+1:02d} ({dt/60:.2f}min, {ms_per_win:.1f}ms/win, "
            f"gpu_mem={gpu_mem_gb:.2f}GB) | "
            f"tr NLL={tr['nll']:.3f} MAE={tr['mae_all']:.3f} RMSE={tr['rmse']:.3f} "
            f"MAPE={tr['mape']:.2f} pos={tr['mae_pos']:.3f} zero={tr['mae_zero']:.3f} | "
            f"va NLL={va['nll']:.3f} MAE={va['mae_all']:.3f} RMSE={va['rmse']:.3f} "
            f"MAPE={va['mape']:.2f} pos={va['mae_pos']:.3f} zero={va['mae_zero']:.3f}{flag}")

    out_ckpt = CODE / "data" / f"{pinyin}_model{tag}.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_ckpt)
    log(f"[save] {out_ckpt}  best_score(mae+nll_pen)={best_val:.4f}  best_val_MAE={best_val_mae:.4f}")
    logger.close()


if __name__ == "__main__":
    main()
