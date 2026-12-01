# -*- coding: utf-8 -*-
"""构建城市数据集 .pt 文件。

把四个数据源(点位表 / DINO特征 / 街景语义 / 逐时负荷)对齐到城市内 idx,
产出可被 CityWindowDataset 直接加载的张量字典。

用法:
  python code/data/build_dataset.py --city 成都
产出:
  code/data/<城市拼音>.pt  +  <城市拼音>_summary.json
"""
import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# --------------------------------------------------------------------------- #
# 路径与常量
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PTS_DIR = DATA / "城市内充电点位_合并"
DINO_NPZ = DATA / "卫星影像特征_dino" / "features.npz"
SVI_CSV = DATA / "街景数据" / "seg_proportions_by_station.csv"
LOAD_DIR = DATA / "站点小时负荷_区域内"
OUT_DIR = Path(__file__).resolve().parent

# 中文城市 -> 拼音 (街景表用拼音)
CITY_PINYIN = {
    "成都": "chengdu", "重庆": "chongqing", "广州": "guangzhou", "杭州": "hangzhou",
    "南京": "nanjing", "三亚": "sanya", "深圳": "shenzhen", "苏州": "suzhou",
    "武汉": "wuhan", "西安": "xian",
}
# 中文城市 -> UTM EPSG (北半球, 按经度选 zone)
CITY_EPSG = {
    "三亚": 32649, "南京": 32651, "广州": 32649, "成都": 32648, "杭州": 32651,
    "武汉": 32649, "深圳": 32649, "苏州": 32651, "西安": 32649, "重庆": 32648,
}

SVI_CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole",
               "traffic light", "traffic sign", "vegetation", "terrain", "sky",
               "person", "rider", "car", "truck", "bus", "train", "motorcycle",
               "bicycle"]

# 构建超参
P = 72            # 历史窗口 (3天)
F = 24            # 预测窗口 (1天)
STRIDE = 1        # 滑窗步长 (逐小时, 充分利用数据)
D_S = 32          # SVI 嵌入维
D_R = 64          # RS 嵌入维
D_TIME = 16       # 时间编码维
TIME_CUTOOF = pd.Timestamp("2024-01-01")  # 过滤未来伪记录


def log(msg):
    print(f"[build] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 各源加载
# --------------------------------------------------------------------------- #
def load_points(city):
    """点位表: 全城所有站 (含无负荷). 返回按 idx 排序的 DataFrame."""
    df = pd.read_csv(PTS_DIR / f"{city}.csv")
    df = df.sort_values("idx").reset_index(drop=True)
    assert (df["idx"].values == np.arange(len(df))).all(), "点位 idx 非 0..N-1 连续"
    log(f"点位表 {city}: {len(df)} 站")
    return df


def load_dino(city, n):
    """DINO 特征: (n,768), 按 idx 对齐."""
    d = np.load(DINO_NPZ, allow_pickle=True)
    fcity = d["city"]   # 中文 str 数组
    fidx = d["idx"]
    feat = d["features"]
    mask = np.array([c == city for c in fcity])
    sub = pd.DataFrame({"idx": fidx[mask], "fidx": np.where(mask)[0]})
    sub = sub.sort_values("idx").reset_index(drop=True)
    assert (sub["idx"].values == np.arange(len(sub))).all(), f"DINO {city} idx 非连续"
    assert len(sub) == n, f"DINO {city} 站数 {len(sub)} != 点位 {n}"
    raw = feat[sub["fidx"].values].astype(np.float32)   # (n,768)
    log(f"DINO {city}: {raw.shape}")
    return raw


def load_svi(city, n):
    """街景 19 类占比: (n,19), 按 idx 对齐. 缺站填均值."""
    pinyin = CITY_PINYIN[city]
    sv = pd.read_csv(SVI_CSV)
    sv = sv[sv["city"] == pinyin].sort_values("station_idx").reset_index(drop=True)
    raw = np.zeros((n, 19), dtype=np.float32)
    has = np.zeros(n, dtype=bool)
    # 城市均值(用于填缺)
    city_mean = sv[SVI_CLASSES].mean().values.astype(np.float32)
    for _, r in sv.iterrows():
        i = int(r["station_idx"])
        if 0 <= i < n:
            raw[i] = r[SVI_CLASSES].values.astype(np.float32)
            has[i] = True
    raw[~has] = city_mean
    log(f"街景 {city}: 有 {has.sum()}/{n}, 缺 {n-has.sum()} 填均值")
    return raw, has


def clr_transform(p, eps=1e-3):
    """中心化对数比变换 (compositional data)."""
    p = np.asarray(p, dtype=np.float64)
    ptilde = (p + eps) / (p.sum(axis=-1, keepdims=True) + eps * 19)
    logp = np.log(ptilde)
    return (logp - logp.mean(axis=-1, keepdims=True)).astype(np.float32)


def load_load(city, pts, n):
    """负荷: 2023全年小时网格. 返回 time_index, x_raw(n,T), order_mask(n,T), has_load(n).
    order_mask = 该站该小时有订单记录(x>0)。缺失(无订单)= 真0, 由 active_mask 决定是否监督。
    """
    df = pd.read_csv(LOAD_DIR / f"{city}.csv")
    df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
    # 只用 2023 全年
    df = df[(df["时间"] >= pd.Timestamp("2023-01-01")) &
            (df["时间"] < pd.Timestamp("2024-01-01"))]
    df = df[df["负荷_kWh"] >= 0]
    df["负荷_kWh"] = df["负荷_kWh"].astype(np.float64)
    # 站名 -> idx
    name2idx = dict(zip(pts["名称"].astype(str).str.strip(), pts["idx"]))
    df["idx"] = df["充电点名称"].astype(str).str.strip().map(name2idx)
    df = df.dropna(subset=["idx"])
    df["idx"] = df["idx"].astype(int)
    # 同站同小时多记录 -> 求和 (kWh 为能量)
    df = df.groupby(["idx", "时间"], as_index=False)["负荷_kWh"].sum()

    has_load = np.zeros(n, dtype=bool)
    has_load[df["idx"].unique()] = True

    # 2023 全年固定小时网格
    time_index = pd.date_range("2023-01-01 00:00", "2023-12-31 23:00", freq="1h")
    T = len(time_index)
    t2pos = {t: i for i, t in enumerate(time_index)}

    x_raw = np.zeros((n, T), dtype=np.float32)
    order_mask = np.zeros((n, T), dtype=bool)
    for _, r in df.iterrows():
        i, t, v = int(r["idx"]), r["时间"], float(r["负荷_kWh"])
        x_raw[i, t2pos[t]] = v
        order_mask[i, t2pos[t]] = True
    log(f"负荷 {city}(2023): 有订单站 {has_load.sum()}/{n}, T={T}, "
        f"总订单小时 {order_mask.sum()}")
    return time_index, x_raw, order_mask, has_load


def build_active_mask(order_mask):
    """active mask = 站点的生命周期 [首次有订单, 末次有订单]。
    研究假设: 站点一旦上线就中途不离线, 故区间内所有小时都视为在线可监督。
    区间内无订单的小时 = 真0负荷(没车来), 填0监督; 区间外(上线前/末次后)不监督。
    order_mask: (N,T) 该小时有订单。返回 active_mask: (N,T)。
    """
    N, T = order_mask.shape
    active = np.zeros((N, T), dtype=bool)
    for i in range(N):
        pos = np.where(order_mask[i])[0]
        if len(pos) == 0:
            continue
        active[i, pos[0]:pos[-1] + 1] = True   # 首次~末次之间全 active
    return active


# --------------------------------------------------------------------------- #
# 特征降维
# --------------------------------------------------------------------------- #
def pca_reduce(X, d):
    """简单 PCA (零均值 + SVD), 返回 (n,d) 与 mean."""
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:d].T                       # (D,d)
    return ((Xc @ W).astype(np.float32), mu, W)


def linear_proj(X, d, rng):
    """随机线性投影 ( clr SVI 首版, 不需学习)."""
    D = X.shape[1]
    W = rng.standard_normal((D, d)).astype(np.float32) / np.sqrt(D)
    return (X @ W).astype(np.float32)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build(city):
    epsg = CITY_EPSG[city]
    pts = load_points(city)
    n = len(pts)

    dino_raw = load_dino(city, n)
    svi_raw, svi_has = load_svi(city, n)
    svi_clr = clr_transform(svi_raw)          # (n,19)
    time_index, x_raw, order_mask, has_load = load_load(city, pts, n)
    T = len(time_index)

    # ---- active mask = 生命周期 [首末订单] (研究假设: 上线后中途不离线) ----
    active_mask = build_active_mask(order_mask)
    log(f"active_mask(生命周期): 覆盖 {active_mask.sum()} 站×小时 "
        f"({active_mask.sum()/active_mask.size:.1%}), 其中真0(无订单)小时 "
        f"{(active_mask & ~order_mask).sum()}")

    # ---- 特征降维 ----
    rng = np.random.default_rng(42)
    e_rs, _, _ = pca_reduce(dino_raw, D_R)
    e_rs = (e_rs - e_rs.mean(0)) / (e_rs.std(0) + 1e-6)
    e_svi = linear_proj(svi_clr, D_S, rng)
    e_svi = (e_svi - e_svi.mean(0)) / (e_svi.std(0) + 1e-6)

    # ---- 站点筛选: source 池分级 + target 池 ----
    order_hours = order_mask.sum(1)                    # 每站有订单小时数
    # active 跨度(天): active_mask 连续覆盖的天数
    active_days = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if active_mask[i].any():
            pos = np.where(active_mask[i])[0]
            active_days[i] = (pos.max() - pos.min()) // 24 + 1
    high_source = has_load & (active_days >= 300) & (order_hours >= 1000)
    soft_source = has_load & (active_days >= 120) & (order_hours >= 100) & ~high_source
    log(f"source池: high={high_source.sum()} soft={soft_source.sum()} "
        f"| target池(has_load)={has_load.sum()}")

    # ---- 时间切分 70/15/15 (按时间前后) ----
    t_train_end = int(T * 0.70)
    t_val_end = int(T * 0.85)
    split = {"train": (0, t_train_end),
             "val": (t_train_end, t_val_end),
             "test": (t_val_end, T)}

    # ---- log1p 归一化: 用 source池 × train时段 × active 小时(含真0) ----
    t0i, t1i = split["train"]
    src_pool = high_source | soft_source
    src_idx = np.where(src_pool)[0]
    if len(src_idx) > 0:
        sub = x_raw[np.ix_(src_idx, range(t0i, t1i))]
        sub_active = active_mask[np.ix_(src_idx, range(t0i, t1i))]
        vals = np.log1p(sub[sub_active])     # active 小时, 含真0(log1p(0)=0)
        mu = float(vals.mean()) if vals.size > 0 else 0.0
        sigma = float(vals.std()) + 1e-6 if vals.size > 0 else 1.0
    else:
        mu, sigma = 0.0, 1.0
    x_norm = np.zeros_like(x_raw)
    x_norm[active_mask] = (np.log1p(x_raw[active_mask]) - mu) / sigma
    log(f"归一化: μ={mu:.4f} σ={sigma:.4f} (source×train×active 上 log1p, 含真0)")

    # ---- 时间编码 tau (T, d_time) ----
    tau = build_time_encoding(time_index)

    # ---- UTM 投影 + 距离矩阵 ----
    xy_m = project_utm(pts["经度"].values, pts["纬度"].values, epsg)
    dist_all = cdist_sqeuclidean(xy_m).astype(np.float32)
    np.fill_diagonal(dist_all, 0.0)

    # ---- 滑窗 ----
    windows = {}
    for k, (a, b) in split.items():
        ws = []
        t0 = a
        while t0 + P + F <= b:
            ws.append(t0)
            t0 += STRIDE
        windows[k] = np.array(ws, dtype=np.int64)
        log(f"窗口 {k}: {len(ws)} 个")

    # ---- 组装保存 ----
    data = {
        "city": city,
        "station_idx": torch.tensor(pts["idx"].values, dtype=torch.long),
        "station_name": pts["名称"].astype(str).tolist(),
        "lonlat": torch.tensor(pts[["经度", "纬度"]].values, dtype=torch.float32),
        "xy_m": torch.tensor(xy_m, dtype=torch.float32),
        "e_svi": torch.tensor(e_svi, dtype=torch.float32),
        "e_svi_mask": torch.tensor(svi_has, dtype=torch.bool),
        "e_rs": torch.tensor(e_rs, dtype=torch.float32),
        "has_load": torch.tensor(has_load, dtype=torch.bool),
        "high_source": torch.tensor(high_source, dtype=torch.bool),
        "soft_source": torch.tensor(soft_source, dtype=torch.bool),
        "order_hours": torch.tensor(order_hours, dtype=torch.long),
        "active_days": torch.tensor(active_days, dtype=torch.int32),
        "time_index": torch.tensor(time_index.values.astype(np.int64), dtype=torch.long),
        "tau": torch.tensor(tau, dtype=torch.float32),
        "x_raw": torch.tensor(x_raw, dtype=torch.float32),
        "order_mask": torch.tensor(order_mask, dtype=torch.bool),
        "active_mask": torch.tensor(active_mask, dtype=torch.bool),
        "x_norm": torch.tensor(x_norm, dtype=torch.float32),
        "norm_mu": torch.tensor(mu, dtype=torch.float32),
        "norm_sigma": torch.tensor(sigma, dtype=torch.float32),
        "dist_all": torch.tensor(dist_all, dtype=torch.float32),
        "split": split,
        "windows_train": windows["train"],
        "windows_val": windows["val"],
        "windows_test": windows["test"],
        "config": {"P": P, "F": F, "stride": STRIDE, "d_s": D_S, "d_r": D_R,
                   "d_time": D_TIME, "active_def": "lifespan_first_to_last"},
    }
    pinyin = CITY_PINYIN[city]
    out_pt = OUT_DIR / f"{pinyin}.pt"
    torch.save(data, out_pt)
    log(f"已保存 {out_pt}")

    summary = {
        "city": city, "N": n, "T": T, "year": 2023,
        "has_load": int(has_load.sum()),
        "high_source": int(high_source.sum()),
        "soft_source": int(soft_source.sum()),
        "active_coverage": float(active_mask.sum() / active_mask.size),
        "true_zero_hours": int((active_mask & ~order_mask).sum()),
        "n_windows_train": int(len(windows["train"])),
        "n_windows_val": int(len(windows["val"])),
        "n_windows_test": int(len(windows["test"])),
        "norm_mu": mu, "norm_sigma": sigma,
        "time_range": [str(time_index[0]), str(time_index[-1])],
    }
    with open(OUT_DIR / f"{pinyin}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"摘要: {summary}")
    return summary


def build_time_encoding(time_index):
    """tau = [sin/cos hour, sin/cos weekday, sin/cos month, weekend, holiday?] -> 16 维."""
    hours = time_index.hour.values
    wday = time_index.dayofweek.values
    month = time_index.month.values
    weekend = (wday >= 5).astype(np.float32)
    # 简化: holiday 用周末近似 (后续可接真实节假日表)
    tau = np.stack([
        np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24),
        np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7),
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
        weekend, np.zeros_like(weekend),
    ], axis=-1).astype(np.float32)
    # 补零到 D_TIME
    if tau.shape[1] < D_TIME:
        tau = np.concatenate([tau, np.zeros((tau.shape[0], D_TIME - tau.shape[1]),
                                            dtype=np.float32)], axis=-1)
    return tau


def project_utm(lon, lat, epsg):
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    x, y = t.transform(lon, lat)
    return np.stack([x, y], axis=-1).astype(np.float32)


def cdist_sqeuclidean(xy):
    """欧氏距离矩阵 (n,n)."""
    diff = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="成都")
    args = ap.parse_args()
    build(args.city)
