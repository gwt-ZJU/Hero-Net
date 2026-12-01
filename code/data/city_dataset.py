# -*- coding: utf-8 -*-
"""CityWindowDataset: MoGERNN 式 "全站 + mask 向量" 训练数据。

每个 __getitem__ 返回该窗口的 **全部 N_high 个优质站** 作为一个 batch, 同时给出
obs_mask (True=source 历史保留, False=被 mask 的 target 历史置零)。
不同窗口随机 mask 不同站点 -> batch 可以加大 (B=8/16) 充分利用 GPU。

站点顺序: 固定 19 个优质站(high_source), 不再物理分 target/source。
collate_fn 正常 stack 成 (B, N, ...)。

旧 split-batch 接口(物理分 target/source)已移除; 模型用 obs_mask/target_mask 区分。
"""
import sys as _sys
import numpy as np
import numpy.core as _np_core
# 兼容: .pt 若由 numpy>=2.0 (用 numpy._core 命名空间) 保存, 而运行环境为 numpy<2.0
# (用 numpy.core), 反序列化会报 No module named 'numpy._core'。这里建立别名 shim。
# numpy>=2.0 环境下 numpy._core 已存在, 下面赋值无副作用。
if "numpy._core" not in _sys.modules:
    _sys.modules["numpy._core"] = _np_core
    _sys.modules["numpy._core.multiarray"] = _np_core.multiarray
import torch
from torch.utils.data import Dataset


def compute_q_feat(dist_ts, e_svi_t, e_svi_s, e_rs_t, e_rs_s, M=16):
    """target-source 的 7 维证据质量 q_feat (未标准化原始值)。
    target=被mask站(前 NU), source=观测站。"""
    NU, NO = dist_ts.shape
    k = min(M, NO)
    top_dist = np.sort(dist_ts, axis=1)[:, :k]
    nearest = top_dist[:, 0]
    mean_topM = top_dist.mean(axis=1)

    def cos_sim(t, s):
        tn = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-8)
        sn = s / (np.linalg.norm(s, axis=-1, keepdims=True) + 1e-8)
        return tn @ sn.T

    sim_svi = cos_sim(e_svi_t, e_svi_s)
    sim_rs = cos_sim(e_rs_t, e_rs_s)
    q = np.stack([
        np.log1p(nearest), np.log1p(mean_topM),
        np.log1p(np.full(NU, NO)),
        sim_svi.max(axis=1), np.sort(sim_svi, axis=1)[:, -k:].mean(axis=1),
        sim_rs.max(axis=1), np.sort(sim_rs, axis=1)[:, -k:].mean(axis=1),
    ], axis=-1).astype(np.float32)
    return q


class CityWindowDataset(Dataset):
    def __init__(self, city_pt_path, split="train", mask_rate=0.3, seed=0,
                 n_target_max=None, vs_mode=None, vs_split_path=None):
        """mask_rate: MoGERNN 式按比例 mask。每窗口从固定优质站里按此比例随机选 target
        (历史置零), 其余当 source。n_target_max: 最多 mask 多少站(默认 None=按比例)。

        vs_mode (AAS/VS 实验用, 对标 MoGERNN 论文 §5.2):
          None       : 默认, all_idx = 全部优质站 (原行为)
          "train"    : all_idx = 仅 AAS 站 (训练完全排除 VS)
          "eval"     : all_idx = AAS+VS 站, 测试时 VS 固定 target / AAS 固定 source
        vs_split_path: data/{city}_aas_vs_split.json 路径 (vs_mode 非 None 时必填)。"""
        self.data = torch.load(city_pt_path, weights_only=False)
        self.split = split
        self.mask_rate = mask_rate
        self.n_target_max = n_target_max
        self.vs_mode = vs_mode
        self.P = self.data["config"]["P"]
        self.F = self.data["config"]["F"]

        ws = {"train": "windows_train", "val": "windows_val", "test": "windows_test"}[split]
        self.windows = self.data[ws]
        if hasattr(self.windows, "numpy"):
            self.windows = self.windows.numpy()
        self.rng = np.random.default_rng(seed if split == "train" else seed + 999)

        # numpy 化
        self.e_svi = self.data["e_svi"].numpy()
        self.e_rs = self.data["e_rs"].numpy()
        self.dist_all = self.data["dist_all"].numpy()
        self.x_norm = self.data["x_norm"].numpy()
        self.order_mask = self.data["order_mask"].numpy()
        self.active_mask = self.data["active_mask"].numpy()
        self.tau = self.data["tau"].numpy()
        self.high_source = self.data["high_source"].numpy()
        self.soft_source = self.data["soft_source"].numpy()

        # MoGERNN: 固定用全部优质站作为 "全站"。它们互相当 source/target。
        # AAS/VS 模式: 按 vs_split_path 划分, train 只用 AAS, eval 用 AAS+VS。
        import json as _json
        self.vs_aas_local = None   # AAS 站在 all_idx 中的局部位置 (eval 模式用)
        self.vs_tgt_local = None   # VS 站在 all_idx 中的局部位置 (eval 模式固定 target)
        if vs_mode is not None:
            assert vs_split_path is not None, "vs_mode 非 None 需提供 vs_split_path"
            sp = _json.load(open(vs_split_path))
            aas_idx = np.array(sp["aas_idx"], dtype=np.int64)
            vs_idx = np.array(sp["vs_idx"], dtype=np.int64)
            if vs_mode == "train":
                self.all_idx = aas_idx                      # 训练只见 AAS
            elif vs_mode == "eval":
                self.all_idx = np.concatenate([aas_idx, vs_idx])  # AAS+VS, VS 固定 target
                na = len(aas_idx)
                self.vs_aas_local = np.arange(na)           # AAS 在 all_idx 前 na 个
                self.vs_tgt_local = np.arange(na, na + len(vs_idx))  # VS 在后面
            else:
                raise ValueError(f"unknown vs_mode {vs_mode}")
        else:
            self.all_idx = np.where(self.high_source)[0]      # (N_high,) 固定顺序
        self.N = len(self.all_idx)
        if self.N < 2:
            raise RuntimeError(f"优质站仅 {self.N} 个, 无法训练")

        # 固定全站两两距离 / 嵌入
        self.e_svi_all = self.e_svi[self.all_idx]          # (N, d_s)
        self.e_rs_all = self.e_rs[self.all_idx]            # (N, d_r)
        self.dist_all_NN = self.dist_all[np.ix_(self.all_idx, self.all_idx)]   # (N, N)
        self.x_all = self.x_norm[self.all_idx]             # (N, T)
        self.active_all = self.active_mask[self.all_idx]   # (N, T)
        self.order_all = self.order_mask[self.all_idx]     # (N, T)

        # q_feat 标准化统计 (全站两两预算一次, 避免污染)
        self._precompute_q_stats()

        # per-batch mask 用: 全局未来 active 切片 (训练时段后段), 用于选 target 候选
        T = self.x_all.shape[1]
        # 取训练时段的后 1/3 未来段作 active 率估计
        self._train_fut_slice = slice(max(0, T // 3), T)

    def _precompute_q_stats(self):
        """用全站两两算 q_feat 估 mean/std(留一: 估时 target/source 各取一半)。"""
        N = self.N
        if N < 3:
            self.q_mean = np.zeros(7, dtype=np.float32)
            self.q_std = np.ones(7, dtype=np.float32)
            return
        nt = min(64, N // 2)
        tgt = self.rng.choice(N, size=nt, replace=False)
        src_left = np.setdiff1d(np.arange(N), tgt)
        dist_ts = self.dist_all_NN[np.ix_(tgt, src_left)]
        q = compute_q_feat(dist_ts, self.e_svi_all[tgt], self.e_svi_all[src_left],
                           self.e_rs_all[tgt], self.e_rs_all[src_left])
        self.q_mean = q.mean(0).astype(np.float32)
        self.q_std = (q.std(0) + 1e-6).astype(np.float32)

    def __len__(self):
        return len(self.windows)

    def _q_feat_for(self, tgt_pos, src_pos):
        """给定 target/source 在 all_idx 中的局部位置, 算标准化 q_feat。
        返回 (N, 7): 每个站相对 source 集的证据质量(source 站自身填0, 不进专家)。"""
        N = self.N
        q = np.zeros((N, 7), dtype=np.float32)
        if len(tgt_pos) == 0 or len(src_pos) == 0:
            return q
        dist_ts = self.dist_all_NN[np.ix_(tgt_pos, src_pos)]      # (NU, NO)
        q_t = compute_q_feat(dist_ts,
                             self.e_svi_all[tgt_pos], self.e_svi_all[src_pos],
                             self.e_rs_all[tgt_pos], self.e_rs_all[src_pos])
        q_t = (q_t - self.q_mean) / self.q_std
        q[tgt_pos] = q_t
        return q

    def sample_batch_mask_fixed(self):
        """固定 mask (val/test 用): 用固定 rng 采样, 保证 val 指标稳定。"""
        import numpy as _np
        if getattr(self, "_cached_fixed_mask", None) is not None:
            return self._cached_fixed_mask
        fixed_rng = _np.random.default_rng(12345)
        self._cached_fixed_mask = self.sample_batch_mask(rng=fixed_rng)
        return self._cached_fixed_mask

    def sample_batch_mask(self, rng=None):
        """per-batch 共享 mask: 采样一组 target 站 (整个 batch 共享)。
        用全局 active 率选 target 候选(对齐 MoGERNN 论文 per-batch random masking)。
        返回 obs_mask (N,) bool, True=source False=target。"""
        if getattr(self, "_fixed_mask", None) is not None:
            return self._fixed_mask       # val/test 固定 mask
        rng = rng if rng is not None else self.rng
        N = self.N
        if self.vs_mode == "eval":
            obs_mask = np.ones(N, dtype=bool)
            obs_mask[self.vs_tgt_local] = False
            return obs_mask
        # 全局 target 候选: 训练时段未来平均有 active 的站 (AAS 站都 ~100%)
        fut_active_rate = self.active_all[:, self._train_fut_slice].mean(axis=1) \
            if hasattr(self, "_train_fut_slice") else self.active_all.mean(axis=1)
        tgt_pool = np.where(fut_active_rate >= 0.3)[0]
        if len(tgt_pool) < 2:
            tgt_pool = np.arange(N)
        n_tgt = max(1, int(round(N * self.mask_rate)))
        n_tgt = min(n_tgt, len(tgt_pool), N - 1)
        n_tgt = max(n_tgt, 1)
        tgt_pos = rng.choice(tgt_pool, size=n_tgt, replace=False)
        obs_mask = np.ones(N, dtype=bool)
        obs_mask[tgt_pos] = False
        if obs_mask.sum() == 0:
            obs_mask[tgt_pos[0]] = True
        return obs_mask

    def __getitem__(self, i):
        t0 = int(self.windows[i])
        P, F = self.P, self.F
        N = self.N
        hist = slice(t0, t0 + P)
        fut = slice(t0 + P, t0 + P + F)

        # per-batch 共享 mask: __getitem__ 不再做随机 mask, 返回全量。
        # mask 由 collate_dict 在 batch 层采样并应用 (batch 内所有样本共享一组 target)。
        # vs_mode="eval" 时 obs_mask 也由 collate 统一构造。
        obs_mask = np.ones(N, dtype=bool)   # 占位全 True(source), collate 会覆盖

        # 全站历史负荷 (N, P); target 历史置零由 collate 做(共享 mask)
        x = self.x_all[:, hist].copy()                    # (N, P) 全量, 不置零

        tau = self.tau[t0:t0 + P]                          # (P, d_time)
        e_svi = self.e_svi_all                             # (N, d_s)
        e_rs = self.e_rs_all                               # (N, d_r)
        dist = self.dist_all_NN                            # (N, N) 全站两两
        q_feat = np.zeros((N, 7), dtype=np.float32)        # 占位, collate 用共享 mask 算

        y = self.x_all[:, fut]                             # (N, F)
        y_mask = self.active_all[:, fut]                   # (N, F) active=可监督
        y_order = self.order_all[:, fut]                   # (N, F) 有订单

        return {
            "x": torch.tensor(x, dtype=torch.float32),           # (N, P)
            "obs_mask": torch.tensor(obs_mask, dtype=torch.bool),  # (N,)
            "tau": torch.tensor(tau, dtype=torch.float32),        # (P, d_time)
            "dist": torch.tensor(dist, dtype=torch.float32),      # (N, N)
            "e_svi": torch.tensor(e_svi, dtype=torch.float32),    # (N, d_s)
            "e_rs": torch.tensor(e_rs, dtype=torch.float32),      # (N, d_r)
            "q_feat": torch.tensor(q_feat, dtype=torch.float32),  # (N, 7)
            "y": torch.tensor(y, dtype=torch.float32),            # (N, F)
            "y_mask": torch.tensor(y_mask, dtype=torch.bool),     # (N, F)
            "y_order": torch.tensor(y_order, dtype=torch.bool),   # (N, F)
            "N": N,
            "n_target": int(round(N * self.mask_rate)),
            "t0": t0,
        }


def collate_dict(batch, dataset=None):
    """多窗口 stack 成 (B, N, ...)。各窗口 N 一致(固定优质站)。

    若提供 dataset: 做 per-batch 共享 mask —— 采一组 target (batch 内所有样本共享),
    应用到 obs_mask/x(置零target历史)/q_feat。对齐 MoGERNN 论文 per-batch random masking,
    且使 forward 可向量化 (batch 内 mask 一致)。
    不提供 dataset: 退化到原行为(各样本自带 obs_mask, 不共享)。"""
    B = len(batch)
    keys = ["x", "obs_mask", "tau", "dist", "e_svi", "e_rs", "q_feat",
            "y", "y_mask", "y_order"]
    out = {}
    for k in keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)   # (B, ...)
    out["N"] = batch[0]["N"]
    out["n_target"] = batch[0]["n_target"]
    out["x_full"] = out["x"].clone()

    if dataset is not None:
        import numpy as _np
        # 采一组 batch 共享的 mask
        obs = dataset.sample_batch_mask()           # (N,) bool, True=source
        N = obs.shape[0]
        tgt_pos = _np.where(~obs)[0]
        src_pos = _np.where(obs)[0]
        # 全 batch 共享 obs_mask (B,N)
        obs_t = torch.tensor(obs, dtype=torch.bool)
        out["obs_mask"] = obs_t.unsqueeze(0).expand(B, -1).contiguous()
        # 置零 target 站历史: x (B,N,P)
        out["x"] = out["x"] * obs_t.float().unsqueeze(0).unsqueeze(-1)
        # 共享 q_feat (N,7) -> (B,N,7): 用 batch 共享的 tgt/src 算一次
        q = dataset._q_feat_for(tgt_pos, src_pos)   # (N,7)
        out["q_feat"] = torch.tensor(q, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1).contiguous()
        out["n_target"] = int((~obs).sum())
    return out
