# -*- coding: utf-8 -*-
"""ColdStartForecaster: 组装创新点1(三专家+精度融合)与创新点2(UM-GRU) + 直接多步预测头。
对应 v2 文档 §5 / §6 / §7 / §9 / §12 / §16 / §17。

forward 在单一时刻 t 上对未观测站做重建; 时间递推由本模块按 P 步滚动。
为简洁, 假设静态上下文与距离/嵌入对全部时刻不变, 仅 observed 负荷 x 和时间编码 tau 随 t 变。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import MLP, SharedProj, Decoder
from .experts import GeoEdgeWeight, DistExpert, SviExpert, RsExpert
from .fusion import MoGEFusion
from .um_gru import UMGRUCell, PlainGRUCell, AttentionPool


class ColdStartForecaster(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg

        # ---- 共享投影与解码器 (§5) ----
        self.shared_proj = SharedProj(c.enc_x_raw_dim, c.d, c.hidden)
        self.decoder = Decoder(c.d)

        # ---- 观测负荷原始编码器 Enc_x^raw ----
        # 输入: 标量负荷 x + 时间 tau
        self.enc_x_raw = MLP(1 + c.d_time, c.hidden, c.enc_x_raw_dim, n_layers=2, act="gelu")

        # ---- 环境上下文编码: c_env = Enc_env([e_svi, e_rs]) (替代桩级属性) ----
        # 未观测站无桩级属性, 用全城可得的 SVI+RS 嵌入派生静态上下文, 观测/未观测对称
        self.enc_env = MLP(c.d_s + c.d_r, c.hidden, c.d_env, n_layers=2, act="gelu")

        # ---- 图专家 (方案③): 共享地理边权 + 3 专家 payload 不同 ----
        #   DIST: payload=历史编码h (动态, 真实负荷信号)
        #   SVI:  payload=街景特征e_svi (静态, 功能区先验)
        #   RS:   payload=遥感特征e_rs (静态, 建成环境先验)
        # 三专家共享地理边权 W_dist, payload 不同 → 输出有差异 → 门控有意义
        self.geo_edge = GeoEdgeWeight(c)
        self.expert_dist = DistExpert(c)
        self.expert_svi = SviExpert(c)
        self.expert_rs = RsExpert(c)
        self.n_experts = 3

        # ---- 门控融合: 静态门控 [e_svi, e_rs] (不含τ防坍缩) + 矩匹配 ----
        gate_in_dim = c.d_s + c.d_r
        self.fusion = MoGEFusion(c, gate_in_dim, n_experts=self.n_experts,
                                 temperature=getattr(c, "gate_temperature", 1.0))

        # ---- 隐方差 -> 负荷空间方差映射: v = σ²_min + α0 + Σ α_k R̃_k (§7.2) ----
        # α_k = softplus 参数化, 非负; 初值取小 (softplus(-4)≈0.018), 使 v 起始接近 σ²_min
        self.raw_alpha = nn.Parameter(torch.full((c.d,), -4.0))
        self.raw_alpha0 = nn.Parameter(torch.tensor(-4.0))

        # ---- 时序时间单元 (§12) ----
        # 开关 cfg.temporal:
        #   "um_gru"       : 创新点2 不确定性调制 GRU (UMGRUCell, 2层先验 + 乘性可靠性门 q)
        #   "um_gru_no_eta": 同 2层容量但去掉 η/q 调制 (q=可学习常数), 归因 PICP 优势是否来自调制
        #   "gru"          : 普通 GRU (PlainGRUCell, 单层) —— 消融对照
        _temporal = getattr(c, "temporal", "um_gru")
        if _temporal == "gru":
            self.temporal = "gru"
            self.plain_gru = PlainGRUCell(c)
            self.um_gru = None
        elif _temporal == "um_gru_no_eta":
            self.temporal = "um_gru"   # 复用 um_gru 前向路径 (UMGRUCell 内部 no_eta 分支)
            self.um_gru = UMGRUCell(c, no_eta=True)
            self.plain_gru = None
        elif _temporal == "um_gru_routed":
            # 硬路由: source(AAS, 有历史)走 PlainGRU, target(VS, 缺失)走 UM-GRU
            # 直击根因: 有确定值的节点不该被不确定性调制压信号, 用完整三门 GRU;
            # 只有缺失节点(重建 z_rec 有真实方差)才需要 η/q 调制。
            self.temporal = "um_gru_routed"
            self.um_gru = UMGRUCell(c)
            self.plain_gru = PlainGRUCell(c)
            self.split_head = False
        elif _temporal == "um_gru_routed_split":
            # 步骤1: 硬路由 + source/target 各自独立的 pool/head/head_logvar
            # 修根因: ①共享 head 被 target UM 状态梯度污染 source; ②配合 source loss 提权
            # target 分支(UM-GRU + 其 pool/head_logvar)完全不动, 保住 σ 校准
            self.temporal = "um_gru_routed"   # 复用硬路由前向路径
            self.split_head = True
            self.um_gru = UMGRUCell(c)
            self.plain_gru = PlainGRUCell(c)
        else:
            self.temporal = "um_gru"
            self.um_gru = UMGRUCell(c)
            self.plain_gru = None

        # ---- 状态初始化 (§15): 由环境上下文生成 ----
        self.s0_head = MLP(c.d_env, c.hidden, c.d, n_layers=2, act="gelu")

        # ---- 池化 + 预测头 (§16) ----
        self.pool = AttentionPool(c.d, c.hidden) if c.use_attn_pool else None
        head_in = c.d + c.d_env
        self.head_mu = MLP(head_in, c.hidden, c.F, n_layers=2, act="gelu")
        self.head_logvar = MLP(head_in, c.hidden, c.F, n_layers=2, act="gelu")
        # 步骤1: source 独立 pool/head (隔离 target UM 梯度污染)
        if getattr(self, "split_head", False):
            self.pool_src = AttentionPool(c.d, c.hidden) if c.use_attn_pool else None
            self.head_mu_src = MLP(head_in, c.hidden, c.F, n_layers=2, act="gelu")
            self.head_logvar_src = MLP(head_in, c.hidden, c.F, n_layers=2, act="gelu")
        else:
            self.split_head = False

    def _active_expert_idx(self):
        """Return active expert indices for expert-level ablations.

        方案③三专家顺序: 0=DIST, 1=SVI, 2=RS。
        支持两种融合下的单专家消融:
          - no_*     : 门控融合(full) 下去掉某专家
          - mean_no_*: mean_fusion 主模型下去掉某专家 (消融表用, 干净归因)
        """
        mode = getattr(self.cfg, "expert_ablation", "none")
        # 门控(full)下消融
        if mode == "no_dist":
            return [1, 2]
        if mode == "no_svi":
            return [0, 2]
        if mode == "no_rs":
            return [0, 1]
        # mean_fusion 主模型下消融 (只变专家数, 融合方式固定mean)
        if mode == "mean_no_dist":
            return [1, 2]
        if mode == "mean_no_svi":
            return [0, 2]
        if mode == "mean_no_rs":
            return [0, 1]
        return None

    def _distance_neighbor_reconstruct(self, dist, h_obs_all):
        """Coarse no-Innovation-1 baseline: inverse-distance Top-M source mean.

        dist: (NU, NO), h_obs_all: (P, NO, d). Returns (P, NU, d), (P, NU, d).
        """
        c = self.cfg
        NU, NO = dist.shape
        if NO == 0:
            P = h_obs_all.size(0)
            z = torch.zeros(P, NU, c.d, device=h_obs_all.device, dtype=h_obs_all.dtype)
            R = torch.full_like(z, float(c.R_max))
            return z, R
        k = min(int(c.M), NO)
        vals, idx = torch.topk(dist, k=k, largest=False, dim=1)      # (NU,k)
        h_sel = h_obs_all[:, idx, :]                                # (P,NU,k,d)
        w = 1.0 / (vals.clamp_min(1e-6))
        w = w / (w.sum(dim=1, keepdim=True) + c.eps)                # (NU,k)
        z = (h_sel * w.unsqueeze(0).unsqueeze(-1)).sum(dim=2)        # (P,NU,d)
        R = (h_sel - z.unsqueeze(2)).pow(2)
        R = (R * w.unsqueeze(0).unsqueeze(-1)).sum(dim=2) + float(c.R_obs)
        R = torch.clamp(R, min=c.R_min, max=c.R_max)
        return z, R

    # ------------------------------------------------------------------ #
    # 辅助: 在某时刻 t 对未观测站做重建, 返回 (z_rec, R_rec, pi, expert_outs)
    # ------------------------------------------------------------------ #
    def reconstruct_unobserved(self, t, batch):
        """单时刻重建 (诊断用)。方案③: 共享地理边权 + 3 图专家 payload 不同。"""
        c = self.cfg
        tau_t = batch["tau"][t]                          # (d_time,) 全城统一时刻编码
        NU = batch["N_U"]
        h_obs_t = batch["h_obs"][:, t]                   # (N_O, d) 观测站该时刻隐藏特征

        # 目标 = 未观测站 (前 NU 个), 源 = 观测站
        c_tgt = batch["c_env"][:NU]                       # (NU, d_env)
        c_src = batch["c_env"][NU:]                       # (N_O, d_env)
        e_svi_tgt = batch["e_svi"][:NU]
        e_svi_src = batch["e_svi"][NU:]
        e_rs_tgt = batch["e_rs"][:NU]
        e_rs_src = batch["e_rs"][NU:]
        dist = batch["dist"]                             # (NU, N_O)

        if getattr(c, "expert_ablation", "none") == "no_innovation1":
            z_seq, R_seq = self._distance_neighbor_reconstruct(dist, h_obs_t.unsqueeze(0))
            pi = h_obs_t.new_ones(NU, 1)
            expert_outs = {
                "mu_dist": z_seq[0], "R_dist": R_seq[0],
                "mu_svi": z_seq[0], "R_svi": R_seq[0],
                "mu_rs": z_seq[0], "R_rs": R_seq[0],
                "pi": pi,
            }
            return z_seq[0], R_seq[0], expert_outs

        # 共享地理边权 W: (NU, NO)
        W, _ = self.geo_edge(dist, tau_t)

        # 3 图专家 (payload 不同, 边权共享)
        mu_dist, R_dist = self.expert_dist(None, h_obs_t, W, c_tgt, c_src, tau_t)
        mu_svi, R_svi = self.expert_svi(e_svi_tgt, e_svi_src, W, c_tgt, c_src, tau_t)
        mu_rs, R_rs = self.expert_rs(e_rs_tgt, e_rs_src, W, c_tgt, c_src, tau_t)

        mus = torch.stack([mu_dist, mu_svi, mu_rs], dim=0)   # (3, NU, d)
        Rs = torch.stack([R_dist, R_svi, R_rs], dim=0)       # (3, NU, d)

        # 静态门控输入 [e_svi, e_rs] (不含 τ 防坍缩)
        gate_in = torch.cat([e_svi_tgt, e_rs_tgt], dim=-1)   # (NU, d_s+d_r)

        z_rec, R_rec, pi = self.fusion(mus, Rs, gate_in,
                                       active_idx=self._active_expert_idx(),
                                       c_tgt=c_tgt, tau=tau_t)
        expert_outs = {
            "mu_dist": mu_dist, "R_dist": R_dist,
            "mu_svi": mu_svi, "R_svi": R_svi,
            "mu_rs": mu_rs, "R_rs": R_rs,
            "pi": pi,
        }
        return z_rec, R_rec, expert_outs

    def reconstruct_unobserved_all(self, batch):
        """批量版: 一次处理全部 P 个时刻, 无 for 循环。返回 (P,NU,d) 序列。
        现支持向量化: h_obs 已是 (P, N_O, d) 形式(P 可为 P*B 大P), 其余静态特征无 B 维。
        """
        c = self.cfg
        NU = batch["N_U"]
        h_obs_all = batch["h_obs"]                       # (P, N_O, d) 或旧 (N_O, P, d)
        tau_all = batch["tau"]                           # (P, d_time), P 为实际(向量化时 P*B)
        # 用 tau 的第0维判定 P, 避免 N_O==c.P 时误转置 (codex 审查)
        if h_obs_all.size(0) == tau_all.size(0):
            pass   # 已是 (P, NO, d)
        elif h_obs_all.size(1) == tau_all.size(0):
            h_obs_all = h_obs_all.permute(1, 0, 2).contiguous()   # 旧 (N_O,P,d) -> (P,N_O,d)
        else:
            raise ValueError(f"h_obs {tuple(h_obs_all.shape)} 与 tau {tuple(tau_all.shape)} 不兼容")
        P = h_obs_all.size(0)                            # 实际 P (向量化时为 P*B)

        c_tgt = batch["c_env"][:NU]                      # (NU, d_env)
        c_src = batch["c_env"][NU:]
        e_svi_tgt, e_svi_src = batch["e_svi"][:NU], batch["e_svi"][NU:]
        e_rs_tgt, e_rs_src = batch["e_rs"][:NU], batch["e_rs"][NU:]
        dist = batch["dist"]                             # (NU, N_O)

        if getattr(c, "expert_ablation", "none") == "no_innovation1":
            # 对照基线: 距离 Top-M 源站历史均值 (不用图专家)
            z_rec_seq, R_rec_seq = self._distance_neighbor_reconstruct(dist, h_obs_all)
            self._last_experts_p0 = {
                "mu_dist": z_rec_seq[0], "R_dist": R_rec_seq[0],
                "mu_svi": z_rec_seq[0], "R_svi": R_rec_seq[0],
                "mu_rs": z_rec_seq[0], "R_rs": R_rec_seq[0],
                "pi": h_obs_all.new_ones(NU, 1),
            }
            return z_rec_seq, R_rec_seq

        # 共享地理边权 W_all: dist (NU,NO) + tau_all (P,d_time) → (P,NU,NO)
        dist_P = dist.unsqueeze(0).expand(P, -1, -1)     # (P, NU, NO)
        W_all, _ = self.geo_edge(dist_P, tau_all)        # (P, NU, NO)

        # 3 图专家 (payload 不同, 共享边权 W_all):
        #   DIST: payload = h_obs_all (P,NO,d) 历史编码 (payload_is_encoded)
        #   SVI:  payload = e_svi_src (NO,d_s) 街景静态
        #   RS:   payload = e_rs_src  (NO,d_r) 遥感静态
        mu_dist, R_dist = self.expert_dist.forward_all(
            None, h_obs_all, W_all, c_tgt, c_src, tau_all)
        mu_svi, R_svi = self.expert_svi.forward_all(
            e_svi_tgt, e_svi_src, W_all, c_tgt, c_src, tau_all)
        mu_rs, R_rs = self.expert_rs.forward_all(
            e_rs_tgt, e_rs_src, W_all, c_tgt, c_src, tau_all)

        mus = torch.stack([mu_dist, mu_svi, mu_rs], dim=0)   # (3, P, NU, d)
        Rs = torch.stack([R_dist, R_svi, R_rs], dim=0)       # (3, P, NU, d)

        # 暂存 t=0 专家输出 (供 forward 构造 experts_t0 诊断)
        self._last_experts_p0 = {
            "mu_dist": mu_dist[0], "R_dist": R_dist[0],
            "mu_svi": mu_svi[0], "R_svi": R_svi[0],
            "mu_rs": mu_rs[0], "R_rs": R_rs[0],
        }

        # 静态门控输入 [e_svi, e_rs] (不含 τ 防坍缩)
        gate_in = torch.cat([e_svi_tgt, e_rs_tgt], dim=-1)   # (NU, d_s+d_r)

        z_rec_seq, R_rec_seq, pi = self.fusion.forward_all(
            mus, Rs, gate_in, active_idx=self._active_expert_idx(),
            c_tgt=c_tgt, tau=tau_all)
        self._last_experts_p0["pi"] = pi[0]              # t=0 门控权重 (NU, n_experts)
        return z_rec_seq, R_rec_seq                      # (P,NU,d), (P,NU,d)

    def _build_evidence(self, batch, mu_svi, mu_rs):
        """构造证据质量向量 q (NU, 7): dist 3 + svi 2 + rs 2。
        用 batch 里预算好的静态证据 (避免重复算 attention)。"""
        return batch["q_feat"]     # (NU, 7), 由调用方预算

    # ------------------------------------------------------------------ #
    # 隐方差 -> 负荷空间标量方差
    # ------------------------------------------------------------------ #
    def hidden_to_load_var(self, R_hidden):
        """R_hidden: (..., d) -> v (...,) 标量负荷方差。
        v = σ²_min + α0 + Σ α_k R_k,  α_k=softplus 非负。§7.2"""
        c = self.cfg
        alpha = F.softplus(self.raw_alpha)
        alpha0 = F.softplus(self.raw_alpha0)
        v = c.sigma_min2 + alpha0 + (alpha * R_hidden).sum(-1)
        return v.clamp(min=c.sigma_min2)

    # ------------------------------------------------------------------ #
    # MoGERNN 式重建: 对一个 batch 样本 b, 用 obs_mask 切 src/tgt, 复用
    # reconstruct_unobserved_all 算 target 站 z_rec/R_rec。
    # 输入均为该样本的 (去掉 B 维) 张量。
    # ------------------------------------------------------------------ #
    def _reconstruct_one_sample(self, h_all_b, obs_mask_b, tau_b,
                                e_svi_b, e_rs_b, c_env_b, dist_b, q_feat_b,
                                device):
        """h_all_b: (N,P,d) 全站历史编码(已置零 target); 返回 z_rec_seq(N,P,d),
        R_rec_seq(N,P,d) —— 只在 target 站有效(source 站位置填占位, 外部 where 覆盖)。"""
        c = self.cfg
        P = c.P
        N = h_all_b.size(0)
        NU = int((~obs_mask_b).sum().item())
        if NU == 0:
            # 没有 target, 无需重建
            zr = torch.zeros(N, P, c.d, device=device)
            Rr = torch.full((N, P, c.d), c.R_obs, device=device)
            return zr, Rr, None
        NO = N - NU
        # target 在前 NU, source 在后 NO (内部临时重排)
        tgt_idx = torch.where(~obs_mask_b)[0]
        src_idx = torch.where(obs_mask_b)[0]

        h_obs = h_all_b[src_idx]                        # (NO, P, d)
        # 临时 batch: 把 target 放前 source 放后, 复用 reconstruct_unobserved_all
        # reconstruct_unobserved_all 内部对 c_env/e_svi/e_rs 用 [:NU]/[NU:] 切片,
        # 这里把 target 放前 source 放后, 构造重排版本供内部切片。
        order = torch.cat([tgt_idx, src_idx])           # (N,) tgt 前 src 后
        # dist 需要 (NU, NO): target->source
        tmp = {
            "h_obs": h_all_b[src_idx],                  # (NO, P, d) source 历史
            "tau": tau_b,                               # (P, d_time)
            "e_svi": e_svi_b[order],                    # (N, d_s) tgt 前 src 后
            "e_rs": e_rs_b[order],                      # (N, d_r)
            "c_env": c_env_b[order],                    # (N, d_env)
            "dist": dist_b[tgt_idx][:, src_idx],        # (NU, NO)
            "q_feat": q_feat_b[tgt_idx],                # (NU, 7)
            "N_U": NU,
        }

        z_rec_seq_P, R_rec_seq_P = self.reconstruct_unobserved_all(tmp)  # (P,NU,d)
        z_rec_seq = z_rec_seq_P.permute(1, 0, 2).contiguous()    # (NU,P,d)
        R_rec_seq = R_rec_seq_P.permute(1, 0, 2).contiguous()    # (NU,P,d)

        # 散回 (N,P,d): target 位置填重建值, source 位置填占位(外部 where 覆盖)
        zr = torch.zeros(N, P, c.d, device=device)
        Rr = torch.full((N, P, c.d), float(c.R_obs), device=device)
        zr[tgt_idx] = z_rec_seq
        Rr[tgt_idx] = R_rec_seq
        expert_first = getattr(self, "_last_experts_p0", None)
        return zr, Rr, expert_first

    # ------------------------------------------------------------------ #
    # forward: MoGERNN 全站 + mask 向量, 支持 B 维
    # ------------------------------------------------------------------ #
    def _reconstruct_batch(self, h_all, obs_mask, tau_full, e_svi, e_rs,
                           c_env, dist, q_feat, device):
        """向量化重建 (per-batch 共享 mask): batch 内所有样本 tgt/src 一致。
        h_all: (B,N,P,d); obs_mask: (B,N) bool batch内一致; 其余 (B,N,*) / (B,N,N)。
        返回 z_tilde(R_tilde) (B,N,P,d), expert_first_b0。

        关键: e_svi/e_rs/c_env/dist 都是静态(不随窗口变), 故 tgt/src 的特征对全 batch 相同;
        只有 h_obs(历史编码) 和 tau(时间) 随样本变。把 B*P 堆成"大P", 复用
        reconstruct_unobserved_all (它本来就处理 P 维)。"""
        c = self.cfg
        P = c.P
        B, N, _, _ = h_all.shape
        # 防御: per-batch 共享 mask 要求 batch 内 obs_mask 一致 (codex 审查)
        assert (obs_mask == obs_mask[:1]).all(), "向量化要求 batch 内 obs_mask 共享 (用 per-batch mask)"
        om0 = obs_mask[0]
        tgt_idx = torch.where(~om0)[0]
        src_idx = torch.where(om0)[0]
        NU = tgt_idx.numel()
        if NU == 0:
            zr = torch.zeros(B, N, P, c.d, device=device)
            Rr = torch.full((B, N, P, c.d), float(c.R_obs), device=device)
            return zr, Rr, None

        # 静态特征 (全 batch 共享, 用 [0] 切一次): tgt 在前 src 在后
        c0 = c_env[0]                                 # (N, d_env)
        order = torch.cat([tgt_idx, src_idx])
        c_env_ord = c0[order]                         # (N, d_env) tgt前src后
        e_svi_ord = e_svi[0][order]
        e_rs_ord = e_rs[0][order]
        dist_ts = dist[0][tgt_idx][:, src_idx]        # (NU, NO) 静态
        q_tgt = q_feat[0][tgt_idx]                    # (NU, 7) collate已按共享mask算

        # 动态特征 (随样本变): h_obs, tau → B*P 堆成大P
        NO = src_idx.numel()
        h_obs = h_all[:, src_idx]                      # (B,NO,P,d)
        h_obs_PB = h_obs.permute(2, 0, 1, 3).reshape(P * B, NO, c.d)   # (P*B,NO,d)
        tau_PB = tau_full.permute(1, 0, 2).reshape(P * B, -1)          # (P*B,d_time)

        tmp = {
            "h_obs": h_obs_PB, "tau": tau_PB,
            "e_svi": e_svi_ord, "e_rs": e_rs_ord, "c_env": c_env_ord,
            "dist": dist_ts, "q_feat": q_tgt, "N_U": NU,
        }
        z_rec_PB, R_rec_PB = self.reconstruct_unobserved_all(tmp)  # (P*B,NU,d)
        # 散回 (B,N,P,d); AMP下统一转同一dtype (autocast可能让z/R内部dtype不一致)
        z_rec = z_rec_PB.reshape(P, B, NU, c.d).permute(1, 2, 0, 3).contiguous()   # (B,NU,P,d)
        R_rec = R_rec_PB.reshape(P, B, NU, c.d).permute(1, 2, 0, 3).contiguous()
        zr = torch.zeros(B, N, P, c.d, device=device, dtype=z_rec.dtype)
        Rr = torch.full((B, N, P, c.d), float(c.R_obs), device=device, dtype=z_rec.dtype)
        zr[:, tgt_idx] = z_rec
        Rr[:, tgt_idx] = R_rec.to(z_rec.dtype)
        expert_first = getattr(self, "_last_experts_p0", None)
        return zr, Rr, expert_first

    def forward(self, batch):
        """
        MoGERNN 式 batch (由 CityWindowDataset / collate_dict 构造):
          x:        (B, N, P)     全 N 站历史归一化负荷 (target 站历史已置零)
          obs_mask: (B, N) bool   True=source, False=被mask的target
          tau:      (B, P, d_time)
          dist:     (B, N, N)     全站两两距离
          e_svi:    (B, N, d_s); e_rs: (B, N, d_r)
          q_feat:   (B, N, 7)     每站相对 source 集的证据质量(target 有效)
        returns dict, mu_pred: (B, N, F)
        """
        c = self.cfg
        P = c.P
        # 统一把所有张量键搬到 x 的 device (调用方不必逐个 to)
        device = batch["x"].device
        for _k in ["x", "obs_mask", "tau", "dist", "e_svi", "e_rs", "q_feat"]:
            if _k in batch and torch.is_tensor(batch[_k]):
                batch[_k] = batch[_k].to(device)
        # 兼容单样本(无 B 维): 自动 unsqueeze
        single = False
        x = batch["x"]
        if x.dim() == 2:
            single = True
            for _k in ["x", "obs_mask", "tau", "dist", "e_svi", "e_rs", "q_feat"]:
                batch[_k] = batch[_k].unsqueeze(0)
        B, N, P_b = batch["x"].shape
        assert P_b == P, f"P mismatch {P_b} vs cfg {P}"
        obs_mask = batch["obs_mask"]                     # (B, N)
        tau_full = batch["tau"]                          # (B, P, d_time)
        e_svi = batch["e_svi"]                           # (B, N, d_s)
        e_rs = batch["e_rs"]                             # (B, N, d_r)
        dist = batch["dist"]                             # (B, N, N)
        q_feat = batch["q_feat"]                         # (B, N, 7)

        # ---- 全站历史编码 h_all = shared_proj(enc_x_raw([x, tau])) ----
        x_exp = batch["x"].unsqueeze(-1)                 # (B, N, P, 1)
        tau_exp = tau_full.unsqueeze(1).expand(-1, N, -1, -1)  # (B, N, P, d_time)
        enc_in = torch.cat([x_exp, tau_exp], dim=-1)     # (B, N, P, 1+d_time)
        h_all = self.shared_proj(self.enc_x_raw(enc_in)) # (B, N, P, d)
        # target 站历史已置零 -> 编码后再乘 obs_mask 确保 target 严格为 0(防御)
        h_all = h_all * obs_mask.unsqueeze(-1).unsqueeze(-1).type_as(h_all)

        # ---- 环境上下文 c_env = Enc_env([e_svi, e_rs]) (全站每个站) ----
        c_env = self.enc_env(torch.cat([e_svi, e_rs], dim=-1))   # (B, N, d_env)

        # ---- 向量化重建 target 站 (per-batch 共享 mask → 所有样本 tgt/src 一致) ----
        # 用 obs_mask[0] 切 target/source (batch 内一致), 整个 batch 一次重建。
        z_tilde, R_tilde, expert_first_b0 = self._reconstruct_batch(
            h_all, obs_mask, tau_full, e_svi, e_rs, c_env, dist, q_feat, device)
        # source 站: z̃ = h_all; target 站: z̃ = z_rec
        om = obs_mask.unsqueeze(-1).unsqueeze(-1)                  # (B,N,1,1) bool
        z_tilde = torch.where(om, h_all, z_tilde)
        # source 站方差用 R_obs 常数; target 用 R_rec(_reconstruct_one_sample 已在 tgt 位填 R_rec)
        R_obs_full = torch.full_like(R_tilde, float(c.R_obs))
        R_tilde = torch.where(om, R_obs_full, R_tilde)

        # 标量负荷空间方差 v (每时刻每站)
        v_seq = self.hidden_to_load_var(R_tilde)         # (B, N, P)

        # ---- 时序单元: (B,N) 展平成 BN 跑 ----
        BN = B * N
        c_static = c_env.reshape(BN, -1)                 # (BN, d_env)
        z_tilde_flat = z_tilde.reshape(BN, P, c.d)
        v_seq_flat = v_seq.reshape(BN, P)
        tau_flat = tau_full.unsqueeze(1).expand(-1, N, -1, -1).reshape(BN, P, c.d_time)
        S_list = []
        Q_list = []
        if self.temporal == "um_gru":
            hidden = self.um_gru.init_hidden(BN, device)
            for t in range(P):
                z_t = z_tilde_flat[:, t]                 # (BN, d)
                v_t = v_seq_flat[:, t]                   # (BN,)
                tau_t = tau_flat[:, t]                   # (BN, d_time)
                s, q, eta, hidden = self.um_gru(z_t, v_t, c_static, tau_t, hidden)
                S_list.append(s)
                Q_list.append(q)
        elif self.temporal == "um_gru_routed":
            # 硬路由: source 走 PlainGRU, target 走 UM-GRU。obs_mask (B,N) -> (BN,) bool
            src_mask_bn = obs_mask.reshape(BN)                  # True=source
            tgt_mask_bn = ~src_mask_bn                          # True=target
            n_src = int(src_mask_bn.sum().item())
            n_tgt = BN - n_src
            # source 隐状态 (PlainGRU, 单层)
            h_src = self.plain_gru.init_hidden(n_src, device) if n_src > 0 else None
            # target 隐状态 (UM-GRU, 2层 tuple)
            h_tgt = self.um_gru.init_hidden(n_tgt, device) if n_tgt > 0 else None
            for t in range(P):
                z_t = z_tilde_flat[:, t]                 # (BN, d)
                v_t = v_seq_flat[:, t]                   # (BN,)
                tau_t = tau_flat[:, t]                   # (BN, d_time)
                s = torch.zeros(BN, c.d, device=device)
                q_out = torch.zeros(BN, c.d, device=device)
                # source 分支: PlainGRU (完整三门, z_t 全程参与)
                if n_src > 0:
                    s_src, h_src = self.plain_gru(
                        z_t[src_mask_bn], c_static[src_mask_bn],
                        tau_t[src_mask_bn], h_src)
                    s[src_mask_bn] = s_src
                # target 分支: UM-GRU (η/q 不确定性调制)
                if n_tgt > 0:
                    s_tgt, q_tgt, eta_tgt, h_tgt = self.um_gru(
                        z_t[tgt_mask_bn], v_t[tgt_mask_bn],
                        c_static[tgt_mask_bn], tau_t[tgt_mask_bn], h_tgt)
                    s[tgt_mask_bn] = s_tgt
                    q_out[tgt_mask_bn] = q_tgt
                S_list.append(s)
                Q_list.append(q_out)
        else:  # "gru": 普通 GRU 消融, 不用 v_rec/q/eta
            hidden = self.plain_gru.init_hidden(BN, device)
            for t in range(P):
                z_t = z_tilde_flat[:, t]                 # (BN, d)
                tau_t = tau_flat[:, t]                   # (BN, d_time)
                s, hidden = self.plain_gru(z_t, c_static, tau_t, hidden)
                S_list.append(s)
                Q_list.append(torch.zeros_like(s))       # 占位, 保持输出 shape 一致
        S = torch.stack(S_list, dim=1).reshape(B, N, P, c.d)
        Q_seq = torch.stack(Q_list, dim=1).reshape(B, N, P, c.d)
        v_seq = v_seq                                    # (B, N, P)

        # ---- 池化 + 预测头 (§16) ----
        # AttentionPool 写死对 (N,P,d) 在 P 维 attention; 把 (B,N,P,d) 重排成 (BN,P,d)
        if self.pool is not None:
            g_flat = self.pool(S.reshape(B * N, P, c.d))     # (BN, d)
            g = g_flat.reshape(B, N, c.d)                    # (B, N, d)
        else:
            g = S[:, :, -1]                                  # (B, N, d)
        head_in = torch.cat([g, c_env], dim=-1)              # (B, N, d+d_env)

        if self.split_head:
            # 步骤1: source/target 各自独立 pool/head, 按 obs_mask 合并
            # source 分支(走 PlainGRU 状态)用 _src 头, target 分支(走 UM 状态)用原头
            if self.pool_src is not None:
                g_src_flat = self.pool_src(S.reshape(B * N, P, c.d))
                g_src = g_src_flat.reshape(B, N, c.d)
            else:
                g_src = S[:, :, -1]
            head_in_src = torch.cat([g_src, c_env], dim=-1)
            mu_src = self.head_mu_src(head_in_src)
            logvar_src = self.head_logvar_src(head_in_src)
            mu_tgt = self.head_mu(head_in)                   # target 用原 head (保 σ 校准)
            logvar_tgt = self.head_logvar(head_in)
            om4 = obs_mask.unsqueeze(-1)                      # (B,N,1) True=source
            mu_pred = torch.where(om4, mu_src, mu_tgt)
            logvar_pred = torch.where(om4, logvar_src, logvar_tgt)
        else:
            mu_pred = self.head_mu(head_in)                  # (B, N, F)
            logvar_pred = self.head_logvar(head_in)          # (B, N, F)
        sigma2_pred = F.softplus(logvar_pred) + c.pred_sigma_min2
        sigma_pred = sigma2_pred.sqrt()

        # ---- 观测自编码 (§5.2): 对 source 站 t=0 解码 (仅 b=0 诊断) ----
        src0 = torch.where(obs_mask[0])[0]
        if src0.numel() > 0:
            x_obs_hat = self.decoder(h_all[0, src0, 0])  # (n_src0,)
        else:
            x_obs_hat = h_all[0, :, 0].new_zeros(1)

        return {
            "mu_pred": mu_pred,                          # (B, N, F)
            "sigma_pred": sigma_pred,                    # (B, N, F)
            "z_tilde": z_tilde,                          # (B, N, P, d)
            "R_tilde": R_tilde,                          # (B, N, P, d)
            "S": S,                                      # (B, N, P, d)
            "Q": Q_seq,                                  # (B, N, P, d)
            "v_seq": v_seq,                              # (B, N, P)
            "z_rec_t0_b0tgt": None,                      # 占位(诊断见 expert_first)
            "experts_t0_b0": expert_first_b0,
            "x_obs_hat": x_obs_hat,
            "single": single,
        }
