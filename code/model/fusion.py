# -*- coding: utf-8 -*-
"""创新点1 (方案①重写): 2 专家门控融合 (矩匹配, 静态门控防坍缩)。

设计要点 (修复原 router 坍缩成 one-hot):
  - 门控分数用【静态特征 [e_svi, e_rs]】算, 不含 τ (专家内部已吃 τ,
    门控再吃 τ 会学成"看时间选专家", 加剧坍缩)。
  - 融合方差必须含【专家分歧项 (μ^m − μ)²】, 否则门控会偏向低 R 专家。
  - 温度 T 软化 softmax, 防止 logit 爆炸成 one-hot。

数学 (n_experts=2, 矩匹配):
  s_i = MLP_gate([e_svi_i, e_rs_i])              # (NU, 2) 静态门控分数
  π_i = softmax(s_i / T)                         # (NU, 2)
  μ   = Σ_m π^m ⊙ μ^m
  R   = Σ_m π^m ⊙ ( R^m + (μ^m − μ)² )           # 含分歧, 防坍缩
"""
import math

import torch
import torch.nn as nn

from .layers import MLP

# 融合方式对比 (审稿人补充实验) 新增的三种融合, 由 cfg.expert_ablation 选择。
# 与 mean_fusion 一样不做专家级消融 (active_idx 必须为 None)。
VARIANT_FUSION_MODES = ("precision_fusion", "gate_fusion", "attn_fusion")


class MoGEFusion(nn.Module):
    """2 (或 n) 专家矩匹配融合, 静态门控。

    支持专家级消融 (active_idx) 与 mean_fusion / no_disagreement 对照。
    """

    def __init__(self, cfg, gate_in_dim, n_experts=2, temperature=1.0):
        super().__init__()
        self.cfg = cfg
        self.n_experts = n_experts
        self.temperature = temperature
        c = cfg
        # 静态门控: [e_svi, e_rs] → n_experts 分数 (不含 τ, 防坍缩)
        self.gate = MLP(gate_in_dim, c.hidden, n_experts, n_layers=2, act="gelu")
        # 融合方式对比变体: 参数只在对应模式下创建, 旧模式的 state_dict 键集合保持不变
        mode = getattr(c, "expert_ablation", "none")
        self.variant_mode = mode if mode in VARIANT_FUSION_MODES else None
        if self.variant_mode == "gate_fusion":
            in_dim = n_experts * c.d * 2 + c.d_env + c.d_time     # [μ_m]×M + [log R_m]×M + c + τ
            self.gate_dyn = MLP(in_dim, c.hidden, n_experts, n_layers=2, act="gelu")
        elif self.variant_mode == "attn_fusion":
            # 缩放点积注意力: query 由 [c, τ] 得到, key 由 [μ_m, log R_m] 得到。
            # key 投影三个专家共用: 权重完全由内容决定, 不带专家身份偏置。
            self.d_k = c.d
            self.q_proj = nn.Linear(c.d_env + c.d_time, self.d_k)
            self.k_proj = nn.Linear(2 * c.d, self.d_k)

    def _fuse_variant(self, mus, Rs, c_tgt, tau):
        """三种对比融合的公共计算。

        mus:   (M, L, NU, d)   L = P 或 P*B (批量版), 单时刻版为 1
        Rs:    (M, L, NU, d)
        c_tgt: (NU, d_env)     目标站环境上下文 c
        tau:   (L, d_time)     时间编码 τ
        returns z_rec (L,NU,d), R_rec (L,NU,d), w (L,NU,M)
          precision_fusion: w 为逐潜在维度的有效权重对 d 取平均
          gate/attn_fusion:  w 即专家权重 g_m
        """
        c = self.cfg
        M, L, NU, d = mus.shape
        if c_tgt is None or tau is None:
            raise ValueError(f"expert_ablation={self.variant_mode} 需要 c_tgt 与 tau")
        if self.variant_mode == "precision_fusion":
            # 高斯乘积融合: 逐潜在维度按方差倒数加权
            prec = 1.0 / Rs.clamp_min(c.eps)                 # (M,L,NU,d)
            psum = prec.sum(dim=0, keepdim=True)
            w_dim = prec / psum
            z_rec = (w_dim * mus).sum(dim=0)                 # 权重用裁剪前的 R, 保证和为 1
            R_rec = torch.clamp(1.0 / psum.squeeze(0), min=c.R_min, max=c.R_max)
            w = w_dim.mean(dim=-1).permute(1, 2, 0)          # (L,NU,M)
        else:
            log_R = torch.log(Rs.clamp_min(c.R_min))         # (M,L,NU,d)
            c_e = c_tgt.unsqueeze(0).expand(L, -1, -1)       # (L,NU,d_env)
            tau_e = tau.unsqueeze(1).expand(-1, NU, -1)      # (L,NU,d_time)
            if self.variant_mode == "gate_fusion":
                feats = [mus[m] for m in range(M)] + [log_R[m] for m in range(M)]
                logits = self.gate_dyn(torch.cat(feats + [c_e, tau_e], dim=-1))   # (L,NU,M)
            else:
                q = self.q_proj(torch.cat([c_e, tau_e], dim=-1))                 # (L,NU,d_k)
                keys = torch.stack([self.k_proj(torch.cat([mus[m], log_R[m]], dim=-1))
                                    for m in range(M)], dim=-2)                   # (L,NU,M,d_k)
                logits = (q.unsqueeze(-2) * keys).sum(dim=-1) / math.sqrt(self.d_k)
            w = torch.softmax(logits, dim=-1)                                    # (L,NU,M)
            g_e = w.permute(2, 0, 1).unsqueeze(-1)                               # (M,L,NU,1)
            z_rec = (g_e * mus).sum(dim=0)
            R_rec = torch.clamp((g_e * Rs).sum(dim=0), min=c.R_min, max=c.R_max)
        return z_rec, R_rec, w

    def forward(self, mus, Rs, gate_input, active_idx=None, use_disagreement=True,
                c_tgt=None, tau=None):
        """单时刻版。
        mus:        (n_experts, NU, d)   各专家均值
        Rs:         (n_experts, NU, d)   各专家方差
        gate_input: (NU, gate_in_dim)    静态门控输入 [e_svi, e_rs]
        active_idx: 可选, 专家消融时只保留这些专家
        use_disagreement: False = no_disagreement 消融 (融合方差不含分歧项)
        returns z_rec (NU,d), R_rec (NU,d), pi (NU,n_experts)
        """
        c = self.cfg
        e = c.eps

        if self.variant_mode is not None and active_idx is not None:
            raise ValueError(f"expert_ablation={self.variant_mode} 不支持专家级消融 (active_idx)")
        if active_idx is not None:
            mus = mus[active_idx]
            Rs = Rs[active_idx]

        mode = getattr(c, "expert_ablation", "none")
        # mean_fusion 及 mean_no_* 都走简单平均 (主模型消融: 固定mean, 只变专家数)
        if mode in ("mean_fusion", "mean_no_dist", "mean_no_svi", "mean_no_rs"):
            # 消融对照: 简单平均 (不用门控), 方差取均值 (不含分歧)
            z_rec = mus.mean(dim=0)
            R_rec = torch.clamp(Rs.mean(dim=0), min=c.R_min, max=c.R_max)
            pi = torch.full((mus.size(1), mus.size(0)), 1.0 / mus.size(0),
                            device=mus.device, dtype=mus.dtype)
            return z_rec, R_rec, pi

        if self.variant_mode is not None:
            tau_b = tau.unsqueeze(0) if tau is not None else None    # (1,d_time)
            z_rec, R_rec, w = self._fuse_variant(mus.unsqueeze(1), Rs.unsqueeze(1),
                                                 c_tgt, tau_b)
            return z_rec.squeeze(0), R_rec.squeeze(0), w.squeeze(0)

        # 门控分数 (静态) + 温度软化
        s = self.gate(gate_input)                          # (NU, n_experts)
        if active_idx is not None:
            s = s[..., active_idx]
        pi = torch.softmax(s / self.temperature, dim=-1)   # (NU, n_experts)

        # 矩匹配均值: μ = Σ π^m μ^m
        pi_e = pi.permute(1, 0).unsqueeze(-1)              # (n_experts, NU, 1)
        z_rec = (pi_e * mus).sum(dim=0)                    # (NU, d)

        # 矩匹配方差: R = Σ π^m ( R^m + (μ^m − μ)² )
        if mode == "no_disagreement" or not use_disagreement:
            disp = torch.zeros_like(z_rec)                 # 去掉分歧项
        else:
            disp = (mus - z_rec.unsqueeze(0)).pow(2)       # (n_experts, NU, d) 专家分歧
        R_rec = (pi_e * (Rs + disp)).sum(dim=0)            # (NU, d)
        R_rec = torch.clamp(R_rec, min=c.R_min, max=c.R_max)
        return z_rec, R_rec, pi

    def forward_all(self, mus, Rs, gate_input, active_idx=None, c_tgt=None, tau=None):
        """批量版: P 个时刻一起融合。
        mus:        (n_experts, P, NU, d)
        Rs:         (n_experts, P, NU, d)
        gate_input: (NU, gate_in_dim)    静态门控输入 (不随时刻变, expand 到 P)
        c_tgt:      (NU, d_env)          目标站环境上下文 (仅 VARIANT_FUSION_MODES 使用)
        tau:        (P, d_time)          时间编码 (仅 VARIANT_FUSION_MODES 使用)
        returns z_rec (P,NU,d), R_rec (P,NU,d), pi (P,NU,n_experts)
        """
        c = self.cfg
        e = c.eps

        if self.variant_mode is not None and active_idx is not None:
            raise ValueError(f"expert_ablation={self.variant_mode} 不支持专家级消融 (active_idx)")
        if active_idx is not None:
            mus = mus[active_idx]
            Rs = Rs[active_idx]

        mode = getattr(c, "expert_ablation", "none")
        P = mus.size(1)
        NU = mus.size(2)

        if mode in ("mean_fusion", "mean_no_dist", "mean_no_svi", "mean_no_rs"):
            z_rec = mus.mean(dim=0)
            R_rec = torch.clamp(Rs.mean(dim=0), min=c.R_min, max=c.R_max)
            pi = torch.full((P, NU, mus.size(0)), 1.0 / mus.size(0),
                            device=mus.device, dtype=mus.dtype)
            return z_rec, R_rec, pi

        if self.variant_mode is not None:
            return self._fuse_variant(mus, Rs, c_tgt, tau)

        # 静态门控: (NU, n_experts) → expand (P, NU, n_experts)
        s = self.gate(gate_input)                          # (NU, n_experts)
        if active_idx is not None:
            s = s[..., active_idx]
        s = s.unsqueeze(0).expand(P, -1, -1)               # (P, NU, n_experts)
        pi = torch.softmax(s / self.temperature, dim=-1)   # (P, NU, n_experts)

        # 矩匹配: pi (P,NU,n_e) → (n_e,P,NU,1) 与 mus (n_e,P,NU,d) 对齐
        pi_e = pi.permute(2, 0, 1).unsqueeze(-1)           # (n_experts, P, NU, 1)
        z_rec = (pi_e * mus).sum(dim=0)                    # (P, NU, d)

        if mode == "no_disagreement":
            disp = torch.zeros_like(z_rec)
        else:
            disp = (mus - z_rec.unsqueeze(0)).pow(2)       # (n_experts, P, NU, d)
        R_rec = (pi_e * (Rs + disp)).sum(dim=0)            # (P, NU, d)
        R_rec = torch.clamp(R_rec, min=c.R_min, max=c.R_max)
        return z_rec, R_rec, pi
