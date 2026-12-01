# -*- coding: utf-8 -*-
"""创新点1 (方案①重写): 2 个图特征专家 SVI / RS, 共享地理距离边权。

设计要点 (对齐 MoGERNN MoGE "同图多聚合器" 思想, 修复原全局检索+router坍缩):
  - 地理距离 D 不再是"专家", 而是所有专家【共享的边权】W(i,j)。
  - 每个专家的区别只在【节点特征视角】: SVI 用街景, RS 用遥感。
  - 时间 τ 通过 FiLM (γ⊙u+β) 调制节点特征, 并通过 σ_t 调制地理边权带宽。
  - 每个专家输出概率高斯 (μ^m, R^m)。
  - 在 NU×NO 二部图上聚合 (target 天然不在 source 集, 等价于屏蔽 target 作为消息源)。

数学:
  σ_t        = softplus(MLP_σ(τ)) + σ_min                 # 时间条件化距离尺度
  d_eff(i,j) = log1p( D(i,j) / 1000 )                     # 米 → log1p(km)
  a(i,j)     = exp( −d_eff(i,j)² / (2σ_t² + ε) )          # 高斯核
  W(i,j)     = a(i,j) / Σ_k a(i,k)                        # 行归一化 (先算后归一, target不在源集)

  u_j^m      = γ_m(τ) ⊙ Enc_m(feat_j) + β_m(τ)            # FiLM 时间调制节点特征
  g_i^m      = Σ_j W(i,j) · u_j^m                          # 图聚合 (共享边权)
  μ^m, R^m   = Head_m( [g_i^m, c_i, τ] )
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, TimeCondScale


# ---------------------------------------------------------------------- #
# 共享地理边权 (DIST 的角色: 不再是专家, 而是图结构)
# ---------------------------------------------------------------------- #
class GeoEdgeWeight(nn.Module):
    """时间条件化的地理距离高斯核边权, 所有图专家共享。

    输出 W: (..., NU, NO), 行归一化 (每个 target 对所有 source 的权重和=1)。
    在 NU×NO 二部图上, target 不在 source 集, 天然屏蔽 target 作为消息源。
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg
        # σ_t = softplus(MLP(tau)) + σ_min, 时间条件化距离尺度
        self.sigma_head = MLP(c.d_time, c.hidden, 1, n_layers=2, act="gelu")

    def forward(self, dist, tau):
        """
        dist: (..., NU, NO) 米制距离 (target->source)
        tau:  (..., d_time) 或 (..., P, d_time) 时间编码
        returns W: (..., NU, NO) 行归一化边权; sigma_t: (...,) 诊断用
        """
        c = self.cfg
        # sigma_t 形状对齐到 dist 的前导维度 (除最后两维 NU,NO 外)
        # tau: (..., d_time) → sigma (..., 1) → 广播
        tau_leading = tau.shape[:-1]                       # () / (P,) / (P,B) 等
        sigma_t = F.softplus(self.sigma_head(tau)) + c.sigma_min   # (..., 1)
        # 把 sigma_t 广播到 dist 的 (..., NU, NO) 形状
        # sigma_t 当前 (..., 1), 需扩到 (..., 1, 1) 才能 broadcast 到 (..., NU, NO)
        sigma_t_b = sigma_t.unsqueeze(-1)                  # (..., 1, 1)
        dist_eff = torch.log1p(dist / 1000.0)              # 米 → log1p(km)
        a = torch.exp(-dist_eff.pow(2) / (2.0 * sigma_t_b.pow(2) + c.eps))  # (..., NU, NO)
        W = a / (a.sum(dim=-1, keepdim=True) + c.eps)      # 行归一化 (沿 source 维)
        return W, sigma_t.squeeze(-1)


# ---------------------------------------------------------------------- #
# 图特征专家基类 (SVI / RS 共用)
# ---------------------------------------------------------------------- #
class GraphExpert(nn.Module):
    """图特征专家: 节点特征 → (可选FiLM) → 共享边权聚合 → 概率高斯 (μ, R)。

    与原 AttentionExpert 的区别:
      - 不再自己算 query-key attention 检索邻居 (那是全局检索, 无空间图);
      - 改用外部传入的【共享地理边权 W】聚合, 保证三专家同图;
      - 静态专家(SVI/RS)时间 τ 通过 FiLM 调制节点特征。

    payload 模式:
      - 静态专家 (SVI/RS): payload_is_encoded=False, 传入原始特征 feat_src, 内部 enc 投影+FiLM
      - 历史专家 (DIST):   payload_is_encoded=True,  传入已编码的历史 h (d维, 动态), 跳过 enc/FiLM
    """

    def __init__(self, cfg, feat_dim, name, payload_is_encoded=False):
        super().__init__()
        self.cfg = cfg
        self.feat_dim = feat_dim
        self.name = name
        self.payload_is_encoded = payload_is_encoded   # True=DIST(历史已编码), False=SVI/RS(静态)
        c = cfg
        if not payload_is_encoded:
            # 静态专家: 节点特征编码 feat_dim → d + FiLM 时间调制
            self.enc = MLP(feat_dim, c.hidden, c.d, n_layers=2, act="gelu")
            self.film = TimeCondScale(c.d_time, c.d, c.hidden)
        # 消息函数: 把聚合后的 g 与 target 上下文拼接 → raw 维度
        # 输入 [g(d), c_tgt(d_env), τ(d_time)]
        self.phi = MLP(c.d + c.d_env + c.d_time, c.hidden,
                       c.enc_x_raw_dim, n_layers=2, act="gelu")
        # 概率头: μ, R (R 用 softplus 保证非负)
        self.head_mu = MLP(c.enc_x_raw_dim, c.hidden, c.d, n_layers=2, act="gelu")
        self.head_R = MLP(c.enc_x_raw_dim, c.hidden, c.d, n_layers=2, act="gelu")

    def _to_mu_R(self, h):
        """h: (..., enc_x_raw_dim) → μ (...,d), R (...,d)."""
        mu = self.head_mu(h)
        R = F.softplus(self.head_R(h)) + self.cfg.R_min
        return mu, R

    def forward(self, feat_tgt, feat_src, W, c_tgt, c_src, tau):
        """单时刻版 (便于诊断)。
        feat_src: (NO, *) source payload
                  - 静态专家: (NO, feat_dim) 原始静态特征, 内部 enc+FiLM
                  - DIST专家: (NO, d) 已编码历史, 直接用 (payload_is_encoded=True)
        feat_tgt: (NU, *)  target 静态特征 (静态专家用, DIST不用)
        W:        (NU, NO) 共享地理边权 (已行归一化)
        c_tgt:    (NU, d_env); c_src: (NO, d_env)
        tau:      (d_time,)
        returns μ (NU,d), R (NU,d)
        """
        c = self.cfg
        tau_t = tau.view(-1)                               # (d_time,)
        if self.payload_is_encoded:
            # DIST专家: payload 已是历史编码 h (NO, d), 直接用
            u_src = feat_src                               # (NO, d)
        else:
            # 静态专家: enc + FiLM
            u_src = self.enc(feat_src)                     # (NO, d)
            u_src = self.film(u_src, tau_t)                # (NO, d) γ⊙u+β
        # 图聚合: g_i = Σ_j W(i,j) · u_j
        g = W @ u_src                                      # (NU, d)
        # 拼接 target 上下文 + 时间 → 概率头
        tau_b = tau_t.unsqueeze(0).expand(g.size(0), -1)   # (NU, d_time)
        h = self.phi(torch.cat([g, c_tgt, tau_b], dim=-1)) # (NU, enc_raw)
        return self._to_mu_R(h)

    def forward_all(self, feat_tgt, feat_src, W_all, c_tgt, c_src, tau_all):
        """批量版: 一次处理 P 个时刻。
        feat_src: (NO, *) 或 (P, NO, d)
                  - 静态专家: (NO, feat_dim) 原始静态 [无P维, expand]
                  - DIST专家: (P, NO, d) 已编码历史 [有P维, 每时刻不同]
        W_all:    (P, NU, NO)    每时刻的共享边权
        c_tgt:    (NU, d_env); c_src: (NO, d_env)
        tau_all:  (P, d_time)
        returns μ (P,NU,d), R (P,NU,d)
        """
        c = self.cfg
        P = tau_all.size(0)
        NU = c_tgt.size(0)
        NO = c_src.size(0)

        if self.payload_is_encoded:
            # DIST专家: feat_src 已是 (P, NO, d), 直接用
            u_src = feat_src                               # (P, NO, d)
        else:
            # 静态专家: enc(静态特征) 算一次, 再每时刻 FiLM
            u_src_base = self.enc(feat_src)                # (NO, d)
            u_src = u_src_base.unsqueeze(0).expand(P, -1, -1)  # (P, NO, d)
            tau_exp = tau_all.unsqueeze(1).expand(-1, NO, -1)  # (P, NO, d_time)
            u_src = self.film(u_src, tau_exp)              # (P, NO, d) γ⊙u+β
        # 图聚合: g = W_all @ u_src,  (P,NU,NO) @ (P,NO,d) → (P,NU,d)
        g = torch.matmul(W_all, u_src)                     # (P, NU, d)
        # 概率头: 拼 [g, c_tgt, τ]
        c_t = c_tgt.unsqueeze(0).expand(P, -1, -1)         # (P, NU, d_env)
        tau_b = tau_all.unsqueeze(1).expand(-1, NU, -1)    # (P, NU, d_time)
        h = self.phi(torch.cat([g, c_t, tau_b], dim=-1))   # (P, NU, enc_raw)
        return self._to_mu_R(h)                            # (P,NU,d), (P,NU,d)


# ---------------------------------------------------------------------- #
# 三个图专家 (payload 不同: DIST=历史, SVI=街景, RS=遥感)
# ---------------------------------------------------------------------- #
class DistExpert(GraphExpert):
    """DIST专家: payload = 历史编码 h (动态, source有target无)。payload_is_encoded=True."""
    def __init__(self, cfg):
        super().__init__(cfg, feat_dim=cfg.d, name="dist", payload_is_encoded=True)


class SviExpert(GraphExpert):
    """SVI专家: payload = 街景特征 e_svi (静态)。"""
    def __init__(self, cfg):
        super().__init__(cfg, feat_dim=cfg.d_s, name="svi")


class RsExpert(GraphExpert):
    """RS专家: payload = 遥感特征 e_rs (静态)。"""
    def __init__(self, cfg):
        super().__init__(cfg, feat_dim=cfg.d_r, name="rs")
