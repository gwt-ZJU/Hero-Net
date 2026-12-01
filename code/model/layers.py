# -*- coding: utf-8 -*-
"""通用层: MLP, FiLM 时间条件调节, 共享投影 Proj, 共享解码器 Decoder。
对应 v2 文档 §3.1 / §4.2.1 / §4.3.1 / §5。"""
import torch
import torch.nn as nn


class MLP(nn.Module):
    """标准前馈: Linear - Act - (Dropout) - Linear - Act ... - Linear(out_act)."""

    def __init__(self, in_dim, hidden, out_dim, n_layers=2,
                 act="gelu", out_act=None, dropout=0.0):
        super().__init__()
        act_fn = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh,
                  "none": nn.Identity}[act]
        out_act_fn = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh,
                      "none": nn.Identity}[out_act or "none"]
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            is_last = (i == len(dims) - 2)
            layers.append((out_act_fn if is_last else act_fn)())
            if dropout > 0 and not is_last:
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TimeCondScale(nn.Module):
    """FiLM: 由 τ 生成 (γ, β), 调制特征 e -> γ ⊙ e + β。对应 §4.3.1 / §4.4.1。"""

    def __init__(self, d_time, feat_dim, hidden):
        super().__init__()
        self.mlp = MLP(d_time, hidden, 2 * feat_dim, n_layers=2, act="gelu")
        # γ 初始化为 1 (经 softplus+log 近似), β 初始化为 0
        nn.init.zeros_(self.mlp.net[-2].weight)
        nn.init.zeros_(self.mlp.net[-2].bias)

    def forward(self, e, tau):
        # e: (..., feat_dim), tau: (..., d_time)
        gb = self.mlp(tau)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(gamma)   # 围绕 1 波动, 稳定
        return gamma * e + beta


class SharedProj(nn.Module):
    """共享投影头 Proj: 把原始表征投到统一潜在负荷空间 R^d。
    观测编码 Enc_x 与各专家聚合输出共用, 保证 h^obs 与 z^rec 同空间 (§5.2)。"""

    def __init__(self, raw_dim, d, hidden):
        super().__init__()
        self.proj = MLP(raw_dim, hidden, d, n_layers=2, act="gelu")
        self.norm = nn.LayerNorm(d)

    def forward(self, raw):
        return self.norm(self.proj(raw))


class Decoder(nn.Module):
    """共享负荷解码器 D_x: R^d -> 标量负荷均值。
    采用线性 (低维瓶颈) 抑制 latent null space 漂移 (§5 备注 / 复审 d)。"""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)

    def forward(self, z):
        return self.lin(z).squeeze(-1)   # (...,) 标量负荷


def softplus_param(raw_init):
    """返回一个可学习 raw 标量, softplus(raw) 为实际正值参数。"""
    # 用 nn.Parameter 包装
    return None
