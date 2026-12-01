# -*- coding: utf-8 -*-
"""创新点2: 不确定性调制门控循环单元 UM-GRU。
对应 v2 文档 §11 / §12。

先验 GRU (只看 s_{t-1}, c, tau) + 测量修正 (当前空间重建 z 经可靠性门 q 注入)。
乘性上界可靠性门: q = σ(a^q) ⊙ η,  η = 1 / (1 + softplus(γ) · v^rec) ∈ (0,1]
后验: s = (1-q) ⊙ s^- + q ⊙ ŝ
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP


class UMGRUCell(nn.Module):
    """单步 UM-GRU。在 model.py 里按 t=1..P 滚动调用。"""

    def __init__(self, cfg, no_eta=False):
        super().__init__()
        self.cfg = cfg
        self.no_eta = no_eta   # True = 消融: 去掉 η/q 不确定性调制, q 退化为可学习常数
        c = cfg
        # 先验 GRU: 2 层堆叠. 输入 [c_env, tau], 隐状态 s.
        self.prior_gru_l1 = nn.GRUCell(c.d_env + c.d_time, c.d)   # 第1层
        self.prior_gru_l2 = nn.GRUCell(c.d, c.d)                  # 第2层
        # 可靠性门自适应项 a^q = MLP_q([z̃, s_prev, c_env, tau, log1p(v)])
        # v_prop: 把重建不确定性 v_seq 接进门控 (修复死变量: 重建准→v小→门控感知)
        self.mlp_q = MLP(c.d + c.d + c.d_env + c.d_time + 1, c.hidden, c.d,
                         n_layers=2, act="gelu")
        # 测量候选 ŝ = tanh(W_z z̃ + U_z s^- + b)
        self.Wz = nn.Linear(c.d, c.d)
        self.Uz = nn.Linear(c.d, c.d, bias=False)
        # gamma (有界参数化: γ=5·σ(raw), 初值≈0.1 避免早期把 target 重建不确定性过强压进 η)
        self.raw_gamma = nn.Parameter(torch.tensor(-2.252))   # 5·σ(-2.252)≈0.10
        # 方案1 (codex): 相对可信度门 —— 替代 η 的绝对方差上界。
        # 比较"重建z vs 先验s_prior"的一致性/冲突, 而非用 v 绝对值关门。
        # 核心: VS站先验无信息时, 即使v大, 只要重建与先验有差异(重建带了先验没有的信息), 门仍开。
        self.W_cmp_z = nn.Linear(c.d, c.d, bias=False)    # 重建投影到可比较空间
        self.W_cmp_p = nn.Linear(c.d, c.d, bias=False)    # 先验投影
        self.mlp_gate = MLP(c.d * 4 + c.d_env + c.d_time, c.hidden, c.d,
                            n_layers=2, act="gelu")  # 相对门MLP: [z_proj,p_proj,innov,|innov|,c,tau]=4d+d_env+d_time
        # no_eta 消融: 可学习常数门 q0 (代替自适应 η·σ(a_q)), 隔离"不确定性调制"贡献
        if no_eta:
            self.q0_raw = nn.Parameter(torch.tensor(0.0))   # σ(0)=0.5 初值

    def init_hidden(self, n, device):
        """2 层 GRU 各需一个隐状态. 返回 (h1, h2)."""
        import torch as _t
        return (_t.zeros(n, self.cfg.d, device=device),
                _t.zeros(n, self.cfg.d, device=device))

    @staticmethod
    def _broadcast_tau(tau_t, n):
        """tau_t 支持 (d_time,) 或 (n, d_time) 两种维度, 统一广播到 (n, d_time)。"""
        if tau_t.dim() == 1:
            return tau_t.unsqueeze(0).expand(n, -1)
        return tau_t   # 已是 (n, d_time)

    def forward(self, z_t, v_rec_t, c_static, tau_t, s_prev):
        """
        z_t:      (N, d)    当前统一空间重建 z̃
        v_rec_t:  (N,)      标量负荷空间重建方差 (越大越不可靠)
        c_static: (N, d_env)      环境上下文 c_env
        tau_t:    (d_time,) 或 (N, d_time)  时间编码
        s_prev:   tuple(h1, h2) 2层GRU隐状态 (后验时 h2 也作为状态对外)
        returns: s (N,d) 后验状态(=h2_post), q (N,d), eta (N,), new_hidden (h1_new, h2_post)
        """
        c = self.cfg
        n = c_static.size(0)
        h1_prev, h2_prev = s_prev
        tau_b = self._broadcast_tau(tau_t, n)                # (N, d_time)
        # 1) 先验状态: 2层堆叠, 只看 [c, tau], 不含当前空间重建
        prior_in = torch.cat([c_static, tau_b], dim=-1)
        h1_new = self.prior_gru_l1(prior_in, h1_prev)              # 第1层 (N,d)
        s_prior = self.prior_gru_l2(h1_new, h2_prev)              # 第2层 (N,d) = 先验

        # 2) 方案1 (codex): 相对可信度门 —— 替代 η=1/(1+γv) 的绝对方差上界。
        # 核心矛盾: η 让 v 大时 q→0 (抛弃重建), 但 VS 站先验无信息, 此时重建即使差也比先验好。
        # 改: 用"重建z 与 先验s_prior 的创新(innovation)"判断门, 不再用 v 绝对值关门。
        #     重建与先验差异大 = 重建带了先验没有的信息 → 门开(信重建);
        #     差异小 = 重建没新信息 → 门关(信先验)。
        z_proj = self.W_cmp_z(z_t)                    # (N,d) 重建投影
        p_proj = self.W_cmp_p(s_prior)                # (N,d) 先验投影
        innov = z_proj - p_proj                       # (N,d) 创新(重建相对先验的偏移)
        # 相对门 MLP: 输入 [重建, 先验, 创新, |创新|, 环境, 时间]
        gate_in = torch.cat([z_proj, p_proj, innov, innov.abs(), c_static, tau_b], dim=-1)
        a_rel = self.mlp_gate(gate_in)                # (N,d) 相对门 logits
        # 兼容返回: eta 取相对门均值(原 η 标量语义已由相对门取代)
        eta = torch.sigmoid(a_rel).mean(dim=-1)       # (N,) 诊断用

        # 3) 可靠性门 q
        if self.no_eta:
            # 消融: q 退化为可学习常数 q0 (不依赖 z/v/s), 隔离 η/q 不确定性调制的贡献
            q = torch.sigmoid(self.q0_raw).expand(n, self.cfg.d)
        else:
            # 重建不确定性 v 进门控: log1p(v) 标准化, 让门控感知"重建多不可靠"
            v_in = torch.log1p(v_rec_t.clamp_min(0.0)).unsqueeze(-1)   # (N, 1)
            a_q = self.mlp_q(torch.cat([z_t, h2_prev, c_static, tau_b, v_in], dim=-1))  # (N, d)
            # q = σ(自适应项) · σ(相对门): 自适应项×相对门, 不再用 η 上界钳死
            q = torch.sigmoid(a_q) * torch.sigmoid(a_rel)              # (N, d), 两门乘性融合

        # 4) 测量候选
        s_hat = torch.tanh(self.Wz(z_t) + self.Uz(s_prior))         # (N, d)

        # 5) 后验: 可靠性加权混合 (作用于第2层状态 h2; 第1层 h1 不被测量修正, 保持纯先验演化)
        s = (1.0 - q) * s_prior + q * s_hat                         # (N, d) 后验
        new_hidden = (h1_new, s)                                   # 下一时刻: h1=先验演化, h2=后验
        return s, q, eta, new_hidden


class PlainGRUCell(nn.Module):
    """普通 GRU 单元 —— UM-GRU 消融对照 (temporal="gru")。

    与 UMGRUCell 接口尽量对齐, 但:
      - 单层 (UMGRUCell 为 2 层堆叠);
      - 输入 cat([z_t, c_env, tau]) 经 nn.GRUCell 直接演化;
      - 不用重建方差 v_rec, 不算可靠性门 q / 上界因子 eta。
    forward 返回 (s, new_hidden); 其中 new_hidden 是单层状态 (非 tuple)。
    Q(可靠性门) 由 model.py 调用方填占位零, 不影响预测头。
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg
        self.gru = nn.GRUCell(c.d + c.d_env + c.d_time, c.d)

    def init_hidden(self, n, device):
        import torch as _t
        return _t.zeros(n, self.cfg.d, device=device)

    @staticmethod
    def _broadcast_tau(tau_t, n):
        if tau_t.dim() == 1:
            return tau_t.unsqueeze(0).expand(n, -1)
        return tau_t

    def forward(self, z_t, c_static, tau_t, h_prev):
        """
        z_t:      (N, d)    当前统一空间重建 z̃
        c_static: (N, d_env)      环境上下文 c_env
        tau_t:    (d_time,) 或 (N, d_time)
        h_prev:   (N, d)   单层隐状态
        returns: s (N,d) = h_new, new_hidden (N,d)
        """
        n = c_static.size(0)
        tau_b = self._broadcast_tau(tau_t, n)             # (N, d_time)
        gru_in = torch.cat([z_t, c_static, tau_b], dim=-1)
        s = self.gru(gru_in, h_prev)                       # (N, d)
        return s, s


class AttentionPool(nn.Module):
    """对状态序列 S_{1:P} 做注意力池化得 g。对应 §16。"""

    def __init__(self, d, hidden):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, S):
        # S: (N, P, d) -> g: (N, d)
        w = self.score(S).squeeze(-1)                # (N, P)
        w = torch.softmax(w, dim=-1)
        return (w.unsqueeze(-1) * S).sum(dim=1)      # (N, d)
