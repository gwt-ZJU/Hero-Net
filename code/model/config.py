# -*- coding: utf-8 -*-
"""模型配置。对应 v2 文档各处维度与超参。"""
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    # ---- 潜在空间维度 ----
    d: int = 64                  # 统一潜在负荷状态维度 (h^obs, z^rec, s 同维)
    d_s: int = 32                # 街景嵌入维度
    d_r: int = 64                # 遥感嵌入维度
    d_env: int = 32              # 环境上下文嵌入维度 (由 [e_svi, e_rs] 派生, 全城每个站可得)
    d_time: int = 16             # 时间编码维度 (输入)
    hidden: int = 128            # MLP 默认隐层宽度

    # ---- 序列长度 ----
    P: int = 168                 # 历史窗口长度 (小时)
    F: int = 24                  # 未来预测窗口长度

    # ---- 图专家 ----
    n_experts: int = 3
    M: int = 32                  # Top-M 邻居数 (全配对 attention 后取 topk)
    svi_classes: int = 19        # 街景语义类别数

    # ---- 方差 / 不确定性下界上界 ----
    eps: float = 1e-6
    sigma_min: float = 0.1       # DIST 时间条件化距离尺度下界 (log1p(km)尺度, codex审查: 1e-3过小会下溢)
    edge_k_min: float = 1e-2     # 边权温度 k_r 下界 (防softmax过平滑)
    R_min: float = 1e-3          # 重建方差下界
    R_max: float = 1e3           # 重建方差上界 (clip)
    R_obs: float = 1e-2          # 观测站点测量方差 (小常数)
    sigma_min2: float = 1e-3     # 负荷空间方差下界 (σ²_min) —— 用于 hidden_to_load_var/η, 不动
    sigma_dec2: float = 1e-3     # 解码器噪声方差
    # 预测头 σ 独立下界 (防 source 分支 σ 贴地塌缩)。σ_min≈0.08 (≈误差尺度0.20的40%)。
    # 与 sigma_min2 分离: 避免全局抬高下界污染 hidden_to_load_var 与 η。
    pred_sigma_min2: float = 6.4e-3   # softplus(logvar)+此值, 0.08²≈6.4e-3

    # ---- 融合分歧膨胀系数 (softplus 参数化保证非负) ----
    # 用 raw 值初始化, softplus(raw) 即实际系数

    # ---- 可靠性门 (UM-GRU) ----
    # gamma 用 softplus(raw_gamma) 参数化, raw_gamma 给一个让 1/(1+gamma*v) 合理的初值

    # ---- 输入原始特征维度 (模拟时给定) ----
    # Enc_x^raw 输出维度
    enc_x_raw_dim: int = 32

    # ---- 是否使用 attention 池化 (否则取末状态) ----
    use_attn_pool: bool = True

    # ---- 时序单元开关 (消融) ----
    # "um_gru": 创新点2 不确定性调制 GRU (UMGRUCell, 2层先验 + 乘性可靠性门 q)
    # "gru":    普通 GRU (PlainGRUCell, 单层, 不用 v_rec/q/eta) —— 消融对照
    temporal: str = "um_gru"

    # ---- 专家级消融开关 ----
    # "none": 完整三专家 + precision fusion + disagreement inflation
    # "no_innovation1": 不用三专家概率重建, 改用距离Top-M源站隐状态均值重建
    # "no_dist" / "no_svi" / "no_rs": 删除对应专家, 其余专家仍做precision fusion
    # "mean_fusion": 三专家简单平均, 不用precision router
    # "no_disagreement": 保留precision fusion, 去掉专家分歧膨胀 U_dis
    # 融合方式对比 (审稿人补充实验), 只改专家融合, 不支持专家级消融:
    # "precision_fusion": 按方差倒数加权 (高斯乘积融合), 无可学习参数
    # "gate_fusion":     小型 MLP 输入 [μ_m, log R_m, c, τ] → softmax 专家权重
    # "attn_fusion":     [c, τ] 为 query, [μ_m, log R_m] 为 key 的缩放点积注意力
    expert_ablation: str = "none"

    # ---- 设备 ----
    device: str = "cuda"
