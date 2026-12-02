import torch
import torch.nn as nn
import torch.nn.functional as F


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


# ---------------- UFEM 核心模块 ----------------
class HighFrequencyEnhancer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.extractor = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
        )

    def forward(self, x):
        hf = torch.tanh(self.extractor(x))
        return x * (1 + hf)


class SmallObjectEnhancer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, max(dim // 2, 8), kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(dim // 2, 8), dim, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        mask = torch.tanh(self.net(x))
        return x * (1 + mask)


class MultiScaleContextExtractor(nn.Module):
    """
    三分支多尺度上下文提取器
    专为小目标检测优化，平衡感受野和计算效率
    """

    def __init__(self, dim):
        super().__init__()
        self.branches = nn.ModuleList([
            # 分支1: 标准3x3卷积 - 基础局部特征
            Conv(dim, dim, 3, 1, d=1),
            # 分支2: 适度扩张卷积 - 捕捉邻近上下文
            Conv(dim, dim, 3, 1, d=2),
            # 分支3: 分离卷积 - 各向异性特征提取 (修正了padding)
            nn.Sequential(
                Conv(dim, dim, (1, 3)),  # 水平卷积
                Conv(dim, dim, (3, 1))   # 垂直卷积
            )
        ])

        # 轻量级融合机制
        self.fuse = Conv(3 * dim, dim, 1)

        # 简化注意力机制
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, 3, 1),  # 为3个分支生成权重
            nn.Sigmoid()  # 使用Sigmoid而不是Softmax，更稳定
        )

    def forward(self, x):
        branch_outputs = [branch(x) for branch in self.branches]

        # 拼接并融合特征
        concated = torch.cat(branch_outputs, dim=1)
        fused = self.fuse(concated)

        # 生成各分支权重
        weights = self.attention(fused)  # [B, 3, 1, 1]
        weights = weights.chunk(3, dim=1)  # 拆分成3个权重张量

        # 加权融合
        out = torch.zeros_like(branch_outputs[0])
        for i, weight in enumerate(weights):
            out += branch_outputs[i] * weight

        return out


class PositionAwareModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, dim, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gamma * self.pos


class UFEM(nn.Module):
    """
    Unified Feature Enhancement Module with Discrepancy-Guided Fusion
    (V3: Incorporates signed difference and uses independent sigmoid gating)
    """

    def __init__(self, dim, small_object_enhance=True):
        super().__init__()
        self.detail_conv = Conv(dim, dim, 3)
        self.hf_enhancer = HighFrequencyEnhancer(dim)
        self.context_extractor = MultiScaleContextExtractor(dim)

        # 差分处理器
        self.diff_processor = nn.Sequential(
            Conv(dim * 2, dim, 3),  # 输入通道为 2*dim
            Conv(dim, dim, 1)
        )

        self.small_enhancer = SmallObjectEnhancer(dim) if small_object_enhance else nn.Identity()
        self.pos_aware = PositionAwareModule(dim)

        # 门控生成器
        self.gate_generator = nn.Sequential(
            nn.Conv2d(dim, 2 * dim, 1),  # 输出通道变为 2*dim，为两个分支独立生成门控
            nn.Sigmoid()
        )

        self.fuse = Conv(dim, dim, 1)
        self.res_scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        res = x

        raw_detail = self.detail_conv(x)
        context = self.context_extractor(x)
        detail = self.hf_enhancer(raw_detail)

        # 计算两种差分特征
        diff_signed = raw_detail - context
        diff_abs = torch.abs(diff_signed)

        # 拼接两种差分特征，提供更完备的信息
        discrepancy_info = torch.cat([diff_signed, diff_abs], dim=1)

        # 提炼差分特征
        processed_diff = self.diff_processor(discrepancy_info)

        # 直接用提炼后的差分特征生成独立的融合门控
        gates = self.gate_generator(processed_diff)
        gate_detail, gate_context = gates.chunk(2, dim=1)  # 将通道拆分为两个独立的门

        # 对细节分支进行最终的专项增强
        detail = self.small_enhancer(detail)
        detail = self.pos_aware(detail)

        # 执行差异引导的、独立的门控融合
        fused = detail * gate_detail + context * gate_context
        fused = self.fuse(fused)

        return res + self.res_scale * fused


# ---------------- YOLO 风格封装 ----------------
class C2f_UFEM(nn.Module):
    """C2f 封装，内部为 UFEM"""
    def __init__(self, c1, c2, n=1, e=0.5, small_object_enhance=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(UFEM(self.c, small_object_enhance=small_object_enhance) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3k_UFEM(nn.Module):
    """C3k 封装，内部为 UFEM"""
    def __init__(self, c1, c2, n=1, e=0.5, small_object_enhance=True):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(UFEM(c_, small_object_enhance=small_object_enhance) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k2_UFEM(nn.Module):
    """C3k2 封装，可选内部多层 C3k"""
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, small_object_enhance=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        if c3k:
            self.m = nn.ModuleList(
                C3k_UFEM(self.c, self.c, 2, e=1.0, small_object_enhance=small_object_enhance) for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                UFEM(self.c, small_object_enhance=small_object_enhance) for _ in range(n)
            )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# ------------------- quick test -------------------
if __name__ == "__main__":
    x = torch.randn(1, 64, 32, 32)
    m = C2f_UFEM(64, 128, n=2)
    print("C2f_UFEM out:", m(x).shape)

    m2 = C3k_UFEM(64, 128, n=2)
    print("C3k_UFEM out:", m2(x).shape)

    m3 = C3k2_UFEM(64, 128, n=2, c3k=True)
    print("C3k2_UFEM out:", m3(x).shape)