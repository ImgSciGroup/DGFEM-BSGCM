import torch
import torch.nn as nn
from ultralytics.nn.modules import C3
import torch.nn.functional as F
__all__=['BSGA','C2f_BSGA','C3k2_BSGA']


class StripPooling(nn.Module):
    """
    条纹池化模块：高效、安全地捕捉水平和垂直方向的长距离上下文
    """

    def __init__(self, in_channels, up_kwargs={'mode': 'bilinear', 'align_corners': True}):
        super(StripPooling, self).__init__()
        self.pool1 = nn.AdaptiveAvgPool2d((None, 1))  # 垂直条纹池化 (Hx1)
        self.pool2 = nn.AdaptiveAvgPool2d((1, None))  # 水平条纹池化 (1xW)

        # 1x1卷积用于处理池化后的特征
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)

        # 融合垂直和水平上下文
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self._up_kwargs = up_kwargs

    def forward(self, x):
        _, _, h, w = x.size()

        # 垂直池化，然后水平广播
        x1 = self.pool1(x)
        x1 = self.conv1(x1)
        x1 = F.interpolate(x1, (h, w), **self._up_kwargs)  # 广播到原始尺寸

        # 水平池化，然后垂直广播
        x2 = self.pool2(x)
        x2 = self.conv2(x2)
        x2 = F.interpolate(x2, (h, w), **self._up_kwargs)  # 广播到原始尺寸

        # 融合两个方向的上下文并进行非线性变换
        out = self.relu(self.bn(self.conv3(x1 + x2)))
        return out


class BSGA(nn.Module):
    """
    Bidirectional Strip-Guided Attention (BSGA) Module
    一个具有双向引导机制的、创新性更强的模块
    """

    def __init__(self, in_channels, reduction=16):
        super(BSGA, self).__init__()

        # 1. 高效的局部上下文分支
        self.local_branch = nn.Sequential(
            self._make_separable_conv(in_channels, dilation=1),
            self._make_separable_conv(in_channels, dilation=2),
        )
        self.local_fusion = nn.Conv2d(in_channels * 2, in_channels, 1, bias=False)

        # 2. 安全的全局上下文分支
        self.global_branch = StripPooling(in_channels)

        # 3. 【核心创新】双向引导机制 (Bidirectional Guidance)
        # 3.1 全局 -> 局部 (空间门控, Spatial Gating)
        self.gate_g2l = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )

        # 3.2 局部 -> 全局 (通道门控, Channel Gating)
        self.gate_l2g = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 4. 最终融合
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def _make_separable_conv(self, channels, dilation):
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        residual = x

        # 并行提取局部和全局特征
        local_c1 = self.local_branch[0](x)
        local_c2 = self.local_branch[1](x)
        local_features = self.local_fusion(torch.cat([local_c1, local_c2], dim=1))

        global_context = self.global_branch(x)

        # --- 执行双向引导 ---
        # 1. 全局引导局部 (自顶向下)
        gate_g2l_map = self.gate_g2l(global_context)
        refined_local = local_features * gate_g2l_map

        # 2. 局部引导全局 (自下而上)
        gate_l2g_vec = self.gate_l2g(local_features)
        refined_global = global_context * gate_l2g_vec

        # 融合经过双向增强的特征
        fused_features = self.fusion_conv(refined_local + refined_global)

        out = residual + fused_features
        return out

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))
class C2f_BSGA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(BSGA(self.c) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(BSGA(c_)  for _ in range(n)))

class C3k2_BSGA(C2f_BSGA):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else BSGA(self.c) for _ in range(n)
        )


