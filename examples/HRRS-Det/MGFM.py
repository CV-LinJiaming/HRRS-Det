class MGFB(nn.Module):
    """针对VisDrone优化的多尺度特征处理模块"""

    def __init__(self, in_channels, out_channels, stride=1, small_obj_ratio=0.4):
        super(MGFB, self).__init__()
        self.out_channels = out_channels
        self.stride = stride

        # 动态分配小目标分支通道（提高至40%）
        branch_channels = int(out_channels * (1 - small_obj_ratio) / 3)
        self.small_obj_branch_channels = out_channels - branch_channels * 3

        # 分支1：高效局部特征提取（使用SiLU激活）
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.SiLU(),
            nn.Conv2d(branch_channels, branch_channels, 3, padding=1, groups=branch_channels, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.SiLU()
        )

        # 分支2：扩张卷积（增强感受野）
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.SiLU(),
            nn.Conv2d(branch_channels, branch_channels, 3, padding=2, dilation=2, groups=branch_channels, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.SiLU()
        )

        # 分支3：非对称卷积（捕获方向特征）
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.SiLU(),
            nn.Conv2d(branch_channels, branch_channels, (1, 3), padding=(0, 1), bias=False),
            nn.Conv2d(branch_channels, branch_channels, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.SiLU()
        )

        # 分支4：小目标高分辨率分支（增强特征提取）
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, self.small_obj_branch_channels, 1, bias=False),
            nn.BatchNorm2d(self.small_obj_branch_channels),
            nn.SiLU(),
            nn.Conv2d(self.small_obj_branch_channels, self.small_obj_branch_channels, 3, padding=1,
                      groups=self.small_obj_branch_channels, bias=False),
            nn.BatchNorm2d(self.small_obj_branch_channels),
            nn.SiLU(),
            # 增加额外卷积增强小目标特征
            nn.Conv2d(self.small_obj_branch_channels, self.small_obj_branch_channels, 3, padding=1,
                      groups=self.small_obj_branch_channels, bias=False),
            nn.BatchNorm2d(self.small_obj_branch_channels),
            nn.SiLU()
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

        # 轻量级通道注意力（替代CBAM，减少计算量）
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 8, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(out_channels // 8, out_channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 残差连接
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)

        # 计算各分支特征
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)

        # 特征融合
        out = torch.cat([branch1, branch2, branch3, branch4], dim=1)
        out = self.fusion(out)

        # 通道注意力增强小目标特征
        att = self.channel_att(out)
        out = out * att

        # 残差连接
        out += identity
        return out


class SmallObjectEnhancer(nn.Module):
    """小目标专用增强模块"""

    def __init__(self, channels):
        super(SmallObjectEnhancer, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x, low_level_feat=None):
        if low_level_feat is not None:
            # 融合低层级高分辨率特征
            low_level_feat = self.upsample(low_level_feat)
            x = torch.cat([x, low_level_feat], dim=1)
        return self.conv(x)

class EnhancedImprovedBottleneck(nn.Module):
    """优化后的Bottleneck模块，针对VisDrone强化"""

    def __init__(self, in_channels, out_channels, shortcut=True, g=1, k=(3, 3), e=0.5, use_sse=True, remove_spatial_att=False):
        super(EnhancedImprovedBottleneck, self).__init__()
        hidden_dim = out_channels // 2
        self.shortcut = shortcut and in_channels == out_channels
        self.use_sse = use_sse  # 控制是否使用SmallObjectEnhancer
        self.remove_spatial_att = remove_spatial_att  # 控制是否移除空间注意力

        # 原始Bottleneck部分（优化卷积和激活）
        self.cv1 = Conv(in_channels, int(out_channels * e), k[0], 1)
        self.cv2 = Conv(int(out_channels * e), out_channels, k[1], 1, g=g)
        self.add = shortcut and in_channels == out_channels

        # 优化的MGFP模块（核心改进点）
        self.mgfp = MGFB(in_channels, hidden_dim)

        # 小目标增强模块 (根据use_sse控制)
        self.sse = SmallObjectEnhancer(hidden_dim) if use_sse else nn.Identity()

        # 最后的1x1卷积（使用SiLU激活）
        self.conv = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

        # 轻量级空间注意力 (根据remove_spatial_att控制)
        self.spatial_att = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        ) if not remove_spatial_att else nn.Identity()

    def forward(self, x, low_level_feat=None):
        # 原始Bottleneck前向
        y = x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

        if self.shortcut:
            residual = y

        # 多尺度特征处理
        out = self.mgfp(y)

        # 小目标增强 (根据use_sse控制)
        if self.use_sse:
            out = self.sse(out, low_level_feat)

        # 恢复通道数
        out1 = self.conv(out)

        # 空间注意力（聚焦目标区域） (根据remove_spatial_att控制)
        if not self.remove_spatial_att:
            att = self.spatial_att(out1)
            out1 = out1 * att

        # 残差连接
        if self.shortcut:
            out1 += residual

        return out1

class MGFM(C2f_MGFB):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """
        Initialize C3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else EnhancedImprovedBottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )




class C2f_MGFB(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """
        Initialize a CSP bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        # 关键修改：实例化 EnhancedImprovedBottleneck 时，禁用其内部的小目标增强和空间注意力
        self.m = nn.ModuleList(EnhancedImprovedBottleneck(self.c, self.c, shortcut, g, use_sse=False, remove_spatial_att=True) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def  __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """
        Initialize C3k module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))