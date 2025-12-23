import torch
import torch.nn as nn
import torch.nn.functional as F
from basicseg.utils.registry import NET_REGISTRY

# 简单的残差块
class RSU(nn.Module):
    def __init__(self, in_c, out_c, mid_c=None):
        super().__init__()
        if mid_c is None: mid_c = out_c // 4
        self.conv1 = nn.Conv2d(in_c, out_c, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, mid_c, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(mid_c)
        self.conv3 = nn.Conv2d(mid_c, out_c, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Identity() if in_c == out_c else nn.Conv2d(in_c, out_c, 1)

    def forward(self, x):
        res = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        return self.relu(x + res)

@NET_REGISTRY.register()
class UIUNet(nn.Module):
    def __init__(self, in_features=3, out_features=1, gt_ds=True, **kwargs):
        super().__init__()
        self.gt_ds = gt_ds
        filters = [32, 64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)
        # Encoder
        self.stage1 = RSU(in_features, filters[0])
        self.stage2 = RSU(filters[0], filters[1])
        self.stage3 = RSU(filters[1], filters[2])
        self.stage4 = RSU(filters[2], filters[3])
        self.stage5 = RSU(filters[3], filters[4])

        # Decoder
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec4 = RSU(filters[4] + filters[3], filters[3])
        self.dec3 = RSU(filters[3] + filters[2], filters[2])
        self.dec2 = RSU(filters[2] + filters[1], filters[1])
        self.dec1 = RSU(filters[1] + filters[0], filters[0])

        # Deep Supervision Heads
        self.head = nn.Conv2d(filters[0], out_features, 1)
        self.head4 = nn.Conv2d(filters[3], out_features, 1)
        self.head3 = nn.Conv2d(filters[2], out_features, 1)
        self.head2 = nn.Conv2d(filters[1], out_features, 1)
        self.head1 = nn.Conv2d(filters[0], out_features, 1)

    def forward(self, x, return_feats=False):
        # Encoder
        e1 = self.stage1(x)
        e2 = self.stage2(self.pool(e1))
        e3 = self.stage3(self.pool(e2))
        e4 = self.stage4(self.pool(e3))
        e5 = self.stage5(self.pool(e4))

        # Decoder
        d4 = self.dec4(torch.cat([self.up(e5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))

        # Outputs
        out = self.head(d1)
        
        # 即使 gt_ds=False，为了不报错，我们也计算并返回这些辅助输出
        # Seg_model 会自动忽略它们（如果配置中 loss weights 没有给），或者计算后加权
        img_size = x.shape[2:]
        # 注意：Seg_model 内部不自动上采样 pred_1...pred_4，所以网络这里最好直接上采样回去
        out4 = F.interpolate(self.head4(d4), size=img_size, mode='bilinear', align_corners=False)
        out3 = F.interpolate(self.head3(d3), size=img_size, mode='bilinear', align_corners=False)
        out2 = F.interpolate(self.head2(d2), size=img_size, mode='bilinear', align_corners=False)
        out1 = F.interpolate(self.head1(d1), size=img_size, mode='bilinear', align_corners=False)

        # 对应 ResNetACM 的返回顺序: out, out1, out2, out3, out4
        if return_feats:
            da_feats = [e4, e5] # 使用深层特征做 DA
            # 注意：DASeg_model 中 return_feats=True 时，期望第一个参数是列表
            return [out, out1, out2, out3, out4], da_feats
        else:
            return out, out1, out2, out3, out4