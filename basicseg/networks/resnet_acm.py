import torch
import torch.nn as nn
import torch.nn.functional as F
from basicseg.utils.registry import NET_REGISTRY
from basicseg.networks.common.resnet import resnet34 
from basicseg.main_blocks import conv_block 

# ----------------------------------------------------
# 1. 实现 ACM 模块 (Asymmetric Contextual Modulation)
# ----------------------------------------------------
class ACM(nn.Module):
    """
    非对称上下文调制模块 (Asymmetric Contextual Modulation)
    用于融合高层特征 (high_chan) 和低层特征 (low_chan)
    """
    def __init__(self, high_chan, low_chan, out_chan):
        super(ACM, self).__init__()
        
        # 统一通道数: 将高层特征通道降维到与低层特征一致
        self.reduce_high = conv_block(high_chan, low_chan, kernel_size=1, padding=0, activation=True)
        
        # 1. 自顶向下全局调制 (GCAM: Global Channel Attention)
        self.gcam_pool = nn.AdaptiveAvgPool2d(1)
        self.gcam_mlp = nn.Sequential(
            nn.Linear(low_chan, low_chan // 4), 
            nn.ReLU(True),
            nn.Linear(low_chan // 4, low_chan), 
            nn.Sigmoid()
        )
        
        # 2. 自底向上局部调制 (PCAM: Point-wise Channel Attention)
        self.pcam_conv = nn.Sequential(
            nn.Conv2d(low_chan, low_chan, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 最终融合输出
        self.fuse_conv = conv_block(low_chan * 2, out_chan, kernel_size=3, padding=1, activation=True)


    def forward(self, high_feat_in, low_feat_in):
        
        # --- 1. 预处理 (降维/上采样) ---
        
        # a. 降维高层特征通道 (e.g., 128 -> 64)
        high_feat_reduced = self.reduce_high(high_feat_in) 
        
        # b. 上采样到低层特征的尺寸
        high_feat_resized = F.interpolate(high_feat_reduced, size=low_feat_in.shape[2:], 
                                          mode='bilinear', align_corners=False)

        # --- 2. GCAM: 全局上下文调制低层特征 ---
        
        # GCAM Input: 使用 resized 的高层特征来提取全局上下文
        b, c, _, _ = high_feat_resized.shape
        att_g = self.gcam_mlp(self.gcam_pool(high_feat_resized).view(b, c)).view(b, c, 1, 1)

        # 调制低层特征: low_feat_in (C) * att_g (C) <--- 修复后的关键乘法
        modulated_low = low_feat_in * att_g + low_feat_in 

        # --- 3. PCAM: 局部细节调制高层特征 ---
        
        # PCAM Input: 使用低层特征提取空间细节
        att_p = self.pcam_conv(low_feat_in)
        
        # 调制高层特征: high_feat_resized (C) * att_p (C)
        modulated_high = high_feat_resized * att_p + high_feat_resized 

        # --- 4. 融合 ---
        fused_feat = torch.cat((modulated_low, modulated_high), dim=1)
        return self.fuse_conv(fused_feat)


# ----------------------------------------------------
# 2. 实现 ResNetACM 主网络 (Deep Supervision 5 Outputs)
# ----------------------------------------------------
@NET_REGISTRY.register()
class ResNetACM(nn.Module):
    def __init__(self, backbone='resnet34', out_features=1, gt_ds=True, **kwargs):
        super().__init__()
        self.gt_ds = gt_ds
        
        # ResNet-34 默认通道: L1(64), L2(128), L3(256), L4(512)
        self.encoder = resnet34()
        
        # D4: L4(512) <- L3(256) -> Out 4 (Aux)
        self.decode4 = ACM(high_chan=512, low_chan=256, out_chan=256)
        
        # D3: D4_out(256) <- L2(128) -> Out 3 (Aux)
        self.decode3 = ACM(high_chan=256, low_chan=128, out_chan=128)
        
        # D2: D3_out(128) <- L1(64) -> Out 2 (Aux)
        self.decode2 = ACM(high_chan=128, low_chan=64, out_chan=64) 
        
        # Final Head (从 D2_out(64) -> 最终输出)
        self.final_head = nn.Sequential(
            conv_block(64, 32, kernel_size=3, padding=1, activation=True),
            nn.Conv2d(32, out_features, kernel_size=1)
        )
        
        # Deep Supervision Heads (5个输出，对应原项目的 pred, pred1-4)
        self.out_head_4 = nn.Conv2d(256, out_features, 1) # 从 D4 输出
        self.out_head_3 = nn.Conv2d(128, out_features, 1) # 从 D3 输出
        self.out_head_2 = nn.Conv2d(64, out_features, 1)  # 从 D2 输出
        self.out_head_1 = nn.Conv2d(64, out_features, 1)  # 从 D2 输出 (Final/Aux1)

    def forward(self, x, return_feats=False):
        img_size = x.shape[2:]
        
        # Encoder: 获得所有四个特征 (C1, C2, C3, C4)
        # feat_maps 返回顺序为: L1(64), L2(128), L3(256), L4(512)
        feat_maps = self.encoder(x) 
        c1, c2, c3, c4 = feat_maps[0], feat_maps[1], feat_maps[2], feat_maps[3]
        # 兼容DAModel
        if return_feats:
            da_feats = [c3, c4]
        # ----------------------------------------------------
        # Decoder Path (从后往前融合)
        # ----------------------------------------------------
        
        # D4: L4(512) -> L3(256) 融合
        d4_fused = self.decode4(c4, c3) 
        out4_aux = F.interpolate(self.out_head_4(d4_fused), size=img_size, mode='bilinear', align_corners=False) 
        
        # D3: D4_out(256) -> L2(128) 融合
        d3_fused = self.decode3(d4_fused, c2)
        out3_aux = F.interpolate(self.out_head_3(d3_fused), size=img_size, mode='bilinear', align_corners=False) 
        
        # D2: D3_out(128) -> L1(64) 融合
        d2_fused = self.decode2(d3_fused, c1) 
        out2_aux = F.interpolate(self.out_head_2(d2_fused), size=img_size, mode='bilinear', align_corners=False) 
        
        # Final Head from D2_fused (64)
        final_out = self.final_head(d2_fused)
        
        # 最终输出需要上采样到原始图像尺寸 (img_sz)
        out = F.interpolate(final_out, size=img_size, mode='bilinear', align_corners=False)
        out1_aux = F.interpolate(self.out_head_1(d2_fused), size=img_size, mode='bilinear', align_corners=False) 

        # 必须返回 5 个预测结果，其中 out 为最终结果 (对应原项目的 pred, pred1, pred2, pred3, pred4)
        if self.gt_ds:
            if return_feats:
                return [out, out1_aux, out2_aux, out3_aux, out4_aux], da_feats
            else:
                return out, out1_aux, out2_aux, out3_aux, out4_aux
        else:
            if return_feats:
                return [out], da_feats
            else:
                return out