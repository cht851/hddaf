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
    [改进]: 增加了 dropout_p 参数，支持 MC Dropout
    """
    def __init__(self, high_chan, low_chan, out_chan, dropout_p=0.0):
        super(ACM, self).__init__()
        
        # 统一通道数
        self.reduce_high = conv_block(high_chan, low_chan, kernel_size=1, padding=0, activation=True)
        
        # 1. GCAM
        self.gcam_pool = nn.AdaptiveAvgPool2d(1)
        self.gcam_mlp = nn.Sequential(
            nn.Linear(low_chan, low_chan // 4), 
            nn.ReLU(True),
            nn.Linear(low_chan // 4, low_chan), 
            nn.Sigmoid()
        )
        
        # 2. PCAM
        self.pcam_conv = nn.Sequential(
            nn.Conv2d(low_chan, low_chan, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 融合输出
        self.fuse_conv = conv_block(low_chan * 2, out_chan, kernel_size=3, padding=1, activation=True)
        
        # [新增] Dropout 层
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()


    def forward(self, high_feat_in, low_feat_in):
        # ... (前处理逻辑保持不变) ...
        high_feat_reduced = self.reduce_high(high_feat_in) 
        high_feat_resized = F.interpolate(high_feat_reduced, size=low_feat_in.shape[2:], 
                                        mode='bilinear', align_corners=False)

        # GCAM
        b, c, _, _ = high_feat_resized.shape
        att_g = self.gcam_mlp(self.gcam_pool(high_feat_resized).view(b, c)).view(b, c, 1, 1)
        modulated_low = low_feat_in * att_g + low_feat_in 

        # PCAM
        att_p = self.pcam_conv(low_feat_in)
        modulated_high = high_feat_resized * att_p + high_feat_resized 

        # 融合
        fused_feat = torch.cat((modulated_low, modulated_high), dim=1)
        out = self.fuse_conv(fused_feat)
        
        # [新增] 应用 Dropout
        return self.dropout(out)


# ----------------------------------------------------
# 2. 实现 ResNetACM 主网络
# ----------------------------------------------------
@NET_REGISTRY.register()
class ResNetACM(nn.Module):
    def __init__(self, backbone='resnet34', out_features=1, gt_ds=True, dropout_p=0.5, **kwargs):
        """
        [改进]: 增加了 dropout_p 参数 (默认 0.5)
        """
        super().__init__()
        self.gt_ds = gt_ds
        
        self.encoder = resnet34()
        
        # 将 dropout_p 传递给 ACM 模块
        self.decode4 = ACM(high_chan=512, low_chan=256, out_chan=256, dropout_p=dropout_p)
        self.decode3 = ACM(high_chan=256, low_chan=128, out_chan=128, dropout_p=dropout_p)
        self.decode2 = ACM(high_chan=128, low_chan=64, out_chan=64, dropout_p=dropout_p) 
        
        # [新增] Final Head 前的强 Dropout
        self.final_dropout = nn.Dropout2d(p=dropout_p)

        self.final_head = nn.Sequential(
            conv_block(64, 32, kernel_size=3, padding=1, activation=True),
            nn.Conv2d(32, out_features, kernel_size=1)
        )
        
        self.out_head_4 = nn.Conv2d(256, out_features, 1) 
        self.out_head_3 = nn.Conv2d(128, out_features, 1) 
        self.out_head_2 = nn.Conv2d(64, out_features, 1)  
        self.out_head_1 = nn.Conv2d(64, out_features, 1)  

    def forward(self, x, return_feats=False):
        img_size = x.shape[2:]
        
        feat_maps = self.encoder(x) 
        c1, c2, c3, c4 = feat_maps[0], feat_maps[1], feat_maps[2], feat_maps[3]
        
        if return_feats:
            da_feats = [c3, c4]

        # Decoder Path
        # ACM 内部现在包含了 Dropout，会产生随机性
        d4_fused = self.decode4(c4, c3) 
        out4_aux = F.interpolate(self.out_head_4(d4_fused), size=img_size, mode='bilinear', align_corners=False) 
        
        d3_fused = self.decode3(d4_fused, c2)
        out3_aux = F.interpolate(self.out_head_3(d3_fused), size=img_size, mode='bilinear', align_corners=False) 
        
        d2_fused = self.decode2(d3_fused, c1) 
        out2_aux = F.interpolate(self.out_head_2(d2_fused), size=img_size, mode='bilinear', align_corners=False) 
        
        # [新增] 在进入 Final Head 之前应用 Dropout
        d2_fused_dropped = self.final_dropout(d2_fused)
        
        final_out = self.final_head(d2_fused_dropped)
        
        out = F.interpolate(final_out, size=img_size, mode='bilinear', align_corners=False)
        out1_aux = F.interpolate(self.out_head_1(d2_fused), size=img_size, mode='bilinear', align_corners=False) 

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