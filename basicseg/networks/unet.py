import torch
import torch.nn as nn
from basicseg.utils.registry import NET_REGISTRY
import segmentation_models_pytorch as smp

@NET_REGISTRY.register()
class UNet(nn.Module):
    def __init__(self, encoder_name='resnet34', in_features=3, out_features=1, gt_ds=False, **kwargs):
        super().__init__()
        # 即使 gt_ds=False，为了兼容框架的强制解包，我们也要返回5个值
        self.gt_ds = gt_ds 
        self.model = smp.Unet(
            encoder_name=encoder_name, 
            encoder_weights='imagenet', 
            in_channels=in_features, 
            classes=out_features,
            **kwargs
        )

    def forward(self, x, return_feats=False):
        # 1. 正常前向传播
        features = self.model.encoder(x)
        decoder_output = self.model.decoder(*features)
        masks = self.model.segmentation_head(decoder_output)

        # 2. [关键修改] 伪造 5 个输出以欺骗 Seg_model 的解包逻辑
        # Seg_model 会计算: Loss(out) + 0.5*Loss(out) + ...
        # 这虽然会有重复计算，但能保证代码不报错。
        if return_feats:
            # 取 Encoder 最后两层特征用于 DA
            da_feats = [features[-2], features[-1]]
            # 这里的列表 [masks, ...] 对应 Seg_model 中的 pred (主预测列表)
            # 后面的 masks, masks... 对应 pred_1, pred_2...
            return [masks, masks, masks, masks, masks], da_feats
        else:
            return masks, masks, masks, masks, masks

@NET_REGISTRY.register()
class UNetPlusPlus(nn.Module):
    def __init__(self, encoder_name='resnet34', in_features=3, out_features=1, gt_ds=False, **kwargs):
        super().__init__()
        self.gt_ds = gt_ds
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name, 
            encoder_weights='imagenet', 
            in_channels=in_features, 
            classes=out_features,
            **kwargs
        )

    def forward(self, x, return_feats=False):
        features = self.model.encoder(x)
        decoder_output = self.model.decoder(*features)
        masks = self.model.segmentation_head(decoder_output)

        if return_feats:
            da_feats = [features[-2], features[-1]]
            return [masks, masks, masks, masks, masks], da_feats
        else:
            return masks, masks, masks, masks, masks