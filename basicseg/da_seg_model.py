import torch
import torch.nn as nn
from basicseg.seg_model import Seg_model
import torch.nn.functional as F

class DASeg_model(Seg_model):
    def __init__(self, opt):
        super().__init__(opt)
        # 1. 冻结浅层参数 (Stage 2 策略)
        self.freeze_shallow_layers()
        
        # 2. 为 AdvLoss 中的判别器设置优化器
        # 注意: AdvLoss 是作为一个 Loss 模块初始化的，存储在 self.loss_fn 中
        if 'loss_adv' in self.loss_fn:
            self.adv_module = self.loss_fn['loss_adv']
            # 判别器参数通常需要独立的优化器，或者较小的学习率
            self.optim_D = torch.optim.Adam(
                self.adv_module.parameters(), 
                lr=opt['model']['optim'].get('lr_d', 1e-4),
                betas=(0.9, 0.999)
            )
        else:
            print("Warning: 'loss_adv' not found in config. DA training might fail.")

    def freeze_shallow_layers(self):
        print("==> Freezing Shallow Layers (Layer 1-2)...")
        if hasattr(self.net, 'module'):
            encoder = self.net.module.encoder
        else:
            encoder = self.net.encoder
            
        # 冻结 ResNet 的前两层
        for name, param in encoder.named_parameters():
            if any(x in name for x in ['conv1', 'bn1', 'layer1', 'layer2']):
                param.requires_grad = False

    def optimize_one_iter(self, source_data, target_data):
        # 1. 解包数据
        img_s, mask_s = source_data
        img_t, img_t_raw, _ = target_data # img_t_raw 用于 STLoss
        
        img_s, mask_s = img_s.to(self.device), mask_s.to(self.device)
        img_t, img_t_raw = img_t.to(self.device), img_t_raw.to(self.device)

        # 2. 前向传播
        # ResNetACM 现在返回: (preds_list, feats_list)
        preds_s, feats_s = self.net(img_s)
        preds_t, feats_t = self.net(img_t)
        
        # 3. 计算损失
        total_loss = 0.0
        
        # --- Task Loss (Source) ---
        # 复用父类的计算逻辑，或者手动计算
        loss_seg = 0.
        # Deep Supervision 加权
        weights = [1.0, 0.5, 0.25, 0.125, 0.0625]
        for i, pred in enumerate(preds_s):
            # 上采样到 Mask 尺寸
            pred = F.interpolate(pred, mask_s.shape[2:], mode='bilinear', align_corners=False)
            if i == 0: main_pred_s = pred # 记录主输出
            
            # 计算 BCE + IoU
            w = weights[i] if i < len(weights) else 0.1
            if 'loss_bce' in self.loss_fn:
                loss_seg += self.loss_fn['loss_bce'](pred, mask_s) * w
            if 'loss_iou' in self.loss_fn:
                loss_seg += self.loss_fn['loss_iou'](pred, mask_s) * w
        
        total_loss += loss_seg
        self.epoch_loss['loss_seg'] += loss_seg.item()

        # --- DA Losses ---
        
        # A. CCA Loss (对齐统计量)
        if 'loss_cca' in self.loss_fn:
            loss_cca = self.loss_fn['loss_cca'](feats_s, feats_t)
            total_loss += loss_cca
            self.epoch_loss['loss_cca'] += loss_cca.item()

        # B. Adv Loss (对抗训练)
        # 注意: AdvLoss 内部包含判别器。这里同时优化 Generator(通过GRL) 和 Discriminator
        if 'loss_adv' in self.loss_fn:
            # 清空判别器梯度
            self.optim_D.zero_grad()
            loss_adv = self.loss_fn['loss_adv'](feats_s, feats_t)
            total_loss += loss_adv
            self.epoch_loss['loss_adv'] += loss_adv.item()

        # C. ST Loss (自训练)
        if 'loss_st' in self.loss_fn:
            # 使用目标域的主预测 output[0]
            main_pred_t = F.interpolate(preds_t[0], img_t.shape[2:], mode='bilinear', align_corners=False)
            # 需要传入 (student_pred, teacher_pred, raw_img)
            # 这里简化为 teacher=student (detach inside loss)
            loss_st = self.loss_fn['loss_st'](main_pred_t, main_pred_t, img_t_raw)
            total_loss += loss_st
            self.epoch_loss['loss_st'] += loss_st.item()

        # 4. 反向传播与更新
        self.optim.zero_grad()     # 清空骨干网梯度
        # self.optim_D.zero_grad() # 已经在上面清空了
        
        total_loss.backward()
        
        self.optim.step()          # 更新骨干网
        if 'loss_adv' in self.loss_fn:
            self.optim_D.step()    # 更新判别器