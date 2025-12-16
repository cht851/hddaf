import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm
from torch.autograd import Function
import numpy as np
import cv2
import torch.nn.functional as F
from basicseg.utils.registry import LOSS_REGISTRY

# ==================================================================
# 1. 梯度反转层 (Gradient Reversal Layer, GRL)
# ==================================================================
class GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

def grad_reverse(x, alpha=1.0):
    return GradientReverseFunction.apply(x, alpha)

# ==================================================================
# 2. PatchGAN 判别器 (保持不变)
# ==================================================================
class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels, ndf=64):
        super(PatchGANDiscriminator, self).__init__()
        
        def conv_block(in_feat, out_feat, stride=2, normalize=True):
            layers = [
                spectral_norm(nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=stride, padding=1))
            ]
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *conv_block(in_channels, ndf, stride=2),      # H/2
            *conv_block(ndf, ndf * 2, stride=2),          # H/4
            *conv_block(ndf * 2, ndf * 4, stride=2),      # H/8
            nn.Conv2d(ndf * 4, 1, kernel_size=3, stride=1, padding=1) 
        )

    def forward(self, x):
        return self.model(x)

# ==================================================================
# 3. [改进版] 聚焦对抗损失 (Focal/Attention-Guided AdvLoss)
# ==================================================================
@LOSS_REGISTRY.register()
class AdvLoss(nn.Module):
    def __init__(self, 
                 in_channels_list=[256, 512], 
                 loss_weight=1.0, 
                 alpha=1.0,
                 ndf=64,
                 **kwargs):
        super(AdvLoss, self).__init__()
        self.alpha = alpha
        
        if not isinstance(in_channels_list, (list, tuple)):
            in_channels_list = [in_channels_list]
            
        self.discriminators = nn.ModuleList([
            PatchGANDiscriminator(in_channels=c, ndf=ndf) for c in in_channels_list
        ])
        
        self.criterion = nn.BCEWithLogitsLoss()

    def _apply_attention(self, feat):
        """
        利用特征自身的响应生成注意力，增强高响应区域
        """
        # 计算通道平均图: (B, 1, H, W)
        att = torch.mean(feat, dim=1, keepdim=True)
        # 归一化到 0-1
        att = torch.sigmoid(att)
        # 残差增强：保留原有特征 + 增强高亮区域
        # 这样判别器会同时看到背景和被放大的目标特征
        return feat * (1 + att)

    def forward(self, source_feats, target_feats):
        if torch.is_tensor(source_feats): source_feats = [source_feats]
        if torch.is_tensor(target_feats): target_feats = [target_feats]
            
        if len(source_feats) != len(self.discriminators):
            source_feats = source_feats[-len(self.discriminators):]
            target_feats = target_feats[-len(self.discriminators):]

        total_loss = 0.0
        
        for i, (feat_s, feat_t) in enumerate(zip(source_feats, target_feats)):
            discriminator = self.discriminators[i]
            
            # [改进点] 在对抗前应用注意力增强
            feat_s_att = self._apply_attention(feat_s)
            feat_t_att = self._apply_attention(feat_t)
            
            # Source
            feat_s_rev = grad_reverse(feat_s_att, self.alpha)
            pred_s = discriminator(feat_s_rev)
            target_s = torch.ones_like(pred_s, device=pred_s.device)
            loss_s = self.criterion(pred_s, target_s)
            
            # Target
            feat_t_rev = grad_reverse(feat_t_att, self.alpha)
            pred_t = discriminator(feat_t_rev)
            target_t = torch.zeros_like(pred_t, device=pred_t.device)
            loss_t = self.criterion(pred_t, target_t)
            
            total_loss += (loss_s + loss_t) * 0.5

        return total_loss # 不乘权重，由外部控制

# ============================================================================
# 4. [改进版] 加权跨视图通道对齐 (Weighted CCA)
# ============================================================================
@LOSS_REGISTRY.register()
class CCALoss(nn.Module):
    def __init__(self, weight=1.0, **kwargs):
        super(CCALoss, self).__init__()

    def forward(self, feat_s, feat_t):
        if not isinstance(feat_s, (list, tuple)): feat_s = [feat_s]
        if not isinstance(feat_t, (list, tuple)): feat_t = [feat_t]

        total_loss = 0.0
        for f_s, f_t in zip(feat_s, feat_t):
            b, c, h, w = f_s.shape
            
            # --- 生成空间注意力权重 ---
            att_s = torch.mean(f_s, dim=1, keepdim=True) # (B, 1, H, W)
            att_t = torch.mean(f_t, dim=1, keepdim=True)
            att_s = torch.sigmoid(att_s)
            att_t = torch.sigmoid(att_t)
            
            # --- 1. 前景对齐 (Foreground Alignment) ---
            # 加权均值: sum(f * att) / sum(att)
            # 避免分母为0
            eps = 1e-6
            mu_s_fg = (f_s * att_s).sum(dim=(2,3)) / (att_s.sum(dim=(2,3)) + eps)
            mu_t_fg = (f_t * att_t).sum(dim=(2,3)) / (att_t.sum(dim=(2,3)) + eps)
            
            # --- 2. 背景对齐 (Background Alignment) ---
            att_s_bg = 1 - att_s
            att_t_bg = 1 - att_t
            mu_s_bg = (f_s * att_s_bg).sum(dim=(2,3)) / (att_s_bg.sum(dim=(2,3)) + eps)
            mu_t_bg = (f_t * att_t_bg).sum(dim=(2,3)) / (att_t_bg.sum(dim=(2,3)) + eps)
            
            # --- 计算 Loss ---
            # 这里的权重设计很关键：
            # 我们希望前景对齐更严格(2.0)，背景对齐作为辅助(1.0)
            loss_fg = nn.MSELoss()(mu_s_fg, mu_t_fg)
            loss_bg = nn.MSELoss()(mu_s_bg, mu_t_bg)
            
            # 以前只对齐整体，现在分别对齐
            total_loss += (loss_fg * 2.0 + loss_bg * 1.0)
            
        return total_loss

# ============================================================================
# 5. [最终版] 不确定性感知自训练 (Uncertainty-Aware ST Loss)
# ============================================================================
@LOSS_REGISTRY.register()
class STLoss(nn.Module):
    def __init__(self, 
                 quantity_k=3, 
                 loss_weight=1.0, 
                 lcm_ksize=5, 
                 point_radius=2,
                 mc_iters=3,      
                 var_thresh=0.05, 
                 **kwargs): 
        super(STLoss, self).__init__()
        self.k = quantity_k
        self.lcm_ksize = lcm_ksize
        self.point_radius = point_radius
        self.bce = nn.BCEWithLogitsLoss()

    def _compute_lcm(self, img):
        if img.shape[1] == 3: img = img.mean(dim=1, keepdim=True)
        pad = self.lcm_ksize // 2
        local_max = F.max_pool2d(img, kernel_size=self.lcm_ksize, stride=1, padding=pad)
        local_avg = F.avg_pool2d(img, kernel_size=self.lcm_ksize, stride=1, padding=pad)
        lcm_map = (local_max + 1e-6) / (local_avg + 1e-6)
        lcm_map = (lcm_map - lcm_map.min()) / (lcm_map.max() - lcm_map.min() + 1e-6)
        return lcm_map

    def _generate_reliable_pseudo_mask(self, pred_logits, images, uncertainty_map):
        lcm_maps = self._compute_lcm(images)
        if pred_logits.shape[-2:] != lcm_maps.shape[-2:]:
            pred_logits = F.interpolate(pred_logits, size=lcm_maps.shape[-2:], mode='bilinear', align_corners=False)
        pred_probs = torch.sigmoid(pred_logits)
        
        # 融合分数：概率 * LCM * (1 - 不确定性)
        confidence_map = 1.0 - uncertainty_map
        score_maps = pred_probs * lcm_maps * confidence_map
        
        B, C, H, W = score_maps.size()
        pseudo_masks = torch.zeros_like(pred_probs)
        min_score_threshold = 0.05 
        
        for i in range(B):
            if self.k <= 0: continue
            flat_score = score_maps[i, 0].view(-1)
            curr_k = min(self.k, flat_score.size(0))
            top_vals, indices = torch.topk(flat_score, curr_k)
            
            valid_mask = top_vals > min_score_threshold
            valid_indices = indices[valid_mask]
            
            if valid_indices.numel() == 0: continue

            mask_flat = torch.zeros_like(flat_score)
            mask_flat[valid_indices] = 1.0
            mask_2d = mask_flat.view(H, W).unsqueeze(0).unsqueeze(0)
            
            kernel_size = 2 * self.point_radius + 1
            dilated_mask = F.max_pool2d(mask_2d, kernel_size=kernel_size, stride=1, padding=self.point_radius)
            pseudo_masks[i] = dilated_mask.squeeze(0)

        return pseudo_masks.detach()

    def forward(self, student_preds, teacher_preds, raw_img, uncertainty_map=None):
        if uncertainty_map is None:
            uncertainty_map = torch.zeros_like(student_preds)
            
        with torch.no_grad():
            pseudo_targets = self._generate_reliable_pseudo_mask(teacher_preds.detach(), raw_img, uncertainty_map)
        
        if student_preds.shape[-2:] != pseudo_targets.shape[-2:]:
            student_preds = F.interpolate(student_preds, size=pseudo_targets.shape[-2:], mode='bilinear', align_corners=False)

        loss_bce = self.bce(student_preds, pseudo_targets)
        pred_sigmoid = torch.sigmoid(student_preds)
        intersection = (pred_sigmoid * pseudo_targets).sum(dim=(2,3))
        union = pred_sigmoid.sum(dim=(2,3)) + pseudo_targets.sum(dim=(2,3))
        loss_dice = 1 - (2. * intersection + 1e-5) / (union + 1e-5)
        
        return loss_bce + loss_dice.mean()