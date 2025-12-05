import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm
from torch.autograd import Function
import numpy as np
import cv2
from basicseg.utils.registry import LOSS_REGISTRY

# ==================================================================
# 1. 梯度反转层 (Gradient Reversal Layer, GRL)
# ==================================================================
class GradientReverseFunction(Function):
    """
    实现梯度反转。
    前向传播：恒等变换 (Identity)
    反向传播：将梯度乘以负常数 -alpha
    """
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
# 2. PatchGAN 判别器 (Single Level Discriminator)
# ==================================================================
class PatchGANDiscriminator(nn.Module):
    """
    针对单层特征的 PatchGAN 判别器。
    输出 N x N 的矩阵，关注局部纹理特征。
    结构：Conv2d -> SpectralNorm -> LeakyReLU -> ...
    """
    def __init__(self, in_channels, ndf=64):
        super(PatchGANDiscriminator, self).__init__()
        
        def conv_block(in_feat, out_feat, stride=2, normalize=True):
            layers = [
                # 使用谱归一化 (Spectral Normalization) 稳定 GAN 训练
                spectral_norm(nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=stride, padding=1))
            ]
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *conv_block(in_channels, ndf, stride=2),      # H/2
            *conv_block(ndf, ndf * 2, stride=2),          # H/4
            *conv_block(ndf * 2, ndf * 4, stride=2),      # H/8
            # 最终输出层: 映射到单通道 Logits (不加Sigmoid，因为Loss用BCEWithLogitsLoss)
            nn.Conv2d(ndf * 4, 1, kernel_size=3, stride=1, padding=1) 
        )

    def forward(self, x):
        return self.model(x)

# ==================================================================
# 3. 多层级对抗损失模块 (AdvLoss) - 核心实现
# ==================================================================
@LOSS_REGISTRY.register()
class AdvLoss(nn.Module):
    """
    多层级对抗训练损失模块。
    包含多个判别器，分别连接到不同的特征层。
    """
    def __init__(self, 
                 in_channels_list=[256, 512], # 默认针对 Layer3, Layer4
                 loss_weight=0.1, 
                 alpha=1.0,
                 ndf=64):
        super(AdvLoss, self).__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        
        # 确保输入是列表
        if not isinstance(in_channels_list, (list, tuple)):
            in_channels_list = [in_channels_list]
            
        # 为每一层特征创建一个独立的判别器
        self.discriminators = nn.ModuleList([
            PatchGANDiscriminator(in_channels=c, ndf=ndf) for c in in_channels_list
        ])
        
        # 使用 BCEWithLogitsLoss (内置 Sigmoid，数值更稳定)
        self.criterion = nn.BCEWithLogitsLoss()

    def forward(self, source_feats, target_feats):
        """
        Args:
            source_feats (list[Tensor] or Tensor): 源域特征列表
            target_feats (list[Tensor] or Tensor): 目标域特征列表
        """
        # 兼容单层特征输入 (Tensor -> List)
        if torch.is_tensor(source_feats):
            source_feats = [source_feats]
        if torch.is_tensor(target_feats):
            target_feats = [target_feats]
            
        # 检查特征层数是否与判别器数量一致
        # 注意：如果传入特征层数多于配置的判别器数，我们只取后几层（通常深层语义更重要）
        if len(source_feats) != len(self.discriminators):
            # 假设我们只对最后几层做对抗 (例如 in_channels_list=[256, 512], 传入了 [64, 128, 256, 512])
            # 取最后 len(self.discriminators) 个特征
            source_feats = source_feats[-len(self.discriminators):]
            target_feats = target_feats[-len(self.discriminators):]

        assert len(source_feats) == len(target_feats) == len(self.discriminators), \
            f"Feature dim mismatch: feats={len(source_feats)}, discriminators={len(self.discriminators)}"
        
        total_loss = 0.0
        
        # 遍历每一层特征 (Multi-level Adversarial Training)
        for i, (feat_s, feat_t) in enumerate(zip(source_feats, target_feats)):
            discriminator = self.discriminators[i]
            
            # --- A. 源域流 (Source Domain) ---
            # 1. 梯度反转 (GRL)
            feat_s_rev = grad_reverse(feat_s, self.alpha)
            # 2. 判别器预测
            pred_s = discriminator(feat_s_rev)
            # 3. 计算损失 (源域标签 Label=1)
            target_s = torch.ones_like(pred_s, device=pred_s.device)
            loss_s = self.criterion(pred_s, target_s)
            
            # --- B. 目标域流 (Target Domain) ---
            # 1. 梯度反转 (GRL)
            feat_t_rev = grad_reverse(feat_t, self.alpha)
            # 2. 判别器预测
            pred_t = discriminator(feat_t_rev)
            # 3. 计算损失 (目标域标签 Label=0)
            target_t = torch.zeros_like(pred_t, device=pred_t.device)
            loss_t = self.criterion(pred_t, target_t)
            
            # 累加当前层的对抗损失
            total_loss += (loss_s + loss_t) * 0.5

        return total_loss * self.loss_weight

# ============================================================================
# 4. 跨视图通道对齐 (CCA)
# ============================================================================
@LOSS_REGISTRY.register()
class CCALoss(nn.Module):
    def __init__(self, weight=1.0):
        super(CCALoss, self).__init__()
        self.weight = weight

    def forward(self, feat_s, feat_t):
        # 统一转为列表处理
        if not isinstance(feat_s, (list, tuple)):
            feat_s = [feat_s]
        if not isinstance(feat_t, (list, tuple)):
            feat_t = [feat_t]

        assert len(feat_s) == len(feat_t)
        
        total_loss = 0.0
        # 遍历每一层 l
        for f_s, f_t in zip(feat_s, feat_t):
            b, c, h, w = f_s.shape
            
            mu_s = f_s.view(b, c, -1).mean(dim=2)
            std_s = f_s.view(b, c, -1).std(dim=2) + 1e-6
            mu_t = f_t.view(b, c, -1).mean(dim=2)
            std_t = f_t.view(b, c, -1).std(dim=2) + 1e-6
            
            loss_mu = nn.MSELoss()(mu_s, mu_t)
            loss_std = nn.MSELoss()(std_s, std_t)
            
            total_loss += (loss_mu + loss_std)
            
        return total_loss * self.loss_weight

# ============================================================================
# 5. 基于数量提示的自训练 (ST Loss)
# ============================================================================
@LOSS_REGISTRY.register()
class STLoss(nn.Module):
    """
    基于数量提示与局部对比度(LCM)的自训练损失 (Quantity-Prompted Self-Training Loss)
    核心机制: 
    1. 计算图像的局部对比度图 (LCM) 以增强弱目标信号。
    2. 结合预测置信度与 LCM 生成能量图。
    3. 筛选 Top-K 个关键点，并进行膨胀(Dilation)生成伪标签掩码。
    """
    def __init__(self, 
                 quantity_k=2,      # 数量提示: 每张图保留 k 个目标
                 loss_weight=1.0, 
                 lcm_ksize=3,       # LCM 计算的窗口大小
                 point_radius=2):   # 伪标签点的膨胀半径
        super(STLoss, self).__init__()
        self.k = quantity_k
        self.loss_weight = loss_weight
        self.lcm_ksize = lcm_ksize
        self.point_radius = point_radius
        
        # 损失函数组件
        self.bce = nn.BCEWithLogitsLoss()

    def _compute_lcm(self, img):
        """
        计算红外图像的局部对比度图 (Local Contrast Measure)
        LCM = max(local_patch) / avg(local_patch)
        """
        # 确保输入是单通道灰度图 (B, 1, H, W) 或 (B, 3, H, W)
        if img.shape[1] == 3:
            img = img.mean(dim=1, keepdim=True)
            
        pad = self.lcm_ksize // 2
        # 计算局部最大值
        local_max = F.max_pool2d(img, kernel_size=self.lcm_ksize, stride=1, padding=pad)
        # 计算局部平均值
        local_avg = F.avg_pool2d(img, kernel_size=self.lcm_ksize, stride=1, padding=pad)
        
        # 计算 LCM 并归一化
        lcm_map = (local_max + 1e-6) / (local_avg + 1e-6)
        lcm_map = (lcm_map - lcm_map.min()) / (lcm_map.max() - lcm_map.min() + 1e-6)
        
        return lcm_map

    def _generate_pseudo_mask(self, pred_logits, images):
        """
        利用 Teacher 预测 + LCM 生成伪标签
        """
        # 1. 计算物理先验: 局部对比度图 (LCM)
        lcm_maps = self._compute_lcm(images)
        
        # 维度对齐 (如果预测图和原图尺寸不一致，如 Deep Supervision 输出)
        if pred_logits.shape[-2:] != lcm_maps.shape[-2:]:
            pred_logits = F.interpolate(pred_logits, size=lcm_maps.shape[-2:], 
                                        mode='bilinear', align_corners=False)

        # 2. 获取预测概率
        pred_probs = torch.sigmoid(pred_logits)
        
        # 3. 融合信号: Score = Probability * LCM
        # 这能有效抑制高置信度的背景噪声（LCM低）和低置信度的真实目标（LCM高）
        score_maps = pred_probs * lcm_maps
        
        B, C, H, W = score_maps.size()
        pseudo_masks = torch.zeros_like(pred_probs)
        
        # 4. Top-K 筛选与区域生长
        for i in range(B):
            if self.k <= 0:
                continue
                
            # 展平处理
            flat_score = score_maps[i, 0].view(-1)
            # 防止 k 超过像素总数
            curr_k = min(self.k, flat_score.size(0))
            
            # 选取 Top-K 像素索引
            _, indices = torch.topk(flat_score, curr_k)
            
            # 生成点状 Mask
            mask_flat = torch.zeros_like(flat_score)
            mask_flat[indices] = 1.0
            mask_2d = mask_flat.view(H, W)
            
            # 区域生长 (Dilation): 将点扩展为小区域
            # 使用 MaxPool 实现膨胀操作
            mask_2d = mask_2d.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
            kernel_size = 2 * self.point_radius + 1
            dilated_mask = F.max_pool2d(
                mask_2d, kernel_size=kernel_size, stride=1, padding=self.point_radius
            )
            pseudo_masks[i] = dilated_mask.squeeze(0)

        return pseudo_masks.detach() # 伪标签不反传梯度

    def forward(self, student_preds, teacher_preds, raw_img):
        """
        Args:
            student_preds: 模型对'强增强'目标域图像的预测 (需要梯度)
            teacher_preds: 模型对'弱增强'目标域图像的预测 (用于生成伪标签，不需要梯度)
            raw_img: 原始图像 (用于计算 LCM 物理先验)
        """
        # 1. 使用 Weak Aug 预测 + LCM 生成伪标签
        with torch.no_grad():
            # 确保 teacher_preds 不传梯度
            pseudo_targets = self._generate_pseudo_mask(teacher_preds.detach(), raw_img)
        
        # 2. 对齐尺寸 (如果 student_preds 是下采样过的)
        if student_preds.shape[-2:] != pseudo_targets.shape[-2:]:
            student_preds = F.interpolate(student_preds, size=pseudo_targets.shape[-2:], 
                                          mode='bilinear', align_corners=False)

        # 3. 计算 Loss
        loss_bce = self.bce(student_preds, pseudo_targets)
        
        pred_sigmoid = torch.sigmoid(student_preds)
        intersection = (pred_sigmoid * pseudo_targets).sum(dim=(2,3))
        union = pred_sigmoid.sum(dim=(2,3)) + pseudo_targets.sum(dim=(2,3))
        loss_dice = 1 - (2. * intersection + 1e-5) / (union + 1e-5)
        
        total_loss = loss_bce + loss_dice.mean()
        
        return total_loss * self.loss_weight