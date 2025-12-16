import torch
import torch.nn as nn
from basicseg.seg_model import Seg_model
from basicseg.networks import build_network
import torch.nn.functional as F

class DASeg_model(Seg_model):
    def __init__(self, opt):
        self.opt = opt
        # 获取 ADDA 模式标志
        self.is_adda = self.opt['model'].get('adda', False)
        
        # [兼容性修复] 映射 dataset 键，防止 Base_model 报错
        if 'train' not in self.opt['dataset'] and 'source' in self.opt['dataset']:
            self.opt['dataset']['train'] = self.opt['dataset']['source']
        
        # 1. 初始化主网络 (Target Network in ADDA / Shared Network in DANN)
        self.setup_net()
        self.setup_optimizer()
        self.setup_loss()
        
        # [关键修复] 初始化时清空 Loss 字典，移除未使用的浮点数键值
        self.epoch_loss = {}
        self.batch_loss = {}
        
        # 将所有 Loss 模块移动到 GPU (特别是 AdvLoss 含参网络)
        for loss_name, loss_module in self.loss_fn.items():
            loss_module.to(self.device)

        self.setup_metric()
        self.setup_lr_schduler()
        
        # 2. [ADDA 核心] 初始化并冻结 Source Network
        if self.is_adda:
            print("==> [ADDA Mode] Initializing fixed Source Network...")
            # 构建一个与主网络结构完全相同的 Source Network
            self.net_source = build_network(self.opt['model']['net']).to(self.device)
            
            # 加载预训练权重 (从 resume 路径)
            if opt.get('resume') and opt['resume'].get('net_path'):
                print(f"==> [ADDA] Loading Source Net weights from {opt['resume']['net_path']}")
                self.load_network(self.net_source, opt['resume']['net_path'], strict=False)
            
            # 彻底冻结 Source Network
            self.net_source.eval()
            for param in self.net_source.parameters():
                param.requires_grad = False
        else:
            self.net_source = None

        # 3. 冻结策略 (冻结浅层以防止过拟合)
        self.freeze_shallow_layers()
        
        # 4. 判别器优化器 (AdvLoss 独有)
        if 'AdvLoss' in self.loss_fn:
            self.adv_module = self.loss_fn['AdvLoss']
            self.optim_D = torch.optim.Adam(
                self.adv_module.parameters(), 
                lr=opt['model']['optim'].get('lr_d', 1e-4),
                betas=(0.9, 0.999)
            )
        else:
            # 如果不使用 AdvLoss (例如纯 Copy-Paste 方案)，此处可忽略
            pass

    def setup_optimizer(self):
        """
        配置分层学习率：Backbone 学习率通常低于 Decoder
        """
        opt_optim = self.opt['model']['optim']
        optim_type = opt_optim.get('type', 'AdamW')
        backbone_lr = opt_optim.get('backbone_lr', 1e-4)
        decoder_lr = opt_optim.get('decoder_lr', 1e-3)
        weight_decay = opt_optim.get('weight_decay', 1e-4)
        
        print(f"==> Setting up optimizer with Backbone LR: {backbone_lr}, Decoder LR: {decoder_lr}")

        if hasattr(self.net, 'module'):
            net = self.net.module
        else:
            net = self.net
            
        if hasattr(net, 'encoder'):
            backbone_ids = list(map(id, net.encoder.parameters()))
            backbone_params = filter(lambda p: p.requires_grad, net.encoder.parameters())
            decoder_params = filter(lambda p: id(p) not in backbone_ids and p.requires_grad, net.parameters())
        else:
            print("Warning: Network does not have 'encoder' attribute. Using decoder_lr for all.")
            backbone_params = []
            decoder_params = filter(lambda p: p.requires_grad, net.parameters())

        params_list = [
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': decoder_params, 'lr': decoder_lr}
        ]
        
        if optim_type == 'AdamW':
            self.optim = torch.optim.AdamW(params_list, weight_decay=weight_decay)
        elif optim_type == 'SGD':
            self.optim = torch.optim.SGD(params_list, momentum=0.9, weight_decay=weight_decay)
        else:
            raise NotImplementedError(f'Optimizer type {optim_type} not implemented')
            
        self.init_lr = decoder_lr 

    def freeze_shallow_layers(self):
        """
        冻结 Layer 1-2 和所有 BN 层，防止 Target 域噪声破坏预训练特征
        """
        print("==> Freezing Shallow Layers (Layer 1-2) & All BN layers...")
        if hasattr(self.net, 'module'):
            encoder = self.net.module.encoder
            net = self.net.module
        else:
            encoder = self.net.encoder
            net = self.net
            
        # 1. 冻结浅层权重
        count = 0
        for name, param in encoder.named_parameters():
            if any(x in name for x in ['conv1', 'bn1', 'layer1', 'layer2']):
                param.requires_grad = False
                count += 1
        
        # 2. 冻结所有 BN 层的统计量 (Running Stats)
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval() # 设为 eval 模式，停止更新 running_mean/var
                
        print(f"==> Frozen {count} parameters and switched BN to eval mode.")

    def reset_epoch_loss(self):
        self.epoch_loss = {}

    def reset_batch_loss(self):
        self.batch_loss = {}

    def optimize_one_iter(self, source_data, target_data):
        # 1. 解包 Source 数据
        img_s, mask_s = source_data
        
        # 2. 解包 Target 数据
        if len(target_data) == 2:
            img_t, _ = target_data 
        elif len(target_data) == 3:
            img_t, _, _ = target_data 
        else:
            raise ValueError(f"Target data returns {len(target_data)} values.")

        # 3. 反归一化 Target Img (用于 STLoss 的 LCM 计算)
        img_t_raw = img_t * 0.5 + 0.5
        img_t_raw = torch.clamp(img_t_raw, 0, 1)

        img_s, mask_s = img_s.to(self.device), mask_s.to(self.device)
        img_t, img_t_raw = img_t.to(self.device), img_t_raw.to(self.device)

        total_loss = torch.tensor(0.0, device=self.device)

        # ============================================================
        # 分支逻辑：ADDA 模式 vs 标准 DA 模式
        # ============================================================
        
        if self.is_adda:
            # --- [ADDA 训练逻辑] ---
            
            # 1. Source Feature (固定网络，不传梯度)
            with torch.no_grad():
                self.net_source.eval()
                _, feats_s = self.net_source(img_s, return_feats=True)
            
            # 2. Target Feature (可训练网络，需要梯度)
            # ADDA 模式下，self.net 是 Target Network
            _, feats_t = self.net(img_t, return_feats=True)
            
            # 3. 计算 AdvLoss (Align Target Feats to Source Feats)
            if 'AdvLoss' in self.loss_fn:
                self.optim_D.zero_grad()
                
                # AdvLoss 内部使用 GRL
                # feats_s 是固定的，feats_t 是需要更新的
                # 通过 GRL，self.net 会尝试生成让判别器无法区分的特征
                l_adv = self.loss_fn['AdvLoss'](feats_s, feats_t)
                
                # 获取权重
                w_adv = self.loss_weight.get('AdvLoss', 1.0)
                if isinstance(w_adv, list): w_adv = w_adv[0]
                loss_adv = l_adv * w_adv
                
                total_loss += loss_adv
                self.epoch_loss['loss_adv'] = self.epoch_loss.get('loss_adv', 0) + loss_adv.detach()
            
            # 为了兼容 Metric 记录 (显示 Source 域性能作为参考)，计算一次预测
            with torch.no_grad():
                preds_s = self.net_source(img_s)

        else:
            # --- [标准 DA / Stage 2 逻辑] (DANN, Ours) ---
            
            # 1. Forward (Source)
            preds_s, feats_s = self.net(img_s, return_feats=True)
            
            # 2. Forward (Target)
            preds_t, feats_t = self.net(img_t, return_feats=True)
            
            # 3. MC Dropout 不确定性估计 (仅在开启 STLoss 时计算)
            uncertainty_map = None
            if 'STLoss' in self.loss_fn:
                with torch.no_grad():
                    self.net.train() # 强制开启 Dropout
                    mc_preds = []
                    for _ in range(3): # 采样 3 次
                        out = self.net(img_t)
                        if isinstance(out, (list, tuple)): out = out[0]
                        mc_preds.append(torch.sigmoid(out))
                    
                    pred_var = torch.stack(mc_preds).var(dim=0)
                    uncertainty_map = pred_var / (pred_var.max() + 1e-6)
                    
                    # 恢复状态 (虽然 optimize 默认是 train 模式，但为了保险)
                    self.net.train()

            # 4. Loss Calculation
            
            # (A) Task Loss (Source)
            loss_seg = torch.tensor(0.0, device=self.device)
            weights = [1.0, 0.5, 0.25, 0.125, 0.0625]
            if not isinstance(preds_s, (list, tuple)): preds_s = [preds_s]
            
            def get_layer_weight(loss_name, idx):
                ws = self.loss_weight.get(loss_name, 1.0)
                if isinstance(ws, (list, tuple)):
                    return ws[idx] if idx < len(ws) else ws[-1]
                return ws

            for i, pred in enumerate(preds_s):
                pred = F.interpolate(pred, mask_s.shape[2:], mode='bilinear', align_corners=False)
                w = weights[i] if i < len(weights) else 0.1
                
                if 'Iou_loss' in self.loss_fn: 
                    l = self.loss_fn['Iou_loss'](pred, mask_s)
                    loss_seg += l * w * get_layer_weight('Iou_loss', i)
                if 'Bce_loss' in self.loss_fn: 
                    l = self.loss_fn['Bce_loss'](pred, mask_s)
                    loss_seg += l * w * get_layer_weight('Bce_loss', i)
            
            total_loss += loss_seg
            self.epoch_loss['loss_seg'] = self.epoch_loss.get('loss_seg', 0) + loss_seg.detach()

            # (B) CCA Loss
            if 'CCALoss' in self.loss_fn:
                l_cca = self.loss_fn['CCALoss'](feats_s, feats_t)
                w_cca = self.loss_weight.get('CCALoss', 1.0)
                if isinstance(w_cca, list): w_cca = w_cca[0]
                loss_cca = l_cca * w_cca
                total_loss += loss_cca
                self.epoch_loss['loss_cca'] = self.epoch_loss.get('loss_cca', 0) + loss_cca.detach()

            # (C) Adv Loss
            if 'AdvLoss' in self.loss_fn:
                self.optim_D.zero_grad()
                l_adv = self.loss_fn['AdvLoss'](feats_s, feats_t)
                w_adv = self.loss_weight.get('AdvLoss', 1.0)
                if isinstance(w_adv, list): w_adv = w_adv[0]
                loss_adv = l_adv * w_adv
                total_loss += loss_adv
                self.epoch_loss['loss_adv'] = self.epoch_loss.get('loss_adv', 0) + loss_adv.detach()

            # (D) ST Loss (Uncertainty-Aware)
            if 'STLoss' in self.loss_fn:
                main_pred_t = preds_t[0]
                if main_pred_t.shape[2:] != img_t.shape[2:]:
                    main_pred_t = F.interpolate(main_pred_t, img_t.shape[2:], mode='bilinear', align_corners=False)
                
                l_st = self.loss_fn['STLoss'](main_pred_t, main_pred_t, img_t_raw, uncertainty_map)
                w_st = self.loss_weight.get('STLoss', 1.0)
                if isinstance(w_st, list): w_st = w_st[0]
                loss_st = l_st * w_st
                total_loss += loss_st
                self.epoch_loss['loss_st'] = self.epoch_loss.get('loss_st', 0) + loss_st.detach()

        # ----------------------------------------------------
        # Backward & Update
        # ----------------------------------------------------
        self.optim.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=10.0)
        self.optim.step()
        
        if 'AdvLoss' in self.loss_fn:
            self.optim_D.step()
            
        # 8. Metric (Use Source predictions for basic monitoring)
        with torch.no_grad():
            if isinstance(preds_s, (list, tuple)): preds_s = preds_s[0]
            final_pred = F.interpolate(preds_s, mask_s.shape[2:], mode='bilinear', align_corners=False)
            self.metric.update(pred=final_pred, target=mask_s)

    def test_one_iter(self, data):
        # 1. 解包数据
        if len(data) == 3:
            img, mask, _ = data
        else:
            img, mask = data
            
        img = img.to(self.device)
        mask = mask.to(self.device)
        
        with torch.no_grad():
            # 2. 前向传播
            # 无论是 ADDA 还是普通 DA，推理时都只用 self.net
            preds = self.net(img)
            if not isinstance(preds, (list, tuple)): preds = [preds]
            
            # 3. 计算 Task Loss (仅用于日志)
            loss_seg = torch.tensor(0.0, device=self.device)
            weights = [1.0, 0.5, 0.25, 0.125, 0.0625]
            
            def get_layer_weight(loss_name, idx):
                ws = self.loss_weight.get(loss_name, 1.0)
                if isinstance(ws, (list, tuple)):
                    return ws[idx] if idx < len(ws) else ws[-1]
                return ws

            for i, pred in enumerate(preds):
                pred = F.interpolate(pred, mask.shape[2:], mode='bilinear', align_corners=False)
                w = weights[i] if i < len(weights) else 0.1
                
                if 'Iou_loss' in self.loss_fn: 
                    l = self.loss_fn['Iou_loss'](pred, mask)
                    loss_seg += l * w * get_layer_weight('Iou_loss', i)
                if 'Bce_loss' in self.loss_fn: 
                    l = self.loss_fn['Bce_loss'](pred, mask)
                    loss_seg += l * w * get_layer_weight('Bce_loss', i)
            
            # 4. 更新 epoch_loss
            self.epoch_loss['loss_seg'] = self.epoch_loss.get('loss_seg', 0) + loss_seg.detach()
            
            # 5. 更新 Metric
            main_pred = preds[0]
            main_pred = F.interpolate(main_pred, mask.shape[2:], mode='bilinear', align_corners=False)
            self.metric.update(pred=main_pred, target=mask)