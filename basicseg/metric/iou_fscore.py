import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

class Binary_metric():
    'calculate fscore and iou'
    def __init__(self, thr=0.5):
        self.mean_reset()
        self.norm_reset()
        self.thr = thr
        self.cnt = 0
        # === 新增：用于存储单图 Pd-Fa 的列表 ===
        self.individual_results = [] 

    def mean_reset(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

    def norm_reset(self):
        self.norm_metric = {'precision':0., 'recall':0., 'fscore':0., 'iou':0., 'Pd':0., 'Fa':0.}
        self.cnt = 0.
        # === 新增：重置时也清空单图记录 ===
        self.individual_results = [] 

    def update(self, pred, target):
        pred = pred.detach().clone()
        target = target.detach().clone()
        if torch.max(pred) > 1.1:
            pred = torch.sigmoid(pred)
        pred[pred >= self.thr] = 1
        pred[pred < self.thr] = 0
        
        # 计算当前 batch 中每张图的指标
        self.cur_tp = torch.sum((pred == target) * target, dim=(1,2,3))
        self.cur_tn = torch.sum((pred == target) * (1 - target), dim=(1,2,3))
        self.cur_fp = torch.sum((pred != target) * pred, dim=(1,2,3))
        self.cur_fn = torch.sum((pred != target) * (1 - pred), dim=(1,2,3))
        
        # === 新增：记录 batch 内每张图的 Pd 和 Fa ===
        eps = 1e-6
        pd_batch = self.cur_tp / (self.cur_tp + self.cur_fn + eps)
        total_pixels = self.cur_tp + self.cur_tn + self.cur_fp + self.cur_fn
        fa_batch = self.cur_fp / (total_pixels + eps)
        
        for p, f in zip(pd_batch, fa_batch):
            self.individual_results.append({'Pd': p.item(), 'Fa': f.item()})
        # ===============================================

        self.tp += self.cur_tp.sum()
        self.tn += self.cur_tn.sum()
        self.fp += self.cur_fp.sum()
        self.fn += self.cur_fn.sum()
        
        norm_result = self.norm_compute()
        for k in self.norm_metric.keys():
            self.norm_metric[k] += norm_result[k]
        self.cnt += pred.shape[0]

    def get_mean_result(self):
        mean_metric = self.mean_compute()
        self.mean_reset()
        return mean_metric

    def get_norm_result(self):
        for k,v in self.norm_metric.items():
            self.norm_metric[k] /= self.cnt
        norm_metric = deepcopy(self.norm_metric)
        self.norm_reset()
        return norm_metric

    def norm_compute(self):
        eps = 1e-6
        precision = (self.cur_tp / (self.cur_tp + self.cur_fp + eps)).sum()
        recall = (self.cur_tp / (self.cur_tp + self.cur_fn + eps)).sum()
        fscore = (2 * precision * recall / (precision + recall + eps)).sum()
        iou = (self.cur_tp / (self.cur_tp + self.cur_fn + self.cur_fp + eps)).sum()
        Pd = recall 
        total_pixels = self.cur_tp + self.cur_tn + self.cur_fp + self.cur_fn
        Fa = (self.cur_fp / (total_pixels + eps)).sum()
        return {"precision":precision, "recall":recall, "fscore":fscore, "iou":iou, "Pd": Pd, "Fa": Fa}

    def mean_compute(self):
        eps = 1e-6
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        fscore = 2 * precision * recall / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fn + self.fp + eps)
        Pd = recall
        total_pixels = self.tp + self.tn + self.fp + self.fn
        Fa = self.fp / (total_pixels + eps)
        return {"precision":precision, "recall":recall, "fscore":fscore, "iou":iou, "Pd": Pd, "Fa": Fa}

class ROC_Collector():
    def __init__(self):
        self.reset()

    def reset(self):
        self.all_preds = []
        self.all_masks = []

    def update(self, pred, target):
        """
        收集预测概率和真实标签
        为了节省内存，我们只保留目标像素和部分背景像素的采样点
        """
        pred = torch.sigmoid(pred).detach().cpu().numpy().flatten()
        target = target.detach().cpu().numpy().flatten()
        
        # 为了计算 ROC，我们不需要保存所有背景像素（背景点极多）
        # 这里的策略：保留所有前景点(target==1)，并随机采样相同数量或固定比例的背景点
        pos_indices = np.where(target > 0.5)[0]
        neg_indices = np.where(target <= 0.5)[0]
        
        # 采样背景点：采样 10% 的背景点通常足够描绘 ROC
        if len(neg_indices) > 0:
            sample_size = int(len(neg_indices) * 0.1)
            neg_indices = np.random.choice(neg_indices, sample_size, replace=False)
        
        keep_indices = np.concatenate([pos_indices, neg_indices])
        
        self.all_preds.append(pred[keep_indices])
        self.all_masks.append(target[keep_indices].astype(np.uint8))

    def get_global_data(self):
        if len(self.all_preds) == 0:
            return None, None
        return np.concatenate(self.all_preds), np.concatenate(self.all_masks)