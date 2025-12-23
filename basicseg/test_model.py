import torch
import torch.nn as nn
from basicseg.base_model import Base_model
from basicseg.metric import Binary_metric
from basicseg.metric import Binary_metric, ROC_Collector
import torch.nn.functional as F

class Test_model(Base_model):
    def __init__(self, opt):
        self.opt = opt
        self.init_model()

    def init_model(self):
        self.setup_net()
        self.metric = Binary_metric()
        self.roc_collector = ROC_Collector()

    def get_mean_metric(self, dist=False, reduction='mean'):
        if dist:
            return self.reduce_dict(self.metric.get_mean_result(), reduction)
        else:
            return self.dict_wrapper(self.metric.get_mean_result())

    # === 新增：获取单图数据接口 ===
    def get_individual_data(self):
        return self.metric.individual_results

    def get_roc_raw_data(self):
        return self.roc_collector.get_global_data()

    def test_one_iter(self, data):
        with torch.no_grad():
            img, mask = data
            img, mask = img.to(self.device), mask.to(self.device)
            # 获取原始 Logits
            pred = self.net(img)
            if isinstance(pred, (list, tuple)):
                pred = pred[0]
            
            # 更新常规指标 (阈值 0.5)
            self.metric.update(pred=pred, target=mask)
            # 更新 ROC 收集器 (保存原始 Sigmoid 概率)
            self.roc_collector.update(pred, mask)
            
            # 返回插值后的预测图供保存
            pred_upsampled = F.interpolate(pred, mask.shape[2:], mode='bilinear', align_corners=False)
            return pred_upsampled