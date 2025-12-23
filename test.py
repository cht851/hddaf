import torch
import torch.nn as nn
import torch.utils.data as Data
import cv2
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
from basicseg.test_model import Test_model
from basicseg.utils.yaml_options import parse_options, dict2str
from basicseg.utils.path_utils import *
from basicseg.data import build_dataset

# === 基础初始化函数 ===
def init_dataset(opt):
    """初始化测试数据集"""
    test_opt = opt['dataset']['test']
    testset = build_dataset(test_opt)
    return testset

def init_dataloader(opt, testset):
    """初始化数据加载器"""
    test_loader = Data.DataLoader(dataset=testset, 
                                   batch_size=opt['exp']['bs'],
                                   sampler=None, 
                                   num_workers=opt['exp'].get('nw', 8))
    return test_loader

def tensor2img(inp):
    """将预测张量转换为可视化图像"""
    inp = torch.sigmoid(inp) * 255.
    inp = inp.squeeze(1).cpu().numpy().astype(np.uint8)
    return inp

def save_batch_img(imgs, img_names, dire):
    """保存预测结果图"""
    for i in range(len(imgs)):
        img = imgs[i]
        img_name = img_names[i]
        img_path = os.path.join(dire, img_name)
        cv2.imwrite(img_path, img)

# === 1. 核心修改：使用蓝色线条并将 Label 设为当前实验名 ===
def draw_standard_roc(all_masks, all_preds, data_save_dir, time_str, exp_name):
    """
    参考典型 IRSTD 论文坐标系绘制 ROC 曲线。
    横坐标单位设为 10^-3，线条改为蓝色，Label 改为实验名。
    """
    fpr, tpr, thresholds = roc_curve(all_masks, all_preds)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6), dpi=300)
    
    # 将 FPR 缩放到 10^-3 级别
    fpr_scaled = fpr * 1e3 
    
    # --- 修改处：颜色设为蓝色 'blue'，label 使用传入的 exp_name ---
    plt.plot(fpr_scaled, tpr, color='blue', lw=2, label=f'{exp_name} (AUC = {roc_auc:.4f})')
    
    # 坐标轴限制：显示极低虚警区间 [0, 1x10^-3]
    plt.xlim([0, 1.0]) 
    plt.ylim([0, 1.05])
    
    # 设置刻度
    plt.xticks(np.arange(0, 1.1, 0.1))
    plt.yticks(np.arange(0, 1.1, 0.1))
    
    # 标注
    plt.xlabel('False Alarm Rate ($10^{-3}$)', fontsize=12)
    plt.ylabel('Probability of Detection ($P_d$)', fontsize=12)
    plt.title(f'ROC Curve: {exp_name}', fontsize=14)
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend(loc="lower right")
    
    img_path = os.path.join(data_save_dir, f'roc_standard_{time_str}.png')
    plt.savefig(img_path, bbox_inches='tight')
    plt.close()

    # 保存原始 CSV 数据
    roc_df = pd.DataFrame({'Fa': fpr, 'Pd': tpr, 'Threshold': thresholds})
    roc_df.to_csv(os.path.join(data_save_dir, f'roc_data_{time_str}.csv'), index=False)
    return roc_auc

# === 2. 散点图绘制函数 (保持对数轴以观察全样本分布) ===
def draw_log_scatter_plot(individual_results, save_path, exp_name):
    """绘制每张图片的 Pd-Fa 分布散点图"""
    fas = [s['Fa'] for s in individual_results]
    pds = [s['Pd'] for s in individual_results]

    plt.figure(figsize=(8, 6), dpi=300)
    plt.scatter(fas, pds, c='red', alpha=0.5, s=20, label='Test Samples')
    plt.xscale('log')
    plt.xlim([1e-7, 1.0]) 
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Alarm Rate (Fa) - Log Scale', fontsize=11)
    plt.ylabel('Probability of Detection (Pd)', fontsize=11)
    plt.title(f'Sample Distribution: {exp_name}')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def main():
    opt, args = parse_options() #
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['exp']['device'])
    
    # 获取当前实验名称
    exp_name = opt['exp'].get('name', 'default_test')
    output_base_dir = os.path.join('test_outputs', exp_name)
    data_save_dir = os.path.join(output_base_dir, 'roc_and_scatter')
    os.makedirs(data_save_dir, exist_ok=True)
    
    img_save_dir = opt['exp'].get('save_dir', False)
    if img_save_dir and not os.path.exists(img_save_dir):
        os.makedirs(img_save_dir)

    # 初始化模型与数据
    testset = init_dataset(opt)
    test_loader = init_dataloader(opt, testset)
    model = Test_model(opt) #
    
    # 加载权重
    if opt.get('resume') and opt['resume'].get('net_path'):
        model.load_network(model.net, opt['resume']['net_path'])
        print(f'load pretrained network from: {opt["resume"]["net_path"]}')

    all_img_names = []
    model.net.eval()
    
    # 推理并收集数据
    for idx, data in enumerate(tqdm(test_loader, desc="Testing")):
        img, label, img_name = data
        all_img_names.extend(img_name)
        with torch.no_grad():
            # 同时更新常规指标和 ROC 采样点
            pred = model.test_one_iter((img, label))
        if img_save_dir:
            img_np = tensor2img(pred)
            save_batch_img(img_np, img_name, img_save_dir)

    time_str = get_time_str() #

    # 绘制蓝色线条的 ROC
    print("Computing global ROC curve (Standard IRSTD Scale)...")
    all_preds, all_masks = model.get_roc_raw_data()
    roc_auc = 0
    if all_preds is not None:
        roc_auc = draw_standard_roc(all_masks, all_preds, data_save_dir, time_str, exp_name)

    # 绘制散点图
    individual_results = model.get_individual_data()
    if individual_results:
        scatter_img_path = os.path.join(data_save_dir, f'scatter_plot_log_{time_str}.png')
        draw_log_scatter_plot(individual_results, scatter_img_path, exp_name)
        
        export_list = []
        for name, stats in zip(all_img_names, individual_results):
            export_list.append({'image_name': name, 'Pd': stats['Pd'], 'Fa': stats['Fa']})
        pd.DataFrame(export_list).to_csv(os.path.join(data_save_dir, f'scatter_results_{time_str}.csv'), index=False)
        print(f"==> All visualizations saved to: {data_save_dir}")

    # 打印结果
    test_mean_metric = model.get_mean_metric() #
    print(f"\n[Final Results] mIoU: {test_mean_metric['iou']:.4f} | Pd: {test_mean_metric['Pd']:.4f} | Fa: {test_mean_metric['Fa']:.6f} | AUC: {roc_auc:.4f}")

if __name__ == '__main__':
    main()