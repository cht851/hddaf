import torch
import torch.nn as nn
import torch.utils.data as Data
import cv2
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc  # 核心修复点
from basicseg.test_model import Test_model
from basicseg.utils.yaml_options import parse_options, dict2str
from basicseg.utils.path_utils import *
from basicseg.data import build_dataset

def init_dataset(opt):
    test_opt = opt['dataset']['test']
    testset = build_dataset(test_opt)
    return testset

def init_dataloader(opt, testset):
    test_loader = Data.DataLoader(dataset=testset, 
                                   batch_size=opt['exp']['bs'],
                                   sampler=None, 
                                   num_workers=opt['exp'].get('nw', 8))
    return test_loader

def tensor2img(inp):
    inp = torch.sigmoid(inp) * 255.
    inp = inp.squeeze(1).cpu().numpy().astype(np.uint8)
    return inp

def save_batch_img(imgs, img_names, dire):
    for i in range(len(imgs)):
        img = imgs[i]
        img_name = img_names[i]
        img_path = os.path.join(dire, img_name)
        cv2.imwrite(img_path, img)

def main():
    opt, args = parse_options()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['exp']['device'])
    
    exp_name = opt['exp'].get('name', 'default_test')
    output_base_dir = os.path.join('test_outputs', exp_name)
    data_save_dir = os.path.join(output_base_dir, 'roc_and_scatter')
    os.makedirs(data_save_dir, exist_ok=True)
    
    img_save_dir = opt['exp'].get('save_dir', False)
    if img_save_dir and not os.path.exists(img_save_dir):
        os.makedirs(img_save_dir)

    # 初始化
    testset = init_dataset(opt)
    test_loader = init_dataloader(opt, testset)
    model = Test_model(opt)
    
    if opt.get('resume') and opt['resume'].get('net_path'):
        model.load_network(model.net, opt['resume']['net_path'])
        print(f'load pretrained network from: {opt["resume"]["net_path"]}')

    all_img_names = []
    model.net.eval()
    
    for idx, data in enumerate(tqdm(test_loader, desc="Testing")):
        img, label, img_name = data
        all_img_names.extend(img_name)
        
        with torch.no_grad():
            pred = model.test_one_iter((img, label))
            
        if img_save_dir:
            img_np = tensor2img(pred)
            save_batch_img(img_np, img_name, img_save_dir)

    # === 1. 处理 ROC 曲线 ===
    print("Computing global ROC curve...")
    all_preds, all_masks = model.get_roc_raw_data()
    
    if all_preds is not None:
        fpr, tpr, thresholds = roc_curve(all_masks, all_preds)
        roc_auc = auc(fpr, tpr)
        
        time_str = get_time_str()
        # 保存 CSV
        roc_df = pd.DataFrame({'False_Alarm_Rate': fpr, 'Detection_Probability': tpr, 'Threshold': thresholds})
        roc_csv_path = os.path.join(data_save_dir, f'roc_data_{time_str}.csv')
        roc_df.to_csv(roc_csv_path, index=False)
        
        # 绘图
        plt.figure(figsize=(8, 6), dpi=300)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.xscale('log') 
        plt.xlim([1e-6, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Alarm Rate (Fa)')
        plt.ylabel('Probability of Detection (Pd)')
        plt.title(f'ROC Curve: {exp_name}')
        plt.legend(loc="lower right")
        plt.grid(which='both', linestyle='--', alpha=0.5)
        
        roc_img_path = os.path.join(data_save_dir, f'roc_plot_{time_str}.png')
        plt.savefig(roc_img_path)
        plt.close()
        print(f"==> ROC plot saved to: {roc_img_path}")
    else:
        print("Error: No ROC data collected.")

    # === 2. 保存散点图数据 ===
    individual_stats = model.get_individual_data()
    export_list = []
    for name, stats in zip(all_img_names, individual_stats):
        export_list.append({'image_name': name, 'Pd': stats['Pd'], 'Fa': stats['Fa']})
    
    scatter_csv_path = os.path.join(data_save_dir, f'scatter_results_{get_time_str()}.csv')
    pd.DataFrame(export_list).to_csv(scatter_csv_path, index=False)
    print(f"==> Scatter data saved to: {scatter_csv_path}")

    # 打印全局指标
    test_mean_metric = model.get_mean_metric()
    print(f"\n[Final Results] mIoU: {test_mean_metric['iou']:.4f} | Pd: {test_mean_metric['Pd']:.4f} | Fa: {test_mean_metric['Fa']:.6f}")

if __name__ == '__main__':
    main()