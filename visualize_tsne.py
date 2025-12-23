import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm
import os
import pandas as pd

from basicseg.networks import build_network
from basicseg.data import build_dataset
from basicseg.utils.yaml_options import parse_options
from torch.utils.data import DataLoader
from basicseg.utils.path_utils import get_time_str, make_dir

def extract_features(model, loader, device, desc="Extracting"):
    model.eval()
    features_list = []
    with torch.no_grad():
        for data in tqdm(loader, desc=desc):
            img = data[0].to(device)
            # 调用 ResNetACM 的 forward，获取 [preds], [feats]
            # 根据 resnet_acm.py，feats 是 [c3, c4]
            _, feats = model(img, return_feats=True)
            
            # 提取最深层特征 c4，形状通常为 (B, 512, H/32, W/32)
            c4_feat = feats[-1] 
            
            # 全局平均池化 (GAP): 将 (B, 512, H', W') 转换为 (B, 512) 特征向量
            gap_feat = torch.mean(c4_feat, dim=(2, 3))
            features_list.append(gap_feat.cpu().numpy())
            
    return np.concatenate(features_list, axis=0)

def main():
    # 1. 解析配置
    opt, args = parse_options()
    device = torch.device(f"cuda:{opt['exp']['device']}" if torch.cuda.is_available() else "cpu")

    # 2. 创建输出目录
    exp_name = opt['exp'].get('name', 'tsne_viz')
    timestamp = get_time_str()
    save_dir = os.path.join('test_outputs', exp_name, f'tsne_{timestamp}')
    os.makedirs(save_dir, exist_ok=True)

    # 3. 初始化并加载模型参数
    print(f"==> Building network: {opt['model']['net']['type']}")
    net = build_network(opt['model']['net']).to(device)
    
    if opt.get('resume') and opt['resume'].get('net_path'):
        load_path = opt['resume']['net_path']
        print(f"==> Loading parameters from {load_path}")
        checkpoint = torch.load(load_path, map_location='cpu')
        # 处理可能存在的 'module.' 前缀或 OrderedDict 封装
        if 'params' in checkpoint: checkpoint = checkpoint['params']
        net.load_state_dict(checkpoint, strict=False)
    else:
        print("Warning: No model parameters loaded. Visualizing random initialization.")

    # 4. 准备源域和目标域数据加载器
    src_set = build_dataset(opt['dataset']['source'])
    tgt_set = build_dataset(opt['dataset']['target'])
    
    # 建议 batch_size 不要太大，shuffle=False 方便对应
    src_loader = DataLoader(src_set, batch_size=opt['exp'].get('bs', 4), shuffle=False, num_workers=4)
    tgt_loader = DataLoader(tgt_set, batch_size=opt['exp'].get('bs', 4), shuffle=False, num_workers=4)

    # 5. 提取特征向量
    feat_src = extract_features(net, src_loader, device, desc="Source Domain")
    feat_tgt = extract_features(net, tgt_loader, device, desc="Target Domain")

    # 6. 数据合并与标签准备
    all_feats = np.concatenate([feat_src, feat_tgt], axis=0)
    labels = np.concatenate([
        np.zeros(len(feat_src)), # 源域标记为 0
        np.ones(len(feat_tgt))   # 目标域标记为 1
    ])

    # 7. 运行 t-SNE 降维
    print(f"==> Running t-SNE on {all_feats.shape[0]} samples (Dim: {all_feats.shape[1]})...")
    tsne = TSNE(
        n_components=2, 
        perplexity=opt['exp'].get('perplexity', 30), 
        n_iter=1000, 
        random_state=42,
        init='pca'
    )
    X_2d = tsne.fit_transform(all_feats)

    # 8. 保存原始画图数据 (供后续微调或用 Origin 画图)
    data_to_save = {
        'x': X_2d[:, 0],
        'y': X_2d[:, 1],
        'label': labels
    }
    df = pd.DataFrame(data_to_save)
    csv_path = os.path.join(save_dir, 'tsne_coordinates.csv')
    df.to_csv(csv_path, index=False)
    print(f"==> Raw coordinates saved to: {csv_path}")

    # 9. 绘制对比图
    plt.figure(figsize=(10, 8), dpi=300)
    # 源域：蓝色点
    plt.scatter(X_2d[labels==0, 0], X_2d[labels==0, 1], 
                c='royalblue', label='Source (Simulated)', alpha=0.6, s=20)
    # 目标域：红色点
    plt.scatter(X_2d[labels==1, 0], X_2d[labels==1, 1], 
                c='crimson', label='Target (Real)', alpha=0.6, s=20)
    
    plt.legend(loc='best', fontsize=12)
    plt.title(f"t-SNE Feature Alignment: {exp_name}", fontsize=15)
    plt.grid(True, linestyle='--', alpha=0.3)
    
    # 保存图像
    img_path = os.path.join(save_dir, 'tsne_plot.png')
    plt.savefig(img_path, bbox_inches='tight')
    plt.close()
    
    print(f"\n" + "="*30)
    print(f"SUCCESS: t-SNE plot saved to {img_path}")
    print("="*30)

if __name__ == '__main__':
    main()