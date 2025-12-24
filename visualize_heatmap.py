import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from basicseg.networks import build_network
from basicseg.utils.yaml_options import parse_options
from basicseg.data import build_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

def save_heatmap(image_tensor, pred_logits, save_path, alpha=0.5):
    """
    将预测概率图转换为热力图并与原图叠加
    image_tensor: (3, H, W) 归一化后的图像
    pred_logits: (1, H, W) 网络输出的未经过阈值的 Logits
    """
    # 1. 计算 Sigmoid 概率图
    prob_map = torch.sigmoid(pred_logits).squeeze().cpu().numpy() # (H, W)
    
    # 2. 反归一化原图
    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * 0.5 + 0.5) * 255.0 # 假设是 Normalize(0.5, 0.5)
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # 3. 生成伪彩色热力图
    # 将概率缩放到 0-255
    heatmap = (prob_map * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # 4. 叠加到原图上
    overlay = cv2.addWeighted(img_np, 1 - alpha, heatmap_color, alpha, 0)
    
    # 5. 保存结果
    cv2.imwrite(save_path, overlay)

def main():
    opt, args = parse_options()
    device = torch.device(f"cuda:{opt['exp']['device']}" if torch.cuda.is_available() else "cpu")

    # 加载模型
    net = build_network(opt['model']['net']).to(device)
    if opt.get('resume') and opt['resume'].get('net_path'):
        load_net = torch.load(opt['resume']['net_path'], map_location='cpu')
        if 'params' in load_net: load_net = load_net['params']
        net.load_state_dict(load_net, strict=False)
        print(f"==> Loaded: {opt['resume']['net_path']}")

    net.eval()

    # 准备数据集
    test_set = build_dataset(opt['dataset']['test'])
    loader = DataLoader(test_set, batch_size=1, shuffle=False)

    # 输出目录
    exp_name = opt['exp'].get('name', 'Heatmap')
    save_dir = os.path.join('test_outputs', exp_name, 'heatmaps')
    os.makedirs(save_dir, exist_ok=True)

    print("Generating heatmaps...")
    with torch.no_grad():
        for i, (img, mask, img_name) in enumerate(tqdm(loader)):
            img = img.to(device)
            # 获取预测结果
            # ResNetACM 返回 [out, out1...], feats
            preds = net(img)
            if isinstance(preds, (list, tuple)):
                pred_logits = preds[0]
            else:
                pred_logits = preds
            
            # 缩放到原图大小
            pred_logits = F.interpolate(pred_logits, size=img.shape[2:], mode='bilinear', align_corners=False)
            
            save_path = os.path.join(save_dir, img_name[0])
            save_heatmap(img.squeeze(), pred_logits.squeeze(0), save_path)

if __name__ == '__main__':
    main()