import time
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.utils.data as Data
import os
import logging
import random
import copy
import numpy as np
from tqdm import tqdm

try:
    from basicseg.da_seg_model import DASeg_model
except ImportError:
    print("Error: DASeg_model not found. Please ensure it is implemented as requested.")
    exit(1)

from basicseg.utils.yaml_options import parse_options, dict2str
from basicseg.utils.path_utils import *
from basicseg.utils.logger import get_root_logger, init_tb_logger, get_env_info, MessageLogger
from basicseg.data import build_dataset

def set_seed(seed, cuda_deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if cuda_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

def init_exp(opt, args):
    exp_name = opt['exp'].get('name')
    if not exp_name:
        exp_name = os.path.basename(args.opt[:-4])
        opt['exp']['name'] = exp_name
    exp_root = make_exp_root(os.path.join('experiment', exp_name))
    opt['exp']['exp_root'] = exp_root
    log_file = os.path.join(exp_root, f'train_{exp_name}_{get_time_str()}.log')
    logger = get_root_logger(logger_name='basicseg', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))
    tb_logger = init_tb_logger(log_dir = os.path.join(exp_root, 'tb_log'))
    return logger, tb_logger

def init_dataset(opt):
    # Stage 2 需要同时加载 Source 和 Target 数据集
    source_opt = opt['dataset']['source']
    target_opt = opt['dataset']['target']
    test_opt = opt['dataset']['test']
    
    source_set = build_dataset(source_opt)
    target_set = build_dataset(target_opt)
    test_set = build_dataset(test_opt)
    
    return source_set, target_set, test_set

def init_dataloader(opt, source_set, target_set, test_set):
    if opt['exp'].get('dist', False):
        sampler_s = Data.DistributedSampler(source_set)
        sampler_t = Data.DistributedSampler(target_set)
    else:
        sampler_s = None
        sampler_t = None
        
    loader_s = Data.DataLoader(dataset=source_set, batch_size=opt['exp']['bs'],
                               sampler=sampler_s, num_workers=opt['exp'].get('nw', 8),
                               drop_last=True, shuffle=(sampler_s is None))
    
    loader_t = Data.DataLoader(dataset=target_set, batch_size=opt['exp']['bs'],
                               sampler=sampler_t, num_workers=opt['exp'].get('nw', 8),
                               drop_last=True, shuffle=(sampler_t is None))
                               
    loader_test = Data.DataLoader(dataset=test_set, batch_size=1, # 测试通常 BS=1
                                  sampler=None, num_workers=opt['exp'].get('nw', 4),
                                  shuffle=False)
                                  
    return loader_s, loader_t, loader_test

def main():
    opt, args = parse_options()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt['exp']['device'])
    
    # 分布式设置
    if isinstance(opt['exp']['device'], int) or (isinstance(opt['exp']['device'], str) and ',' not in opt['exp']['device']):
        opt['exp']['dist'] = False
        cur_rank = 0
        total_device = 1
        opt['exp']['num_devices'] = total_device
    else:
        opt['exp']['dist'] = True
        dist.init_process_group(backend='nccl')
        total_device = len(opt['exp']['device'].split(','))
        opt['exp']['num_devices'] = total_device
        cur_rank = dist.get_rank()

    # 初始化数据集
    source_set, target_set, test_set = init_dataset(opt)
    loader_s, loader_t, loader_test = init_dataloader(opt, source_set, target_set, test_set)

    # 初始化实验环境
    total_epochs = opt['exp']['total_epochs']
    # Iteration数取两个数据集中较大的那个或较小的那个，通常取较小的以保证配对，或者循环取
    # 这里采用 zip 方式，取决于较短的数据集
    iters_per_epoch = min(len(loader_s), len(loader_t))
    total_iters = total_epochs * iters_per_epoch
    opt['exp']['total_iters'] = total_iters
    
    save_interval = opt['exp']['save_interval']
    test_interval = opt['exp']['test_interval']
    
    logger, tb_logger = init_exp(opt, args)
    set_seed(cur_rank + 42) # Stage 2 seed
    
    # 初始化 Stage 2 模型 (DASeg_model)
    # 注意：这里假设 DASeg_model 会在其 __init__ 中处理 model['optim'] 中的 backbone_lr/decoder_lr 逻辑
    model = DASeg_model(opt)
    
    cur_iter = 0
    cur_epoch = 1
    
    # 加载 Stage 1 权重
    if opt.get('resume') and opt['resume'].get('net_path'):
        # 假设 DASeg_model 继承自 Base_model，有 load_network 方法
        model.load_network(model.net, opt['resume']['net_path'], strict=False)
        logger.info(f'Loaded Stage 1 pretrained weights from: {opt["resume"]["net_path"]}')
        
        # 冻结浅层逻辑通常在 load 后处理，或者在 DASeg_model 初始化时处理
        # 假设 DASeg_model 内部会读取 opt['model']['freeze_shallow'] 并处理
    
    msg_logger = MessageLogger(opt, start_epoch=cur_epoch, tb_logger=tb_logger)
    
    logger.info("Start Stage 2 Training (Domain Adaptation)...")
    
    for epoch in range(cur_epoch, total_epochs + 1):
        if opt['exp']['dist']:
            loader_s.sampler.set_epoch(epoch)
            loader_t.sampler.set_epoch(epoch)
            
        epoch_st_time = time.time()
        
        model.model_to_train()
        
        # 双流数据加载
        # zip 可能会丢弃较长数据集的多余数据，如果需要遍历所有数据需使用 itertools.zip_longest
        # 这里为简单起见使用 zip
        pbar = tqdm(zip(loader_s, loader_t), total=iters_per_epoch, desc=f"Epoch {epoch}", disable=(cur_rank!=0))
        
        for idx, (data_s, data_t) in enumerate(pbar):
            cur_iter += 1
            model.update_learning_rate(cur_iter, idx)
            
            # 核心优化步骤：同时传入源域和目标域数据
            # 假设 optimize_one_iter 内部计算 SegLoss, AdvLoss, CCALoss, STLoss 并反向传播
            model.optimize_one_iter(data_s, data_t)
            
        epoch_time = time.time() - epoch_st_time
        
        # 日志记录
        log_vars = {'epoch': epoch}
        log_vars.update({'lrs': model.get_current_learning_rate()})
        log_vars.update({'time': epoch_time})
        # 假设 DASeg_model 聚合了所有 DA 相关的 loss
        log_vars.update({'train_loss': model.get_epoch_loss(opt['exp']['dist'], 'sum')})
        # Stage 2 训练时的指标通常还是源域的 metric (因为只有源域有真值)
        # 或者如果有部分 Target 真值也可以计算
        log_vars.update({'train_mean_metric': model.get_mean_metric(opt['exp']['dist'], 'mean')})
        
        # 测试 (在目标域测试集上进行)
        if cur_rank == 0 and epoch % test_interval == 0:
            model.model_to_eval()
            for idx, data in enumerate(loader_test):
                model.test_one_iter(data)
            
            log_vars.update({'test_loss': model.get_epoch_loss()}) # Test loss usually just Seg loss
            test_mean_metric = model.get_mean_metric()
            test_norm_metric = model.get_norm_metric()
            log_vars.update({'test_mean_metric': test_mean_metric})
            log_vars.update({'test_norm_metric': test_norm_metric})
            
            if test_mean_metric['iou'] > model.best_mean_metric['iou']:
                model.best_mean_metric['iou'] = test_mean_metric['iou']
                model.best_mean_metric['net'] = copy.deepcopy(model.net.state_dict())
                model.best_mean_metric['epoch'] = epoch
                # 保存最佳模型
                model.save_network(opt, model.best_mean_metric['net'], current_epoch='best_mean', net_dict=True)
                
        # 保存 Checkpoint
        if cur_rank == 0 and epoch % save_interval == 0:
            model.save_network(opt, model.net, epoch)
            # model.save_training_state(opt, epoch) # 根据需要保存优化器状态

        if cur_rank == 0:
            msg_logger(log_vars)

    if cur_rank == 0:
        model.save_network(opt, model.net, current_epoch='latest')
        logger.info(f"Stage 2 Best mIoU: {model.best_mean_metric['iou']:.4f} at epoch {model.best_mean_metric['epoch']}")

if __name__ == '__main__':
    main()