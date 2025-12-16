import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import random
import numpy as np
import os
import torch

# ==============================================================================
# 1. 新增：FDA (Fourier Domain Adaptation)
# ==============================================================================
class FDA(object):
    """
    Fourier Domain Adaptation:
    Exchanges the low-frequency component of the source image with the target image.
    """
    def __init__(self, target_root, beta=0.01, p=0.5):
        self.target_root = target_root
        self.beta = beta
        self.p = p
        self.target_files = []
        
        if target_root and os.path.exists(target_root):
            self.target_files = [os.path.join(target_root, f) for f in os.listdir(target_root) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        if not self.target_files:
            print(f"Warning: FDA target root {target_root} is empty or invalid. FDA disabled.")

    def _fft_transform(self, img):
        img = np.float32(img)
        fft = np.fft.fft2(img)
        fft = np.fft.fftshift(fft)
        return fft

    def _ifft_transform(self, fft_shifted):
        f_ishift = np.fft.ifftshift(fft_shifted)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        return img_back

    def __call__(self, img, mask):
        if len(self.target_files) == 0 or random.random() > self.p:
            return img, mask

        # 1. Randomly pick a target image
        tgt_path = random.choice(self.target_files)
        # Read in color to match source dimensions (H, W, 3)
        tgt_img = cv2.imread(tgt_path, cv2.IMREAD_COLOR)
        if tgt_img is None:
            return img, mask
            
        # Resize target to match source
        if tgt_img.shape[:2] != img.shape[:2]:
            tgt_img = cv2.resize(tgt_img, (img.shape[1], img.shape[0]))

        # 2. Apply FDA per channel
        img_aug = img.copy()
        h, w = img.shape[:2]
        # Define low-freq window
        b_h = int(np.floor(h * self.beta))
        b_w = int(np.floor(w * self.beta))
        cy, cx = h // 2, w // 2

        for i in range(3): # Loop over RGB channels
            # FFT
            fft_src = self._fft_transform(img[:, :, i])
            fft_tgt = self._fft_transform(tgt_img[:, :, i])
            
            # Swap Amplitude (Low Freq)
            # Magnitude and Phase
            src_amp = np.abs(fft_src)
            src_pha = np.angle(fft_src)
            tgt_amp = np.abs(fft_tgt)
            # tgt_pha = np.angle(fft_tgt) # Not used

            # Swap central part of amplitude
            src_amp[cy-b_h:cy+b_h, cx-b_w:cx+b_w] = tgt_amp[cy-b_h:cy+b_h, cx-b_w:cx+b_w]
            
            # Reconstruct
            fft_new = src_amp * np.exp(1j * src_pha)
            img_aug[:, :, i] = self._ifft_transform(fft_new)

        img_aug = np.clip(img_aug, 0, 255).astype(np.uint8)
        return img_aug, mask

# ==============================================================================
# 2. 新增：Internal Soft-Paste (内部复制粘贴)
# ==============================================================================
class InternalSoftPaste(object):
    """
    Randomly copies existing targets and pastes them to random locations
    with Gaussian edge smoothing.
    """
    def __init__(self, p=0.5, num_copies_range=(1, 3)):
        self.p = p
        self.num_copies_range = num_copies_range

    def __call__(self, img, mask):
        if random.random() > self.p:
            return img, mask

        # Mask in load_data is float32 (0.0 - 1.0), convert to uint8 for findContours
        mask_uint8 = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return img, mask

        h, w = img.shape[:2]
        num_copies = random.randint(*self.num_copies_range)
        
        img_new = img.copy()
        mask_new = mask.copy()

        for _ in range(num_copies):
            # Randomly select a target
            cnt = random.choice(contours)
            x, y, cw, ch = cv2.boundingRect(cnt)
            
            # Constraints to avoid bugs
            if cw == 0 or ch == 0 or cw >= w or ch >= h:
                continue
            
            # Crop target
            roi_img = img[y:y+ch, x:x+cw]
            roi_mask = mask[y:y+ch, x:x+cw] # float mask slice

            # Random paste location (avoid out of bounds)
            px = random.randint(0, w - cw)
            py = random.randint(0, h - ch)
            
            # Soft Blending Alpha Mask
            # Create a hard mask of the object shape from roi_mask
            # Normalize roi_mask to 0-1 if not already
            hard_alpha = (roi_mask > 0.5).astype(np.float32)
            # Gaussian blur for soft edge
            soft_alpha = cv2.GaussianBlur(hard_alpha, (5, 5), 0)
            
            # Prepare dimensions for broadcasting
            if len(img.shape) == 3:
                soft_alpha_img = soft_alpha[:, :, None]
            else:
                soft_alpha_img = soft_alpha

            # 1. Blend Image
            # I_new = alpha * Target + (1 - alpha) * Background
            bg_patch = img_new[py:py+ch, px:px+cw].astype(np.float32)
            target_patch = roi_img.astype(np.float32)
            
            blended_patch = soft_alpha_img * target_patch + (1 - soft_alpha_img) * bg_patch
            img_new[py:py+ch, px:px+cw] = blended_patch.astype(np.uint8)
            
            # 2. Update Mask (Max operation)
            # We don't blur the GT mask, we just paste the hard mask
            mask_patch_current = mask_new[py:py+ch, px:px+cw]
            mask_new[py:py+ch, px:px+cw] = np.maximum(mask_patch_current, roi_mask)

        return img_new, mask_new

# ==============================================================================
# 3. 混合增强管道 (Custom Pipeline)
# ==============================================================================
class HybridCompose(object):
    """
    Wraps custom transforms (FDA, SoftPaste) and Albumentations.
    """
    def __init__(self, custom_transforms, albumentations_compose):
        self.custom_transforms = custom_transforms
        self.albumentations_compose = albumentations_compose

    def __call__(self, image, mask=None):
        # 1. Run custom transforms (inputs: img, mask -> outputs: img, mask)
        for t in self.custom_transforms:
            image, mask = t(image, mask)
        
        # 2. Run Albumentations (inputs: dict -> outputs: dict)
        # Note: Albumentations expects 'image' and optional 'mask'
        if self.albumentations_compose:
            res = self.albumentations_compose(image=image, mask=mask)
            image = res['image']
            mask = res['mask']
            
        return {'image': image, 'mask': mask}

# ==============================================================================
# 4. 原始增强函数
# ==============================================================================

def aug_transform_test(opt):
    transform_fn = []
    transform_fn.append(A.Resize(opt['img_sz'], opt['img_sz']))
    transform_fn.append(A.Normalize())
    transform_fn.append(ToTensorV2())
    transform_fn = A.Compose(transform_fn)
    # Wrap in Hybrid to keep interface consistent if needed, 
    # but test usually just returns Compose result which is dict.
    # Dataset_test expects a callable that returns dict.
    return transform_fn

def aug_transform_s(opt):
    transform_fn = []
    transform_fn.append(A.Resize(opt['img_sz'], opt['img_sz']))
    H_Flip = opt.get('H_Flip', False)
    if H_Flip:
        transform_fn.append(A.HorizontalFlip(p=H_Flip))
    V_Flip = opt.get('V_Flip', False)
    if V_Flip:
        transform_fn.append(A.VerticalFlip(p=V_Flip))
    transform_fn.append(A.Normalize())
    transform_fn.append(ToTensorV2())
    transform_fn = A.Compose(transform_fn)
    return transform_fn

def aug_transform_bac(opt):
    # Used for original Source training
    img_sz = opt['img_sz']
    random_sz = random.randint(int(img_sz * 0.5), int(img_sz * 1.5))
    transform_fn = []
    transform_fn.append(A.HorizontalFlip(p=0.5))
    transform_fn.append((A.VerticalFlip(p=0.2)))
    transform_fn.append(A.LongestMaxSize(random_sz))
    transform_fn.append(A.PadIfNeeded(img_sz, img_sz))
    transform_fn.append(A.RandomCrop(img_sz, img_sz))
    transform_fn.append(A.Normalize())
    transform_fn.append(ToTensorV2())
    transform_fn = A.Compose(transform_fn)
    return transform_fn

def aug_transform_m(opt):
    img_sz = opt['img_sz']
    transform = [
    A.Resize(img_sz, img_sz),
    A.PadIfNeeded(min_height=img_sz, min_width=img_sz),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5),
    A.RandomCrop(height=img_sz, width=img_sz),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.Normalize(),
    ToTensorV2(),
    ]
    transform_fn = A.Compose(transform)
    return transform_fn

def aug_transform_l():
    pass

# [Modified] Enhanced Training Transform with FDA and SoftPaste switches
def aug_transform_train(opt):
    img_sz = opt['img_sz']
    
    # --- 1. Custom Augmentations List ---
    custom_ops = []
    
    # Check for FDA
    fda_opt = opt.get('fda', None)
    if fda_opt and fda_opt.get('enable', False):
        # print(f"==> Enabling FDA (Beta: {fda_opt.get('beta', 0.01)})")
        custom_ops.append(
            FDA(target_root=fda_opt.get('target_root'), 
                beta=fda_opt.get('beta', 0.01),
                p=0.5)
        )
        
    # Check for Internal Soft Paste
    paste_opt = opt.get('soft_paste', None)
    if paste_opt and paste_opt.get('enable', False):
        # print(f"==> Enabling Internal Soft Paste")
        custom_ops.append(
            InternalSoftPaste(p=0.2, num_copies_range=(1, 1))
        )

    # --- 2. Albumentations List (Standard) ---
    alb_ops = []
    alb_ops.append(A.HorizontalFlip(p=0.5))
    alb_ops.append(A.VerticalFlip(p=0.1))
    alb_ops.append(A.ShiftScaleRotate(shift_limit=0.03, scale_limit=0.05, rotate_limit=10, p=0.5))
    
    alb_ops.append(A.Resize(height=img_sz, width=img_sz))
    alb_ops.append(A.PadIfNeeded(min_height=img_sz, min_width=img_sz, border_mode=0, value=0))
    
    alb_ops.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5))
    alb_ops.append(A.GaussNoise(var_limit=(5.0, 15.0), p=0.3))
    # alb_ops.append(A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3))
    
    alb_ops.append(A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    alb_ops.append(ToTensorV2())

    alb_compose = A.Compose(alb_ops)
    
    # Return Hybrid Pipeline
    return HybridCompose(custom_ops, alb_compose)

def aug_transform_test_new(opt):
    img_sz = opt['img_sz']
    transform_fn = []
    transform_fn.append(A.Resize(height=img_sz, width=img_sz))
    transform_fn.append(A.PadIfNeeded(min_height=img_sz, min_width=img_sz, border_mode=0, value=0))
    transform_fn.append(A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    transform_fn.append(ToTensorV2())
    transform_fn = A.Compose(transform_fn)
    return transform_fn