import os
import random
from copy import deepcopy

import torch
from scipy.interpolate import interp1d
from scipy.io import loadmat
from torch.utils.data import Dataset, DataLoader
from scipy import interpolate as interp
import scipy.io as sio
import torch.nn.functional as F
import scipy.io as io
import os
from scipy.interpolate import interp1d
import cv2
import numpy as np
from scipy import io as sio

from glob import glob

from box import Box

"""
def generate_mask_3d_shift0(mask_path, target_C=271):
    mask = sio.loadmat(mask_path)
    mask3d_shift = mask['mask_3d_shift']
    mask3d_shift = np.transpose(mask3d_shift, [2, 0, 1])
    mask3d_shift = torch.from_numpy(mask3d_shift).to(torch.float32)

    return mask3d_shift
 """


"""
def generate_mask_3d_shift1(mask_path):
    # 1. 原始掩码加载与格式转换（保留你原有逻辑）
    mask = sio.loadmat(mask_path)
    mask3d_shift = mask['mask_3d_shift']  # 原始形状：[H, W, C] = [256, 310, 28]
    mask3d_shift = np.transpose(mask3d_shift, [2, 0, 1])  # 转为 [C, H, W] = [28, 256, 310]
    mask3d_shift = torch.from_numpy(mask3d_shift).to(torch.float32)  # 转为tensor [28,256,310]

    # 2. 定义目标参数（与数据侧对齐）
    target_channels = 131  # 目标通道数
    target_width = 386  # 目标宽度（256+(131-1)*1）
    target_height = 256  # 高度保持不变，与原始一致

    # 3. 第一步：通道维插值（28→271）
    # PyTorch插值优先处理最后两个空间维度，需先调整维度顺序：[C, H, W] → [H, C, W]
    mask_permuted = mask3d_shift.permute(1, 0, 2)  # 形状变为 [256, 28, 310]
    # 修正：size参数仅指定空间维度（此处为(C, W)，对应permuted后的最后两维），无需切片
    mask_channel_interp = F.interpolate(
        mask_permuted.unsqueeze(0),  # 增加批次维 [1, 256, 28, 310]（满足interpolate输入要求）
        size=(target_channels, mask_permuted.shape[2]),  # 仅更新通道维（28→271），宽度暂保持310不变
        mode='bilinear',  # 线性插值，保持掩码平滑性
        align_corners=False
    ).squeeze(0)  # 去除批次维，形状变为 [256, 271, 310]
    # 还原维度顺序为 [C, H, W] → [271, 256, 310]
    mask_channel_aligned = mask_channel_interp.permute(1, 0, 2)  # 形状 [271, 256, 310]

    # 4. 第二步：宽度维插值（310→526）
    # 修正：size参数指定空间维度(H, W)=(256, 526)，符合4D张量[B, C, H, W]的插值要求
    mask_final = F.interpolate(
        mask_channel_aligned.unsqueeze(0),  # 增加批次维 [1, 271, 256, 310]
        size=(target_height, target_width),  # 指定(H, W)=(256, 526)，通道维保持271不变
        mode='bilinear',
        align_corners=False
    ).squeeze(0)  # 去除批次维，最终形状 [271, 256, 526]

    # 5. 可选：硬掩码二值化（插值后可能出现中间值，还原为0/1掩码，保持有效性）
    mask_final = (mask_final > 0.5).float()

    return mask_final
"""

import numpy as np
import torch
import scipy.io as sio  # 保留原始依赖（虽不用加载，但避免报错）


def generate_mask_3d_shift(mask_path, target_C=71):  # 1. 把默认target_C从271改为71（你的波段数）
    """
    修正版：生成mask_3d_shift类型的全一掩码（保留原始函数结构）
    mask_path: 保留参数（无需实际使用，兼容原有调用）
    target_C: 波段数，默认71（替换原271）
    return: 全一掩码，维度[C, H, W]，torch.float32（和原始一致）
    """
    # 2. 从公式计算掩码尺寸（适配512裁剪+STEP=1）
    crop_size = 512  # 你的裁剪尺寸
    step = 1  # 确定的STEP值
    mask_h = crop_size  # 掩码高度=裁剪高度
    mask_w = crop_size + (target_C - 1) * step  # 掩码宽度=512+70×1=582
    # 3. 生成全一掩码（维度[C, H, W]，和原始mask_3d_shift一致）
    mask3d_shift = np.ones((target_C, mask_h, mask_w), dtype=np.float32)
    # 4. 保留原始的维度转换+类型转换逻辑（和原始函数完全一致）
    # 注：原始函数的transpose[2,0,1]是因为加载的mat是[H,W,C]，这里直接生成[C,H,W]，无需transpose
    # 若你原始mat的维度是[H,W,C]，可保留transpose，否则注释（不影响全一掩码）
    # mask3d_shift = np.transpose(mask3d_shift, [2, 0, 1])  # 按需保留/注释
    mask3d_shift = torch.from_numpy(mask3d_shift).to(torch.float32)

    return mask3d_shift

def generate_mask_3d(mask_path, wave_len):
    mask = sio.loadmat(mask_path)
    mask = mask['mask']
    mask3d = np.tile(mask[:, :, np.newaxis], (1, 1, wave_len))
    mask3d = np.transpose(mask3d, [2, 0, 1])
    mask3d = torch.from_numpy(mask3d).to(torch.float32)

    return mask3d



import glob
import h5py
#每个通道归一化
import os
import glob



def LoadTraining(paths, debug=False):
    """
    加载裁剪后的64×64小图训练集（适配原有逻辑）
    核心修改：
    1. 适配64×64小图尺寸，移除512×482的填充逻辑
    2. 保留per-channel Min-Max归一化、维度修正
    3. 兼容裁剪后的数据命名格式（如 174_p0.mat）
    """
    # 加载训练集：3通道近红外图像（字段名: 'input'，裁剪后小图）
    imgs = []
    scene_list = []

    # 遍历所有路径，收集.mat文件
    for path in paths:
        scene_list.extend(glob.glob(os.path.join(path, "*.mat")))

    # 自定义排序：先按数字前缀，再按patch序号（如 174_p0.mat → 174, 0）
    def extract_num(file_path):
        file_name = os.path.basename(file_path).split('.')[0]
        # 拆分 文件名_p序号 → 文件名 + 序号
        if '_p' in file_name:
            base_num, patch_num = file_name.split('_p')
        else:
            base_num, patch_num = file_name, 0
        return (int(base_num) if base_num.isdigit() else 0, int(patch_num))

    scene_list.sort(key=extract_num)
    print(f'training scenes (64×64 patches): {len(scene_list)}')

    # 调试模式只加载前20个
    load_list = scene_list if not debug else scene_list[:20]

    for scene_path in load_list:
        try:
            try:
                mat_data = loadmat(scene_path)
                img = mat_data['input'].astype(np.float32)
            except NotImplementedError:
                # 如果是 v7.3，再用 h5py
                with h5py.File(scene_path, 'r') as f:
                    img = f['input'][:].astype(np.float32)

            # ✅ 保留原有：Per-channel Min-Max 归一化（核心逻辑不变）
            for c in range(img.shape[-1]):
                ch = img[:, :, c]
                ch_min = ch.min()
                ch_max = ch.max()
                if ch_max - ch_min > 1e-6:
                    img[:, :, c] = (ch - ch_min) / (ch_max - ch_min)
                else:
                    img[:, :, c] = 0.0

            # ✅ 保留原有：维度错位修正（适配原始数据的 (C,W,H) 格式）
            # 目标维度：(64, 64, 3)（H,W,C）
            if img.shape == (3, 64, 64):
                img = np.transpose(img, (1, 2, 0))  # (C,H,W) → (H,W,C)
            elif img.shape == (64, 3, 64):
                img = np.transpose(img, (0, 2, 1))  # (H,C,W) → (H,W,C)
            elif img.shape == (64, 64, 3):
                pass  # 维度正确，无需修改
            else:
                raise AssertionError(f"{scene_path} 维度错误：{img.shape}，期望 (64,64,3)")

            # 验证64×64维度（替换原有512×482验证）
            assert img.shape == (64, 64, 3), f"{scene_path} 维度错误：{img.shape}，期望 (64,64,3)"

            # ❌ 移除：512×482的填充逻辑（64×64无需填充）
            # 直接转成CHW格式，保留tensor转换逻辑
            img_chw = torch.from_numpy(img).permute(2, 0, 1).float()  # (3,64,64)
            img = img_chw.permute(1, 2, 0).numpy().astype(np.float32)  # (64,64,3)

            imgs.append(img)


        except Exception as e:
            print(f"加载 {scene_path} 失败：{e}，跳过该文件")
            continue

    return imgs


def LoadVal(paths, debug=False):
    """
    加载裁剪后的64×64小图验证/测试集（完全对齐LoadTraining逻辑）
    核心修改：
    1. 适配64×64小图尺寸，移除512×482填充逻辑
    2. 保留per-channel Min-Max归一化、维度修正
    3. 兼容裁剪后的数据命名格式，输出64×64×3 float32
    """
    imgs = []
    scene_list = []

    # 遍历路径收集所有.mat文件
    for path in paths:
        scene_list.extend(glob.glob(os.path.join(path, "*.mat")))

    # 按「基础文件名+patch序号」排序（和训练集一致）
    def extract_num(file_path):
        file_name = os.path.basename(file_path).split('.')[0]
        if '_p' in file_name:
            base_num, patch_num = file_name.split('_p')
        else:
            base_num, patch_num = file_name, 0
        return (int(base_num) if base_num.isdigit() else 0, int(patch_num))

    scene_list.sort(key=extract_num)
    print(f'validation/test scenes (64×64 patches): {len(scene_list)}')

    # 调试模式仅加载前20个
    load_list = scene_list if not debug else scene_list[:20]

    for scene_path in load_list:
        try:
            try:
                mat_data = loadmat(scene_path)
                img = mat_data['input'].astype(np.float32)
            except NotImplementedError:
                # 如果是 v7.3，再用 h5py
                with h5py.File(scene_path, 'r') as f:
                    img = f['input'][:].astype(np.float32)

            # ✅ 保留核心：Per-channel Min-Max 归一化（和训练集完全一致）
            for c in range(img.shape[-1]):
                ch = img[:, :, c]
                ch_min = ch.min()
                ch_max = ch.max()
                if ch_max - ch_min > 1e-6:
                    img[:, :, c] = (ch - ch_min) / (ch_max - ch_min)
                else:
                    img[:, :, c] = 0.0

            # ✅ 维度调整（适配64×64尺寸）
            # 目标维度：(64, 64, 3)（H,W,C）
            if img.shape == (3, 64, 64):
                img = np.transpose(img, (1, 2, 0))  # (C,H,W) → (H,W,C)
            elif img.shape == (64, 3, 64):
                img = np.transpose(img, (0, 2, 1))  # (H,C,W) → (H,W,C)
            elif img.shape == (64, 64, 3):
                pass  # 维度正确，无需修改
            else:
                raise AssertionError(f"{scene_path} 维度错误：{img.shape}，期望 (64,64,3)")

            # 验证64×64维度（替换原512×482验证）
            assert img.shape == (64, 64, 3), f"{scene_path} 维度错误：{img.shape}，期望 (64,64,3)"

            # ❌ 移除：512×482的反射填充逻辑（64×64无需填充）
            # 保留tensor转换逻辑，保证数据格式和训练集一致
            img_chw = torch.from_numpy(img).permute(2, 0, 1).float()  # (3,64,64)
            img = img_chw.permute(1, 2, 0).numpy().astype(np.float32)  # (64,64,3)

            imgs.append(img)

        except Exception as e:
            print(f"加载 {scene_path} 失败：{e}，跳过该文件")
            continue



    return imgs


def LoadTSATestMeas(path_test):
    measurements = []
    meas_paths = sorted(glob(os.path.join(path_test, '*.mat')))
    for meas_path in meas_paths:
        meas = sio.loadmat(meas_path)['meas_real']#######mask_real
        meas[meas < 0] = 0.0
        meas[meas > 1] = 1.0
        measurements.append(meas)
    
    measurements =  torch.from_numpy(np.stack(measurements, axis=0)).to(torch.float32)

    return measurements


def LoadGroundTruth(paths, debug=False):
    """
    加载裁剪后的64×64小图71波段高光谱真值（字段名: 'gt'）
    核心修改：
    1. 适配64×64小图尺寸，验证维度改为 (64, 64, 71)
    2. 保留per-channel Min-Max归一化、维度修正逻辑
    3. 兼容裁剪后的数据命名格式（如 174_p0.mat）
    4. 输出 tensor [71, 64, 64]
    """
    gt_imgs = []
    scene_list = []

    # 遍历路径收集所有GT小图文件
    for path in paths:
        scene_list.extend(glob.glob(os.path.join(path, "*.mat")))

    # 按「基础文件名+patch序号」排序（和input小图完全匹配）
    def extract_num(file_path):
        file_name = os.path.basename(file_path).split('.')[0]
        if '_p' in file_name:
            base_num, patch_num = file_name.split('_p')
        else:
            base_num, patch_num = file_name, 0
        return (int(base_num) if base_num.isdigit() else 0, int(patch_num))

    scene_list.sort(key=extract_num)
    print(f'Ground truth patches (64×64) loaded: {len(scene_list)}')

    # 调试模式仅加载前20个
    load_list = scene_list if not debug else scene_list[:20]

    for scene_path in load_list:
        try:
            try:
                mat_data = loadmat(scene_path)
                img = mat_data['gt'].astype(np.float32)
            except NotImplementedError:
                # 如果是 v7.3，再用 h5py
                with h5py.File(scene_path, 'r') as f:
                    img = f['gt'][:].astype(np.float32)
            #with h5py.File(scene_path, 'r') as f:
               # 裁剪后GT小图的字段名改为 'gt'（替换原 'data'）
               #  if "gt" in f:
               #      img = f["gt"][:].astype(np.float32)
               #  else:
               #      raise KeyError(f"'gt' 字段不存在于 {scene_path}")

            # ✅ 维度校正到 (64, 64, 71)（适配小图尺寸）
            if img.shape == (28, 64, 64):
                img = np.transpose(img, (1, 2, 0))  # (C,H,W) → (H,W,C)
            elif img.shape == (64, 28, 64):
                img = np.transpose(img, (0, 2, 1))  # (H,C,W) → (H,W,C)
            elif img.shape == (64, 64, 28):
                pass  # 维度正确，无需修改
            else:
                raise ValueError(f"不支持的GT小图维度: {img.shape}，期望 (64,64,71) 或 (71,64,64)")

            # 验证64×64×71维度（替换原512×482×71验证）
            assert img.shape == (64, 64, 28), f"GT小图维度错误: {img.shape}，期望 (64,64,71)"

            # ✅ 保留核心：Per-channel Min-Max 归一化（71通道）
            for c in range(28):
                ch = img[:, :, c]
                ch_min = ch.min()
                ch_max = ch.max()
                if ch_max - ch_min > 1e-6:
                    img[:, :, c] = (ch - ch_min) / (ch_max - ch_min)
                else:
                    img[:, :, c] = 0.0

            # ✅ 转为 tensor [71, 64, 64]（适配小图尺寸）
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
            gt_imgs.append(img_tensor)

        except Exception as e:
            print(f"加载GT小图 {scene_path} 失败：{e}，跳过该文件")
            continue

    return gt_imgs



class CSITrainDataset(Dataset):
    def __init__(self, input_loader_fn, gt_loader_fn, train=False):
        """
        适配64×64小图的训练数据集类
        Args:
            input_loader_fn: callable, 返回 List[np.ndarray], 每个 (64, 64, 3)（来自LoadTraining）
            gt_loader_fn:    callable, 返回 List[torch.Tensor], 每个 [71, 64, 64]（来自LoadGroundTruth）
        """
        super().__init__()
        # 1. 转换input为tensor，维度从 (64,64,3) → (3,64,64)（和小图匹配）
        self.inputs = [torch.from_numpy(img).permute(2, 0, 1).float()
                       for img in input_loader_fn()]
        # 2. 加载GT（已由LoadGroundTruth转为 [71,64,64]）
        self.gts = gt_loader_fn()

        self.train = train  # ← 保存标志


        print(f"数据集加载完成：共 {len(self.inputs)} 个64×64小图样本")

    def __getitem__(self, idx):
        """
        返回格式：
            input: [3, 64, 64]
            gt:    [71, 64, 64]
        """
        img = self.inputs[idx]
        gt = self.gts[idx]

        # ==============================================
        # 👇 只在训练集开启增强！验证/测试不增强！
        if self.train:
            # 水平翻转
            if random.random() > 0.5:
                img = torch.flip(img, dims=[-1])
                gt = torch.flip(gt, dims=[-1])
            # 垂直翻转
            if random.random() > 0.5:
                img = torch.flip(img, dims=[-2])
                gt = torch.flip(gt, dims=[-2])
            # 旋转

            k = random.randint(0, 3)
            img = torch.rot90(img, k, dims=[-2, -1])
            gt = torch.rot90(gt, k, dims=[-2, -1])
        # ==============================================

        return {'input': img, 'gt': gt}

    def __len__(self):
        return len(self.inputs)


def shuffle_crop(train_data, batch_size, crop_size=256, augment=True):
    if augment:
        flag = random.randint(0, 1)
        if flag:
            index = np.random.choice(range(len(train_data)), batch_size)
            processed_data = np.zeros((batch_size, crop_size, crop_size, 28), dtype=np.float32)
            for i in range(batch_size):
                h, w, _ = train_data[index[i]].shape
                x_index = np.random.randint(0, h - crop_size)
                y_index = np.random.randint(0, w - crop_size)
                processed_data[i, :, :, :] = train_data[index[i]][x_index:x_index + crop_size, y_index:y_index + crop_size, :]
            gt_batch = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2)))
            for i in range(gt_batch.shape[0]):
                gt_batch[i] = augment_1(gt_batch[i])
        else:
            gt_batch = []
            processed_data = np.zeros((4, 128, 128, 28), dtype=np.float32)
            for i in range(batch_size):
                sample_list = np.random.randint(0, len(train_data), 4)
                for j in range(4):
                    h, w, _ = train_data[sample_list[j]].shape
                    x_index = np.random.randint(0, h-crop_size//2)
                    y_index = np.random.randint(0, w-crop_size//2)
                    processed_data[j] = train_data[sample_list[j]][x_index:x_index+crop_size//2,y_index:y_index+crop_size//2,:]
                generated_sample = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2)))  # [4,28,128,128]
                gt_batch.append(augment_2(generated_sample, crop_size=(crop_size, crop_size)))
            gt_batch = torch.stack(gt_batch, dim=0)
        return gt_batch
    else:
        index = np.random.choice(range(len(train_data)), batch_size)
        processed_data = np.zeros((batch_size, crop_size, crop_size, 28), dtype=np.float32)
        for i in range(batch_size):
            h, w, _ = train_data[index[i]].shape
            x_index = np.random.randint(0, h - crop_size)
            y_index = np.random.randint(0, w - crop_size)
            processed_data[i, :, :, :] = train_data[index[i]][x_index:x_index + crop_size, y_index:y_index + crop_size, :]
        gt_batch = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2)))

    return gt_batch

def augment_1(x):
    """
    :param x: c,h,w
    :return: c,h,w
    """
    rotTimes = random.randint(0, 3)
    vFlip = random.randint(0, 1)
    hFlip = random.randint(0, 1)
    # Random rotation
    for j in range(rotTimes):
        x = torch.rot90(x, dims=(1, 2))
    # Random vertical Flip
    for j in range(vFlip):
        x = torch.flip(x, dims=(2,))
    # Random horizontal Flip
    for j in range(hFlip):
        x = torch.flip(x, dims=(1,))
    return x


def augment_2(generate_gt, crop_size):
    c, h, w = generate_gt.shape[1], crop_size[0], crop_size[1]
    divid_point_h = crop_size[0] // 2
    divid_point_w = crop_size[1] // 2
    output_img = torch.zeros(c,h,w)
    output_img[:, :divid_point_h, :divid_point_w] = generate_gt[0]
    output_img[:, :divid_point_h, divid_point_w:] = generate_gt[1]
    output_img[:, divid_point_h:, :divid_point_w] = generate_gt[2]
    output_img[:, divid_point_h:, divid_point_w:] = generate_gt[3]
    return output_img


def shift(inputs, step, nC):
    [nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[i,:,:] = torch.roll(inputs[i,:,:], shifts=step*i, dims=1)
    return inputs

def shift_back(inputs, step, nC):  # input [bs,256,310]  output [bs, 28, 256, 256]
    [row, col] = inputs.shape
    output = torch.zeros(nC, row, col - (nC - 1) * step).float()
    for i in range(nC):
        output[i, :, :] = inputs[:, step * i:step * i + col - (nC - 1) * step]
    return output

def gen_meas_torch(inputs, Phi, step, wave_len, mask_type="mask_3d_shift"):
    data = {}
    [nC, H, W] = inputs.shape
    gt = torch.zeros(nC, H, W+step*(nC-1)).to(inputs.device)
    if mask_type == "mask_3d":
        gt[:,:,0:W] = Phi * inputs
        gt_shift = shift(gt, step=step, nC=wave_len)
    if mask_type == "mask_3d_shift":
        gt[:,:,0:W] = inputs
        gt_shift = shift(gt, step=step, nC=wave_len)
        gt_shift = Phi * gt_shift
    y = torch.sum(gt_shift, 0)
    meas = y / nC * 2
    H = shift_back(meas, step=step, nC=wave_len)
       
    data['Y'] = y
    data['H'] = H

    return data

def shift_batch(inputs, nC = 271, step=1):
    [B, nC, row, col] = inputs.shape
    outputs = torch.zeros((B, nC, row, col + (nC - 1) * step)).float().to(inputs.device)
    for i in range(nC):
        outputs[:, i, :,  step * i:step * i + col] = inputs[:, i, :, :]
    return outputs

def shift_back_batch(inputs, nC=71, step=1):
    [B, row, col] = inputs.shape
    output = torch.zeros(B, nC, row, col - (nC - 1) * step).float().to(inputs.device)
    for i in range(nC):
        output[:, i, :, :] = inputs[:, :, step * i:step * i + col - (nC - 1) * step]
    return output


def gen_meas_torch_batch(inputs, Phi, step, wave_len, mask_type="mask_3d_shift", with_noise=False):
    data = {}
    print(inputs.shape)#1 271 256 256 bingo
    [B, nC, H, W] = inputs.shape
    if mask_type == "mask_3d":
        modulated_hsi = Phi * inputs
        modulated_hsi_shift = shift_batch(modulated_hsi, step=step, nC=wave_len)
    if mask_type == "mask_3d_shift":
        hsi_shift = shift_batch(inputs, step=step, nC=wave_len)
        print(hsi_shift.shape)#1 271 256 526 bingo
        print(Phi.shape)#1 271 256 386
        modulated_hsi_shift = Phi * hsi_shift#逐元素相乘，要求所有维度相等

    y = torch.sum(modulated_hsi_shift, 1)

    if with_noise:
        input = y / nC * 2 * 1.2
        # input = y / (y.max() + 1e-7) * 0.9
        QE, bit = 0.4, 2048
        input_noise = torch.tensor(np.random.binomial((input.cpu().numpy() * bit / QE).astype(int), QE)).float()
        input = input_noise / bit
        input = input.to(inputs.device)
        H = shift_back_batch(input, step=step)
        data['Y'] = input
        data['H'] = H
    else:
        meas = y / nC * 2
        H = shift_back_batch(meas, step=step)
        data['Y'] = y
        data['H'] = H

    return data


if __name__ == '__main__':
    cfg = Box(
        {
            "DEBUG": True,
            "DATASETS": 
            {
                "STEP": 2,
                "WAVE_LENS": 28,
                "MASK_TYPE": "mask_3d_shift",
                "WITH_PAN": False,
                "TRAIN": 
                {
                    "PATHS" : ["../../../datasets/CSI/cave_1024_28"],
                    "ITERATION": 1000,
                    "MASK_PATH": "../../../datasets/CSI/TSA_simu_data/mask_3d_shift.mat",
                    "RANDOM_MASK": False,
                    "AUGMENT": True,
                },
                "VAL": 
                {
                    "PATH": "../../../datasets/CSI/TSA_simu_data/Truth",
                    "MASK_PATH": "../../../datasets/CSI/TSA_simu_data/mask_3d_shift.mat"
                }
            },
            "DATALOADER":
            {
                "BATCH_SIZE": 1
            }
        }
    )

    train_mask_path = "/Users/shawn/Documents/Code/datasets/CSI/TSA_simu_data/mask_3d_shift.mat"
    train_mask = generate_mask_3d_shift(train_mask_path)
    print("train_mask: ", train_mask.shape)

    dataset = CSITrainDataset(cfg)
    
    data = dataset[0]
    print("data['hsi'].shape: ", data['hsi'].shape)
    print("data['mask'].shape: ", data['mask'].shape)
    cv2.imshow("data['hsi'][0]", data['hsi'][0].numpy())
    cv2.imshow("data['mask'][0]", data['mask'][0].numpy())
    

        
    val_mask = generate_mask_3d_shift(mask_path=cfg.DATASETS.VAL.MASK_PATH)
    val_data = LoadVal(cfg.DATASETS.VAL.PATH)

    val_img = torch.from_numpy(val_data['hsi'][0]).permute(2, 0, 1).float()
    data = gen_meas_torch(val_img, val_mask, step=cfg.DATASETS.STEP, wave_len=cfg.DATASETS.WAVE_LENS, mask_type=cfg.DATASETS.MASK_TYPE)
    
    print("torch.mean(data['H']): ", torch.mean(data['H']))
    print("data['H'].shape: ", data['H'].shape)
    cv2.imshow("data['H'][0]", data['H'][0].numpy())
    cv2.imshow("data['H'][-1]", data['H'][-1].numpy())
    cv2.imshow("val img", val_img[0].numpy())



    # path_test = "/Users/shawn/Documents/Code/datasets/CSI/508_real_indoor/Measurements/"
    # pan_test = "/Users/shawn/Documents/Code/datasets/CSI/508_real_indoor/Panchromatic/"
    # measurements, pans = LoadTestMeas(path_test, pan_test)
    # print("test measurement shape: ", measurements.shape)
    # print("test pan shape: ", pans.shape)
    # meas = measurements[0]
    # cv2.imshow("test meas", meas.numpy())
    # shifted_meas = shift_back(meas, cfg.DATASETS.STEP)
    # print("shifted_meas.shape: ", shifted_meas.shape)
    # cv2.imshow("test real meas[0]", shifted_meas[0].numpy())
    # cv2.imshow("test real meas[-1]", shifted_meas[-1].numpy())
    # cv2.imshow("test real pan", pans[0].numpy())


    cv2.waitKey(0)