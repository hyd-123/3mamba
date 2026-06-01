import os
import sys
import time
import thop
from thop import clever_format
from thop import profile

#parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
#sys.path.insert(1, parent_path)
tools_dir = os.path.dirname(os.path.abspath(__file__))
# 项目根目录是tools的上级目录（即MIJUN-main）
project_root = os.path.abspath(os.path.join(tools_dir, ".."))
# 将项目根目录加入Python搜索路径
sys.path.append(project_root)

import torch
from torch import nn
from torch.nn import functional as F
from torch import optim
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from torchvision.utils import make_grid
from torch_ema import ExponentialMovingAverage

import cv2
import numpy as np
from scipy import io as sio
from tqdm import tqdm

from sci.config import get_cfg
from sci.engine import default_argument_parser, default_setup
from sci.data import LoadTraining, LoadGroundTruth, CSITrainDataset, LoadVal, LoadTSATestMeas, shift_back_batch, generate_mask_3d, generate_mask_3d_shift, gen_meas_torch_batch
from sci.architectures import MiJUN
from sci.utils.schedulers import get_cosine_schedule_with_warmup
from sci.losses import CharbonnierLoss, TVLoss
from sci.metrics import torch_psnr, torch_ssim, sam
from sci.utils.utils import checkpoint
from scipy.interpolate import interp1d
torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
# ========== 新增：开启混合精度上下文（仅CUDA可用时生效） ==========
import os
from torch.cuda.amp import autocast, GradScaler  # 新增：导入混合精度所需包
from torch.nn.utils import clip_grad_norm_
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
# ========== 新增：开启混合精度上下文（仅CUDA可用时生效） ==========
# === ADD THIS AT THE VERY TOP OF train.py ===

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# =============================================
from skimage.metrics import structural_similarity as ssim


args = default_argument_parser().parse_args()
cfg = get_cfg()
cfg.merge_from_file(args.config_file)
cfg.freeze()
logger, writer, output_dir = default_setup(cfg, args)

#gpu_ids = [1, 2, 0, 3]
#device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
#print(f"Using device: {device}")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using :{device}")

model = eval(cfg.MODEL.DENOISER.TYPE)(cfg).to(device)

ema = ExponentialMovingAverage(model.parameters(), decay=cfg.MODEL.EMA.DECAY)
optimizer = optim.Adam(model.parameters(), lr=cfg.OPTIMIZER.LR, betas=(0.9, 0.999), weight_decay=1e-4)

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(np.floor(cfg.DATASETS.TRAIN.ITERATION / cfg.DATALOADER.BATCH_SIZE)),
    num_training_steps=int(np.floor(cfg.DATASETS.TRAIN.ITERATION / cfg.DATALOADER.BATCH_SIZE)) * cfg.OPTIMIZER.MAX_EPOCH,
    eta_min=1e-6)


if cfg.LOSSES.L1_LOSS: l1_loss = CharbonnierLoss().to(device)
if cfg.LOSSES.TV_LOSS: tv_loss = TVLoss().to(device)

start_epoch = 0

if cfg.RESUME_CKPT_PATH:
    print(f"===> Loading Checkpoint from {cfg.RESUME_CKPT_PATH}")
    save_state = torch.load(cfg.RESUME_CKPT_PATH)
    model.load_state_dict(save_state['model'])
    ema.load_state_dict(save_state['ema'])
    optimizer.load_state_dict(save_state['optimizer'])
    scheduler.load_state_dict(save_state['scheduler'])
    start_epoch = save_state['epoch']

# 全局初始化梯度缩放器（建议放在主函数中初始化，避免每次epoch重新创建，此处为兼容你的代码结构）
if torch.cuda.is_available():
    scaler = GradScaler()
else:
    scaler = None

# 【新增：SAM损失函数（光谱角匹配，直接优化光谱指标）】
def sam_loss(pred, target, eps=1e-8):
    """
    pred/target: [B, C, H, W]，C=71
    返回：平均光谱角（弧度），越小越好
    """
    # 🔑 新增：自动处理numpy输入（eval场景，仅4行！）
    if isinstance(pred, np.ndarray):
        # 将[H, W, C] numpy转为[1, C, H, W] tensor
        pred = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float()
        target = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).float()
    B, C, H, W = pred.shape
    # 展平为[B*H*W, C]，逐像素计算光谱角
    pred_flat = pred.permute(0,2,3,1).reshape(-1, C)  # [N,71]
    target_flat = target.permute(0,2,3,1).reshape(-1, C)  # [N,71]
    # 归一化光谱向量（避免幅值影响，核心步骤）
    pred_norm = F.normalize(pred_flat, p=2, dim=1, eps=eps)
    target_norm = F.normalize(target_flat, p=2, dim=1, eps=eps)
    # 计算余弦相似度→光谱角
    cos_sim = (pred_norm * target_norm).sum(dim=1).clamp(-1+eps, 1-eps)
    sam = torch.acos(cos_sim)
    return sam.mean()

# ===================== 高光谱标准指标函数 =====================
def compute_sample_mpsnr(img, ref):
    C = img.shape[0]
    psnrs = []
    for c in range(C):
        mse = torch.mean((img[c] - ref[c]) ** 2)
        psnr = 10 * torch.log10(1.0 / (mse + 1e-10))
        psnrs.append(psnr)
    return torch.mean(torch.stack(psnrs)).item()

def compute_sample_mssim(img, ref):

    C = img.shape[0]
    ssims = []
    img_np = img.cpu().numpy()
    ref_np = ref.cpu().numpy()
    for c in range(C):
        s = ssim(img_np[c], ref_np[c], data_range=1.0)
        ssims.append(s)
    return np.mean(ssims)
"""def eval_sam(pred_np, target_np):
    pred_t = torch.from_numpy(pred_np).permute(2,0,1).unsqueeze(0).float()
    target_t = torch.from_numpy(target_np).permute(2,0,1).unsqueeze(0).float()
    sam_rad = sam_loss(pred_t, target_t)
    return sam_rad.item() * 180 / np.pi"""


# ========== 修改1：sam_loss函数（根治NaN） ==========
def sam_loss2(pred, target, eps=1e-8):
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 71)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 71)
    pred_norm = F.normalize(pred_flat, p=2, dim=1, eps=eps)
    target_norm = F.normalize(target_flat, p=2, dim=1, eps=eps)

    cos_sim = (pred_norm * target_norm).sum(dim=1)
    # 🔑 核心修复：防止acos越界（必加！）
    cos_sim = torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps)  # ← 就这1行！

    sam = torch.acos(cos_sim)
    return sam.mean()


def train(epoch, train_loader):
    model.train()
    epoch_loss = 0.0
    begin = time.time()
    batch_num = len(train_loader)
    train_tqdm = tqdm(enumerate(train_loader))

    for i, data in train_tqdm:
        # 1. 移动到设备（逻辑不变）
        data = {k: v.to(device) for k, v in data.items()}  # {'input': [B,3,64,64], 'gt': [B,71,64,64]}

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            # 2. 模型前向传播（适配64×64输入）
            model_out = model(data)  # data['input'] is [B,3,64,64]

            # 3. 定义target和input_img（适配64×64维度）
            target = data['gt']  # [B,71,64,64]
            input_img = data['input']  # [B,3,64,64]

            # ===================== 🔥 最终升级版损失函数（直接嵌在这里） =====================
            idx_anchor = [14, 22, 27]#[9, 39, 70]  # ✅ 你的真实波段 1000/1350/1700nm（已修正）

            # 1. 主损失 L1
            loss_l1 = F.l1_loss(model_out, target) * 1.0

            # 2. 锚点损失（降低权重，不锁死模型）
            loss_anchor = F.l1_loss(model_out[:, idx_anchor], target[:, idx_anchor]) * 0.5

            # 3. SAM 光谱损失（大幅增强，专门降 SAM、提光谱质量）
            loss_sam = sam_loss(model_out, target) * 3.0


            # 5. TV 空间平滑（微调）
            tv_h = torch.mean(torch.abs(model_out[:, :, 1:, :] - model_out[:, :, :-1, :]))
            tv_w = torch.mean(torch.abs(model_out[:, :, :, 1:] - model_out[:, :, :, :-1]))
            loss_tv = (tv_h + tv_w) * 0.0005

            # 6. 新增：光谱梯度损失（沿空间维度，权重0.5）
            grad_h = F.l1_loss(
                model_out[:, :, 1:, :] - model_out[:, :, :-1, :],
                target[:, :, 1:, :] - target[:, :, :-1, :]
            )
            grad_w = F.l1_loss(
                model_out[:, :, :, 1:] - model_out[:, :, :, :-1],
                target[:, :, :, 1:] - target[:, :, :, :-1]
            )
             # ← 权重0.5（安全）

            # 总损失
            loss = loss_l1 + loss_anchor + loss_sam  + loss_tv + (grad_h + grad_w) * 0.5
            # ====================================================================================
            # 🔥 新增：NaN检测
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f"NaN/Inf detected in batch {i}, skipping...")
                continue
            # ====================================================================================

        #5.反向传播（逻辑完全不变）

        if scaler is not None:
            scaler.scale(loss).backward()
            #cave############## 🔥 加这一行：梯度裁剪，最大范数设为 1.0
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            ##############################################################


            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        if ema is not None and hasattr(ema, 'update'):
            ema.update()

        # 6. 累计损失（逻辑不变）
        epoch_loss += loss.item()
        # 可选：在tqdm显示当前损失
        train_tqdm.set_postfix({'batch_loss': loss.item(), 'epoch': epoch})



    # 8. 计算平均损失（逻辑不变）
    train_loss = epoch_loss / batch_num
    logger.info("===> Epoch {} Complete: Avg. Loss: {:.6f} time: {:.2f}".format(
        epoch, train_loss, time.time() - begin))
    return train_loss


def eval(epoch, val_loader):
    psnr_list, ssim_list, sam_list = [], [], []
    model.eval()
    begin = time.time()
    all_pred, all_truth = [], []  # 清空存储

    with torch.no_grad():
        for data in val_loader:
            input_padded = data['input'].to(device)  # [B,3,512,512]
            val_gt = data['gt'].to(device)  # [B,71,512,482]

            # 模型推理
            if ema is not None and hasattr(ema, "average_parameters"):
                with ema.average_parameters():
                    model_out = model({'input': input_padded})
            else:
                model_out = model({'input': input_padded})

            # 🔑 核心修复1：裁剪宽度至482（与GT对齐！）
            model_out = model_out[..., :val_gt.shape[-1]]  # [B,71,512,482]

            # 保存裁剪后结果（仅append一次！）
            all_pred.append(model_out.cpu())
            all_truth.append(val_gt.cpu())

            # 逐样本计算指标
            for i in range(model_out.shape[0]):
                # 🔑 核心修复2：使用MPSNR计算（每个波段单独算PSNR再平均）
                psnr_val = compute_sample_mpsnr(model_out[i], val_gt[i])  # 新函数见下方
                ssim_val = compute_sample_mssim(model_out[i], val_gt[i])  # 修复SSIM
                # ✅ 正确：直接传入4D tensor [1,C,H,W]（sam_loss原生支持）
                sam_val = sam_loss(
                    model_out[i].unsqueeze(0).cpu(),  # [C,H,W] → [1,C,H,W] 4D tensor
                    val_gt[i].unsqueeze(0).cpu()  # 同上
                ).item()  # 转标量
                """sam_val = sam_loss(  # 复用训练损失逻辑，数值稳定
                    model_out[i].permute(1, 2, 0).cpu().numpy(),
                    val_gt[i].permute(1, 2, 0).cpu().numpy()
                )"""

                psnr_list.append(psnr_val)
                ssim_list.append(ssim_val)
                sam_list.append(sam_val)
          # eval函数中（替换原有可视化）
            model_out_vis = F.interpolate(model_out[..., :128], size=(128, 128))
            model_out_vis = model_out_vis[:, :28, :, :]  # 安全截断
            model_out_vis = model_out_vis.permute(1, 0, 2, 3).reshape(-1, 1, 128, 128).clip(0, 1)
            grid = make_grid(model_out_vis, nrow=7)
            writer.add_image(f'val_scene{i}', grid, epoch)
            """
            # 可视化（裁剪后）
            model_out_vis = F.interpolate(model_out[..., :128], size=(128, 128))  # 安全裁剪
            for i, out in enumerate(model_out_vis):
                out_grid = make_grid(out.unsqueeze(1).clip(0, 1), nrow=7)
                writer.add_image(f'images/val_scene{i}', out_grid, epoch)"""

    # 合并结果
    pred_tensor = torch.cat(all_pred, dim=0)
    truth_tensor = torch.cat(all_truth, dim=0)
    pred = np.transpose(pred_tensor.numpy(), (0, 2, 3, 1)).astype(np.float32)
    truth = np.transpose(truth_tensor.numpy(), (0, 2, 3, 1)).astype(np.float32)

    # 计算平均指标（psnr_list 已是每个样本的MPSNR）
    psnr_mean = np.mean(psnr_list)
    ssim_mean = np.mean(ssim_list)
    sam_mean = np.mean(sam_list)

    end = time.time()
    logger.info('===> Epoch {}: MPSNR = {:.2f}, MSSIM = {:.4f}, SAM = {:.3f}, time: {:.2f}'
                .format(epoch, psnr_mean, ssim_mean, sam_mean, (end - begin)))

    model.train()
    return pred, truth, psnr_list, ssim_list, sam_list, psnr_mean, ssim_mean, sam_mean

def spectral_postprocess(pred):
    """沿光谱轴3点移动平均（仅推理）"""
    B, C, H, W = pred.shape
    # 转置：将光谱维度变为序列 [B,C,H,W] -> [B*H*W, 1, C]
    pred = pred.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
    # 3点加权核 [0.25, 0.5, 0.25]
    kernel = torch.tensor([0.25, 0.5, 0.25], device=pred.device).view(1, 1, 3)
    pred = F.conv1d(pred, kernel, padding=1)
    # 恢复原始维度
    return pred.reshape(B, H, W, C).permute(0, 3, 1, 2)

def test(epoch, test_loader):
    """
    测试函数（适配 direct reconstruction 任务）
    - 输入: 3×512×512 (已归一化+填充)
    - 输出: 71×512×512 → 裁剪为 71×512×482
    - 完全删除 CASSI 相关逻辑（mask/measurement）

    - 保留你的可视化和结果保存风格
    """
    model.eval()
    model_out_list = []

    with torch.no_grad():
        for data in test_loader:
            # 获取输入（已填充到 512×512×3）
            input_padded = data['input'].to(device)  # [B, 3, 512, 512]

            # 模型推理（使用 EMA）
            if ema is not None and hasattr(ema, "average_parameters"):
                with ema.average_parameters():
                    model_out = model({'input': input_padded})
            else:
                model_out = model({'input': input_padded})
            # 🔑 新增：测试后处理（仅1行！）
            model_out = spectral_postprocess(model_out)  # ← 就这行！
            """# 可视化（保持你的 128×128 插值 + nrow=7 布局）
            out_plot = F.interpolate(model_out, size=(128, 128))
            out_plot = out_plot.permute(1, 0, 2, 3).clip(0, 1)
            grid = make_grid(out_plot, nrow=7)
            writer.add_image(f'CAVE-71/scene{len(model_out_list)}', grid, epoch)"""

            # 替换test函数中的可视化代码（精准适配28通道）
            out_plot = F.interpolate(model_out, size=(128, 128))
            # 🔑 关键：取前28通道（确保不越界）+ 重排为 [28*B, 1, H, W]
            out_plot = out_plot[:, :28, :, :]  # 安全截断
            out_plot = out_plot.permute(1, 0, 2, 3).reshape(-1, 1, 128, 128).clip(0, 1)
            # 🔑 nrow=7 → 28通道自动排列为4行×7列（28/7=4）
            grid = make_grid(out_plot, nrow=7)
            writer.add_image(f'CAVE-28/scene{len(model_out_list)}', grid, epoch)  # 标签改28！

            # 转为 numpy 用于保存
            model_out_np = model_out.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)  # [B, 512, 482, 71]
            model_out_list.append(model_out_np)

            # 显存优化
            del input_padded, model_out, out_plot, grid
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 拼接所有结果
    model_out_np = np.concatenate(model_out_list, axis=0)  # [N, 512, 482, 71]

    # 清理显存
    del model_out_list
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.train()
    return model_out_np


# ===================== 修改后的main函数（极简逻辑） =====================
def main():
    print("Scheduler type:", type(scheduler).__name__)
    # ========== 初始化数据集 ==========
    train_dataset = CSITrainDataset(
        input_loader_fn=lambda: LoadTraining(cfg.DATASETS.TRAIN.PATHS, cfg.DEBUG),
        gt_loader_fn=lambda: LoadGroundTruth(cfg.DATASETS.TRAIN.GT_PATHS, cfg.DEBUG),
        train=True
    )
    val_dataset = CSITrainDataset(
        input_loader_fn=lambda: LoadVal(cfg.DATASETS.VAL.PATHS, cfg.DEBUG),
        gt_loader_fn=lambda: LoadGroundTruth(cfg.DATASETS.VAL.GT_PATHS, cfg.DEBUG),
        train=False
    )
    test_dataset = CSITrainDataset(
        input_loader_fn=lambda: LoadVal(cfg.DATASETS.TEST.PATHS, cfg.DEBUG),
        gt_loader_fn=lambda: LoadGroundTruth(cfg.DATASETS.TEST.GT_PATHS, cfg.DEBUG),
        train=False
    )
    # ========== 初始化DataLoader ==========
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=cfg.DATALOADER.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        pin_memory=True
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        pin_memory=True
    )

    # ========== 初始化训练变量 ==========
    psnr_max = 0.0
    sam_min = 9999
    best_epoch = 0
    prev_psnr = 0.0  # 记录上一轮PSNR，用于学习率调整
    lr_adjusted_5e5 = False  # 标记是否已降到5e-5，避免重复调整

    # ========== 训练循环 ==========
    for epoch in range(start_epoch + 1, cfg.OPTIMIZER.MAX_EPOCH):
        # ========== 训练 ==========
        train_loss = train(epoch, train_loader)
        torch.cuda.empty_cache()

        # ========== 验证 ==========
        (pred, truth, psnr_all, ssim_all, sam_all, psnr_mean, ssim_mean, sam_mean) = eval(epoch, val_loader)
        torch.cuda.empty_cache()
        # ========== 测试 ==========
        test_out = test(epoch, test_loader)
        torch.cuda.empty_cache()

        # 更新上一轮PSNR + 执行scheduler
        prev_psnr = psnr_mean
        scheduler.step()


        # ========== 保存策略（核心：覆盖最优轮 + 保留每10轮） ==========
        # -------------------
        # 1. 每10轮保存（新增文件，不覆盖）
        # -------------------
        if epoch % 10 == 0:
            # 保存每10轮的ckpt（按轮次命名，不覆盖）
            checkpoint(model, ema, optimizer, scheduler, epoch, output_dir, logger)
            logger.info(f"===> Epoch {epoch}: 保存每10轮ckpt - model_epoch_{epoch}.pth")

            # 保存每10轮的mat（按轮次命名，不覆盖）
            val_mat_dir = os.path.join(output_dir, "val")
            test_mat_dir = os.path.join(output_dir, "test")
            os.makedirs(val_mat_dir, exist_ok=True)
            os.makedirs(test_mat_dir, exist_ok=True)

            val_mat_name = f"epoch{epoch}_PSNR{psnr_mean:.2f}_SAM{sam_mean:.4f}.mat"
            test_mat_name = f"test_epoch{epoch}_PSNR{psnr_mean:.2f}_SAM{sam_mean:.4f}.mat"

            sio.savemat(os.path.join(val_mat_dir, val_mat_name), {"pred": pred, "truth": truth})
            sio.savemat(os.path.join(test_mat_dir, test_mat_name), {"pred": test_out})
            logger.info(f"===> Epoch {epoch}: 保存每10轮mat - {val_mat_name} | {test_mat_name}")

        # -------------------
        # 2. 最优轮保存（覆盖式，始终只保留最新最优版本）
        # -------------------
        if psnr_mean > psnr_max:
            psnr_max = psnr_mean
            best_epoch = epoch
            logger.info(f"New best model at epoch {epoch}! PSNR: {psnr_max:.2f}, SAM: {sam_mean:.4f}")

            # 覆盖保存最优ckpt（固定命名，始终只有1个）
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            logger.info(f"===> 覆盖保存最优ckpt - best_model.pth (epoch {epoch})")

            # 覆盖保存最优mat（固定命名，始终只有1个）
            sio.savemat(os.path.join(output_dir, "val", "best_val.mat"), {"pred": pred, "truth": truth})
            sio.savemat(os.path.join(output_dir, "test", "best_test.mat"), {"pred": test_out})
            logger.info(f"===> 覆盖保存最优mat - best_val.mat | best_test.mat (epoch {epoch})")

    # 训练结束日志
    logger.info(f"Training finished! Best model: epoch {best_epoch} (PSNR={psnr_max:.2f})")


# ===================== 执行主函数 =====================
if __name__ == "__main__":
    main()

