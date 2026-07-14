import argparse
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import torch.distributed as dist
from utils.utils_ddp import setup_ddp, cleanup_ddp, is_main_process
from utils.dataset import TuckerVideoDataset
from utils.tucker_utils import recon_not_temporal_batch
from models.loss import recon_loss_fn, core_smooth_loss_fn, recon_temporal_stability_loss_fn, orthogonality_loss_fn
from models.model import TuCaN
from utils.common import save_recon_h264_imageio, set_seed

def load_model(model, optimizer, scheduler, load_dir, local_rank, epoch=-1, is_best=False):
    if not os.path.isdir(load_dir):
        raise ValueError(f"Load directory {load_dir} does not exist.")

    map_loc = f"cuda:{local_rank}" if isinstance(local_rank, int) else local_rank
    model_to_load = model.module if hasattr(model, 'module') else model

    if is_best:
        print(f"Loading best model from {load_dir}")
        best_path = os.path.join(load_dir, "TuCaN_best.pth")
        if not os.path.isfile(best_path):
            raise FileNotFoundError("Best checkpoint not found in directory.")
        model_to_load.load_state_dict(torch.load(best_path, map_location=map_loc))
        optimizer.load_state_dict(torch.load(os.path.join(load_dir, "optimizer_best.pth"), map_location=map_loc))
        scheduler.load_state_dict(torch.load(os.path.join(load_dir, "scheduler_best.pth"), map_location=map_loc))
        epoch_dirs = [d for d in os.listdir(load_dir)
                      if os.path.isdir(os.path.join(load_dir, d)) and d.isdigit()]
        return max(int(d) for d in epoch_dirs) if epoch_dirs else 0

    if epoch == -1:
        print(f"Loading latest model from {load_dir}")
        epoch_dirs = [d for d in os.listdir(load_dir)
                      if os.path.isdir(os.path.join(load_dir, d)) and d.isdigit()]
        if not epoch_dirs:
            raise FileNotFoundError("No checkpoints found in directory.")
        epoch = max(int(d) for d in epoch_dirs)

    epoch_str = str(epoch)
    epoch_dir = os.path.join(load_dir, epoch_str)
    ckpt_path = os.path.join(epoch_dir, f"TuCaN_{epoch_str}.pth")
    print(f"Loading model from {epoch_dir} at epoch {epoch}")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint for epoch {epoch} not found at {epoch_dir}")

    model_to_load.load_state_dict(torch.load(ckpt_path, map_location=map_loc))
    optimizer.load_state_dict(torch.load(os.path.join(epoch_dir, f"optimizer_{epoch_str}.pth"), map_location=map_loc))
    scheduler.load_state_dict(torch.load(os.path.join(epoch_dir, f"scheduler_{epoch_str}.pth"), map_location=map_loc))

    return int(epoch)


def save_model(args, model, optimizer, scheduler, epoch, epoch_losses, epoch_val_losses, val_epochs, save_dir, is_best=False):
    os.makedirs(save_dir, exist_ok=True)
    if is_best:
        torch.save(model.state_dict(), os.path.join(save_dir, f"TuCaN_best.pth"))
        torch.save(optimizer.state_dict(), os.path.join(save_dir, f"optimizer_best.pth"))
        torch.save(scheduler.state_dict(), os.path.join(save_dir, f"scheduler_best.pth"))

    epoch = str(epoch)
    os.makedirs(os.path.join(save_dir, epoch), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, epoch, f"TuCaN_{epoch}.pth"))
    torch.save(optimizer.state_dict(), os.path.join(save_dir, epoch, f"optimizer_{epoch}.pth"))
    torch.save(scheduler.state_dict(), os.path.join(save_dir, epoch, f"scheduler_{epoch}.pth"))

    train_file = os.path.join(save_dir, "train_losses.csv")
    with open(train_file, "w") as f:
        f.write("epoch,total,recon,smooth,recon_ts,ortho,psnr\n")
        for epoch_idx, loss_dict in enumerate(epoch_losses):
            if isinstance(loss_dict, dict):
                f.write(f"{epoch_idx},{loss_dict.get('total', 0.0):.6f},"
                       f"{loss_dict.get('recon', 0.0):.6f},"
                       f"{loss_dict.get('smooth', 0.0):.6f},"
                       f"{loss_dict.get('recon_ts', 0.0):.6f},"
                       f"{loss_dict.get('ortho', 0.0):.6f},"
                       f"{loss_dict.get('psnr', 0.0):.2f}\n")
            else:
                f.write(f"{epoch_idx},{loss_dict:.6f},0.0,0.0,0.0,0.0,0.0\n")

    val_file = os.path.join(save_dir, "val_losses.csv")
    with open(val_file, "w") as f:
        f.write("epoch,total,recon,smooth,recon_ts,ortho,psnr\n")
        for idx, loss_dict in enumerate(epoch_val_losses):
            actual_epoch = val_epochs[idx] if idx < len(val_epochs) else idx
            if isinstance(loss_dict, dict):
                f.write(f"{actual_epoch},{loss_dict.get('total', 0.0):.6f},"
                       f"{loss_dict.get('recon', 0.0):.6f},"
                       f"{loss_dict.get('smooth', 0.0):.6f},"
                       f"{loss_dict.get('recon_ts', 0.0):.6f},"
                       f"{loss_dict.get('ortho', 0.0):.6f},"
                       f"{loss_dict.get('psnr', 0.0):.2f}\n")
            else:
                f.write(f"{actual_epoch},{loss_dict:.6f},0.0,0.0,0.0,0.0,0.0\n")

    with open(os.path.join(save_dir, f"args.txt"), "w") as f:
        for key, value in args.__dict__.items():
            f.write(f"{key}: {value}\n")


def train_epoch(model, dataloader, optimizer, scheduler, pbar, epoch, is_vis_save=False, device="cuda"):
    total_loss = 0
    model.train()

    model_unwrapped = model.module if hasattr(model, 'module') else model

    lam_recon = args.lambda_recon
    lam_smooth = args.lambda_smooth
    lam_ortho = args.lambda_ortho
    lam_recon_ts = args.lambda_recon_temporal

    recon_loss_list = []
    smooth_loss_list = []
    recon_ts_loss_list = []
    ortho_loss_list = []
    psnr_list = []
    first_batch = None
    for i, data_tuple in enumerate(dataloader):
        optimizer.zero_grad()
        frames, condition_core, gt_core, factor0, factor1, factor2, factor3, data_path = data_tuple

        frames = frames.to(device)
        gt_core = gt_core.to(device)
        if gt_core.shape[1] < args.target_T:
            raise ValueError(f"target_T({args.target_T}) > gt_core length({gt_core.shape[1]}).")
        gt_core = gt_core[:, :args.target_T]
        factor1 = factor1.to(device)
        factor2 = factor2.to(device)
        factor3 = factor3.to(device)

        if first_batch is None:
            first_batch = (frames, gt_core, factor1, factor2, factor3)

        basisnet_output, pred_core, pred_recon = model(frames)

        r_loss = recon_loss_fn(
            pred_recon, gt_core, factor1, factor2, factor3,
            motion_weight=args.motion_weight)
        s_loss = core_smooth_loss_fn(pred_core)
        r_ts_loss = recon_temporal_stability_loss_fn(pred_recon)
        o_loss = orthogonality_loss_fn(basisnet_output)

        loss = (lam_recon * r_loss + lam_smooth * s_loss
                + lam_recon_ts * r_ts_loss + lam_ortho * o_loss)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()
        total_loss += loss.item()
        recon_loss_list.append(r_loss.item())
        smooth_loss_list.append(s_loss.item())
        recon_ts_loss_list.append(r_ts_loss.item())
        ortho_loss_list.append(o_loss.item())

        with torch.no_grad():
            gt_recon = torch.einsum('btjkl,bhj,bwk,bcl->bthwc', gt_core, factor1, factor2, factor3)
            mse_val = ((pred_recon - gt_recon) ** 2).mean()
            psnr_val = (-10 * torch.log10(mse_val / 4.0)).item()
            psnr_list.append(psnr_val)

        pbar.set_postfix({
            "rec": f"{sum(recon_loss_list)/len(recon_loss_list):.4f}",
            "smooth": f"{sum(smooth_loss_list)/len(smooth_loss_list):.4f}",
            "psnr": f"{sum(psnr_list)/len(psnr_list):.1f}",
        })
        pbar.update(1)

    if is_vis_save and is_main_process():
        frames, gt_core, factor1, factor2, factor3 = first_batch
        with torch.no_grad():
            _, _, recon = model_unwrapped(frames)
            gt_recon = recon_not_temporal_batch(gt_core, factor1, factor2, factor3)
        save_recon(recon, gt_recon, os.path.join(args.save_dir, args.exp_name, f"vis/train{epoch}"))

    scheduler.step()
    n_batches = len(dataloader)
    return {
        'total': total_loss / n_batches,
        'recon': sum(recon_loss_list) / len(recon_loss_list) if recon_loss_list else 0.0,
        'smooth': sum(smooth_loss_list) / len(smooth_loss_list) if smooth_loss_list else 0.0,
        'recon_ts': sum(recon_ts_loss_list) / len(recon_ts_loss_list) if recon_ts_loss_list else 0.0,
        'ortho': sum(ortho_loss_list) / len(ortho_loss_list) if ortho_loss_list else 0.0,
        'psnr': sum(psnr_list) / len(psnr_list) if psnr_list else 0.0,
    }


def validate_epoch(model, dataloader, pbar, epoch, device="cuda"):
    model_unwrapped = model.module if hasattr(model, 'module') else model
    model_unwrapped.eval()
    total_loss = 0
    recon_loss_list = []
    smooth_loss_list = []
    recon_ts_loss_list = []
    ortho_loss_list = []
    psnr_list = []
    with torch.no_grad():
        for i, data_tuple in enumerate(dataloader):
            frames, condition_core, gt_core, factor0, factor1, factor2, factor3, data_path = data_tuple

            frames = frames.to(device)
            gt_core = gt_core.to(device)
            if gt_core.shape[1] < args.target_T:
                raise ValueError(f"target_T({args.target_T}) > gt_core length({gt_core.shape[1]}).")
            gt_core = gt_core[:, :args.target_T]
            factor1 = factor1.to(device)
            factor2 = factor2.to(device)
            factor3 = factor3.to(device)

            basisnet_output, pred_core, pred_recon = model_unwrapped(frames)

            r_loss = recon_loss_fn(
                pred_recon, gt_core, factor1, factor2, factor3,
                motion_weight=args.motion_weight)
            s_loss = core_smooth_loss_fn(pred_core)
            r_ts_loss = recon_temporal_stability_loss_fn(pred_recon)
            o_loss = orthogonality_loss_fn(basisnet_output)

            loss = (args.lambda_recon * r_loss + args.lambda_smooth * s_loss
                    + args.lambda_recon_temporal * r_ts_loss + args.lambda_ortho * o_loss)

            recon_loss_list.append(r_loss.item())
            smooth_loss_list.append(s_loss.item())
            recon_ts_loss_list.append(r_ts_loss.item())
            ortho_loss_list.append(o_loss.item())
            total_loss += loss.item()

            gt_recon = torch.einsum('btjkl,bhj,bwk,bcl->bthwc', gt_core, factor1, factor2, factor3)
            mse_val = ((pred_recon - gt_recon) ** 2).mean()
            psnr_val = (-10 * torch.log10(mse_val / 4.0)).item()
            psnr_list.append(psnr_val)

            pbar.set_postfix({
                "rec": f"{sum(recon_loss_list)/len(recon_loss_list):.4f}",
                "smooth": f"{sum(smooth_loss_list)/len(smooth_loss_list):.4f}",
                "psnr": f"{sum(psnr_list)/len(psnr_list):.1f}",
            })
            pbar.update(1)

        _, _, recon = model_unwrapped(frames)
        gt_recon = recon_not_temporal_batch(gt_core, factor1, factor2, factor3)
        save_recon(recon, gt_recon, os.path.join(args.save_dir, args.exp_name, f"vis/val{epoch}"))

    model_unwrapped.train()
    n_batches = len(dataloader)
    return {
        'total': total_loss / n_batches,
        'recon': sum(recon_loss_list) / len(recon_loss_list) if recon_loss_list else 0.0,
        'smooth': sum(smooth_loss_list) / len(smooth_loss_list) if smooth_loss_list else 0.0,
        'recon_ts': sum(recon_ts_loss_list) / len(recon_ts_loss_list) if recon_ts_loss_list else 0.0,
        'ortho': sum(ortho_loss_list) / len(ortho_loss_list) if ortho_loss_list else 0.0,
        'psnr': sum(psnr_list) / len(psnr_list) if psnr_list else 0.0,
    }


def visualize_loss(epoch_losses, epoch_val_losses, val_epochs, save_dir, exp_name):
    plt.figure(figsize=(15, 8))

    loss_configs = [
        (1, 'total', 'Total Loss'),
        (2, 'recon', 'Recon Loss'),
        (3, 'smooth', 'Smooth Loss'),
        (4, 'recon_ts', 'Recon Temporal Stability'),
        (5, 'ortho', 'Ortho Loss'),
        (6, 'psnr', 'PSNR (dB)'),
    ]

    for subplot_idx, key, title in loss_configs:
        plt.subplot(2, 3, subplot_idx)
        train_vals = [l.get(key, l) if isinstance(l, dict) else (l if key == 'total' else 0.0) for l in epoch_losses]
        plt.plot(range(len(train_vals)), train_vals, label="Train", linewidth=0.8)
        if key in ('total', 'psnr') and epoch_val_losses:
            val_vals = [l.get(key, l) if isinstance(l, dict) else l for l in epoch_val_losses]
            plt.plot(val_epochs, val_vals, label="Val", marker='o', markersize=3)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(title)
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, exp_name, "loss.png"))
    plt.close()

def save_recon(recon, gt_recon, save_path, fps=10, vis_num=5):
    os.makedirs(save_path, exist_ok=True)
    for b in range(min(recon.shape[0], vis_num)):
        save_recon_h264_imageio(recon[b], os.path.join(save_path, f"recon_{b}.mp4"), fps)
        save_recon_h264_imageio(gt_recon[b], os.path.join(save_path, f"gt_{b}.mp4"), fps)


def run(args):
    set_seed(args.seed)
    rank, local_rank, world_size = setup_ddp()
    print(f"Rank: {rank}, Local Rank: {local_rank}, World Size: {world_size}")
    os.makedirs(os.path.join(args.save_dir, args.exp_name), exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, args.exp_name, "vis"), exist_ok=True)

    model = TuCaN(tucker_rank=args.tucker_rank,
                    img_shape=(3, 128, 128),
                    target_T=args.target_T,
                    cond_ch=args.cond_ch,
                    film_dim=args.film_dim,
                    base_ch=args.base_ch,
                    n_enc_res=args.n_enc_res,
                    n_spatial_bases=args.n_spatial_bases,
                    temporal_ch=args.temporal_ch,
                    n_temporal_res=args.n_temporal_res,
                    n_attn_layers=args.n_attn_layers,
                    n_heads=args.n_heads,
                    spatial_pool=args.spatial_pool,
                    n_refine_res=args.n_refine_res,
                    fe_base_ch=args.fe_base_ch,
                    factor_ch_mult=args.factor_ch_mult,
                    factor_n_res=args.factor_n_res,
                    use_motion_hint=args.use_motion_hint,
                    predict_space=args.predict_space,
                    refiner_ch=args.refiner_ch,
                    dropout=args.dropout,
                    causal=not args.no_causal_mask).to(local_rank)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    model_unwrapped = model.module if hasattr(model, 'module') else model
    base_factor_params = [model_unwrapped.base_uh, model_unwrapped.base_uw, model_unwrapped.base_uc]
    factor_head_params = (list(model_unwrapped.factor_fuse.parameters())
                          + [model_unwrapped.factor_film.weight, model_unwrapped.factor_film.bias]
                          + list(model_unwrapped.uh_head.parameters())
                          + list(model_unwrapped.uw_head.parameters())
                          + list(model_unwrapped.uc_head.parameters()))
    core_params = (list(model_unwrapped.frame_encoder.parameters())
                   + list(model_unwrapped.corenet.parameters())
                   + list(model_unwrapped.core_post_refine.parameters())
                   + list(model_unwrapped.recon_refiner.parameters()))
    optimizer = optim.Adam([
        {'params': base_factor_params,  'lr': args.lr_factor,    'weight_decay': args.weight_decay},
        {'params': factor_head_params,  'lr': args.lr_core,      'weight_decay': args.weight_decay},
        {'params': core_params,         'lr': args.lr_core,      'weight_decay': args.weight_decay},
    ])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    start_epoch = 0
    if args.load_dir is not None:
        start_epoch = load_model(model, optimizer, scheduler, args.load_dir, local_rank, args.load_epoch, args.load_best)
        start_epoch += 1

    dataset = TuckerVideoDataset(root=args.data_dir, split="train")
    sample_gt_core = dataset[0][2]
    available_T = sample_gt_core.shape[0]
    if args.target_T > available_T:
        raise ValueError(f"target_T({args.target_T}) cannot exceed dataset T({available_T}).")

    sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, sampler=sampler)

    val_dataset = TuckerVideoDataset(root=args.data_dir, split="val")
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    if is_main_process():
        print(f"Train Dataset: {len(dataset)}")
        print(f"Validation Dataset: {len(val_dataset)}")

    epoch_losses = []
    epoch_val_losses = []
    val_epochs = []
    best_val_psnr = 0.0
    model.train()
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        with tqdm(total=len(dataloader), desc=f"Epoch {epoch}", disable=not is_main_process()) as pbar:
            loss_dict = train_epoch(model, dataloader, optimizer, scheduler, pbar, epoch, is_vis_save=epoch % args.vis_interval == 0, device=local_rank)
            epoch_losses.append(loss_dict)

        if dist.is_initialized():
            dist.barrier()

        if epoch % args.val_interval == 0 and is_main_process():
            with tqdm(total=len(val_dataloader), desc=f"Validation Epoch {epoch}") as pbar:
                val_loss_dict = validate_epoch(model, val_dataloader, pbar, epoch, device=local_rank)
            epoch_val_losses.append(val_loss_dict)
            val_epochs.append(epoch)

            current_val_psnr = val_loss_dict.get('psnr', 0.0) if isinstance(val_loss_dict, dict) else 0.0
            if current_val_psnr > best_val_psnr:
                best_val_psnr = current_val_psnr
                model_to_save = model.module if hasattr(model, 'module') else model
                save_model(
                    args, model_to_save, optimizer, scheduler, epoch,
                    epoch_losses, epoch_val_losses, val_epochs,
                    os.path.join(args.save_dir, args.exp_name),
                    is_best=True
                )
                print(f"[Epoch {epoch}] Best model saved (val_psnr={current_val_psnr:.2f} dB)")

        if epoch % args.vis_interval == 0 and is_main_process():
            visualize_loss(epoch_losses, epoch_val_losses, val_epochs, args.save_dir, args.exp_name)

        if epoch % args.save_interval == 0 and is_main_process():
            model_to_save = model.module if hasattr(model, 'module') else model
            save_model(
                args, model_to_save, optimizer, scheduler, epoch,
                epoch_losses, epoch_val_losses, val_epochs,
                os.path.join(args.save_dir, args.exp_name),
                is_best=False
            )
            print(f"[Epoch {epoch}] Checkpoint saved")

        if dist.is_initialized():
            dist.barrier()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./datas/decomposed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tucker_rank", type=tuple, default=(64, 64, 1))
    parser.add_argument("--epochs", type=int, default=5001)
    parser.add_argument("--lr_factor", type=float, default=7e-3)
    parser.add_argument("--lr_core", type=float, default=7e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lambda_recon", type=float, default=5.0)
    parser.add_argument("--lambda_smooth", type=float, default=5.0)
    parser.add_argument("--lambda_recon_temporal", type=float, default=5.0)
    parser.add_argument("--lambda_ortho", type=float, default=10.0)
    parser.add_argument("--motion_weight", type=float, default=50.0)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--grad_clip", type=float, default=20.0)
    parser.add_argument("--val_interval", type=int, default=10)
    parser.add_argument("--vis_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--load_dir", type=str, default=None)
    parser.add_argument("--load_epoch", type=int, default=-1)
    parser.add_argument("--load_best", action="store_true", default=False)
    parser.add_argument("--use_motion_hint", action="store_true", default=True)
    parser.add_argument("--no_motion_hint", dest="use_motion_hint", action="store_false")
    parser.add_argument("--target_T", type=int, default=100)
    parser.add_argument("--cond_ch", type=int, default=256)
    parser.add_argument("--base_ch", type=int, default=256)
    parser.add_argument("--n_enc_res", type=int, default=6)
    parser.add_argument("--n_spatial_bases", type=int, default=128)
    parser.add_argument("--temporal_ch", type=int, default=192)
    parser.add_argument("--n_temporal_res", type=int, default=4)
    parser.add_argument("--n_attn_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--spatial_pool", type=int, default=8)
    parser.add_argument("--n_refine_res", type=int, default=3)
    parser.add_argument("--film_dim", type=int, default=384)
    parser.add_argument("--fe_base_ch", type=int, default=160)
    parser.add_argument("--factor_ch_mult", type=int, default=4)
    parser.add_argument("--factor_n_res", type=int, default=8)
    parser.add_argument("--refiner_ch", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no_causal_mask", action="store_true", default=True)
    parser.add_argument("--predict_space", type=str, default="raw",
                        choices=["raw", "log1p", "cbrt", "dlog"])
    parser.add_argument("--save_dir", type=str, default="./experiments")
    parser.add_argument("--exp_name", type=str, default=None)
    args = parser.parse_args()
    if args.exp_name is None:
        args.exp_name = str(int(time.time())) + "_exp"

    try:
        run(args)
    finally:
        cleanup_ddp()
