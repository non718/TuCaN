import imageio
import torch
import numpy as np
import random

def save_recon_h264_imageio(recon, save_path, fps):
    if torch.is_tensor(recon):
        recon = recon.detach().cpu().numpy()
    recon = np.clip((recon + 1) * 0.5 * 255.0, 0, 255).astype(np.uint8)

    writer = imageio.get_writer(
        save_path,
        fps=fps,
        codec="libx264",
        format="FFMPEG",
        pixelformat="yuv420p",
        output_params=[
            "-profile:v", "high",
            "-crf", "18"
        ]
    )

    for frame in recon:
        writer.append_data(frame)
    writer.close()

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)