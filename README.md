# TuCaN (Tucker Causal Network)

Tucker-decomposition-based video reconstruction model with
learned spatial factors and a temporal core network, optionally
with **causal temporal masking**.

---

## Requirements & Installation

- Python 3.8+
- CUDA (for GPU training)
- PyTorch 2.x with CUDA

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Project layout

```text
.
├── train.py           # Training entry
├── run_train.sh       # Multi-GPU training launcher
├── diagnose.py        # Factor vs core diagnosis
├── ablation_eval.py   # Causal vs bidirectional comparison (scripted)
├── make_notebook.py   # Generates evaluate.ipynb
├── datas/
│   └── pre_process.py # Tucker decomposition (raw video → .pth)
├── models/
│   ├── model.py       # TuCaN
│   ├── corenet.py     # CoreNet
│   ├── loss.py        # Loss functions
│   └── basisnet.py
└── utils/
    ├── dataset.py     # TuckerVideoDataset, TensorVideoDataset
    ├── tucker_utils.py
    ├── common.py
    └── utils_ddp.py   # DDP setup
```

---

## 1. Data preparation

TuCaN consumes **Tucker-decomposed videos** (`.pth` files with core + factors).
You can either **download a preprocessed dataset** or **generate it from raw videos**.

### 1-1. Download preprocessed dataset (recommended)

Preprocessed dataset (train/val splits) can be downloaded from:

- `https://drive.google.com/file/d/1laeevgEfjGJ5iIiQwIAVy1j9P3wgFPj6/view?usp=sharing`

Unzip and organize as:

```text
/path/to/data/
  train/
    sample_0.pth
    sample_1.pth
    ...
  val/
    sample_0.pth
    ...
```

Then point `--data_dir` to `/path/to/data`.

### 1-2. Generate decomposed data from raw videos

Raw videos should be organized as:

```text
/path/to/raw/
  train/
    sample_0.mp4
    sample_1.mp4
    ...
  val/
    sample_0.mp4
    ...
```

Run Tucker decomposition to produce `.pth` files (one per video):

```bash
cd /path/to/project
python -c "
from datas.pre_process import pre_process
from utils.dataset import TensorVideoDataset

root = './datas/raw'
out_dir = './datas/decomposed'
rank = (64, 64, 1)

for split in ['train', 'val']:
    ds = TensorVideoDataset(root=root, split=split)
    paths = [ds[i] for i in range(len(ds))]
    pre_process(paths, rank=rank, output_dir=out_dir + '/' + split, absorb_temporal=True)
"
```

Or with an explicit list of video paths:

```python
from datas.pre_process import pre_process

paths = ['video1.mp4', 'video2.mp4']
pre_process(
    paths,
    rank=(64, 64, 1),
    output_dir='./datas/decomposed/train',
    absorb_temporal=True,
)
```

Expected layout after decomposition:

```text
datas/decomposed/
  train/
    sample_0.pth
    sample_1.pth
  val/
    sample_0.pth
    ...
```

---

## 2. Training

### Single-GPU training

```bash
torchrun --nproc_per_node=1 train.py \
  --data_dir ./datas/decomposed \
  --save_dir ./experiments \
  --epochs 100
```

### Multi-GPU training (e.g., 4 GPUs)

```bash
bash run_train.sh
# or
torchrun --nproc_per_node=4 train.py \
  --data_dir ./datas/decomposed \
  --save_dir ./experiments
```

### Important training options

- `--data_dir` – path to decomposed data (train/val with `.pth` files)
- `--save_dir` – experiment root (default: `./experiments`)
- `--exp_name` – run name (default: timestamp-based)
- `--epochs` – max epochs (default: 5001)
- `--batch_size` – batch size (default: 16)
- `--target_T` – number of frames used by TuCaN (default: 100)
- `--load_dir` – resume from checkpoint directory
- `--load_best` – load best checkpoint instead of latest
- `--no_causal_mask` – use **bidirectional** temporal attention (ablation)
- `--no_motion_hint` / `--use_motion_hint` – toggle motion hint usage

### Resume from best checkpoint

```bash
torchrun --nproc_per_node=1 train.py \
  --data_dir ./datas/decomposed \
  --load_dir ./experiments/<exp_name> \
  --load_best \
  --exp_name my_resume_run
```

### Outputs under `save_dir/exp_name/`

- `TuCaN_best.pth`, `optimizer_best.pth`, `scheduler_best.pth`
- `{epoch}/TuCaN_{epoch}.pth` (every `--save_interval`)
- `train_losses.csv`, `val_losses.csv`, `args.txt`
- `vis/` – reconstruction videos (H.264)
- `loss.png` – loss curves

---

## 3. Diagnosis: factor vs core bottleneck

You can check whether reconstruction quality is limited by
the **spatial factors** or by the **temporal core**:

```bash
python diagnose.py ./experiments/<exp_name> --n_samples 10
```

Optional:

- `--ckpt /path/to/TuCaN_best.pth` to specify a particular checkpoint.

This script reports PSNR for:

- GT factor + predicted core
- predicted factor + GT core

so you can see which component is the main bottleneck.

---

## 4. Ablation: causal vs bidirectional

You can compare two experiments (e.g., **causal** vs **no causal mask**)
in two ways.

### 4-1. Scripted ablation (`ablation_eval.py`)

```bash
python ablation_eval.py \
  --causal_dir ./experiments/causal_run \
  --bidir_dir  ./experiments/bidir_run \
  --data_dir   ./datas/decomposed \
  --split val \
  --n_samples 0 \
  --out_dir   ./ablation_results
```

- `--n_samples 0` uses the full validation set.
- Results and per-frame curves are written to `--out_dir`.

### 4-2. Notebook-based ablation (paper-ready)

The notebook `paper_figures.ipynb` contains a dedicated section:

- **Section 10 – Ablation: TuCaN (causal) vs TuCaN-Bidir**

Running that section:

- evaluates **PSNR / SSIM / LPIPS / temporal consistency** on the test split
  versus **raw video**, and
- generates a per-frame PSNR plot:
  `fig/ablation_psnr_curve.png`.

This is the path used for the paper’s ablation table & figure.

---

## 5. Evaluation notebook (PSNR / SSIM / LPIPS)

To get detailed evaluation metrics and per-frame curves for a single run:

1. Generate the notebook:

```bash
python make_notebook.py
```

2. Open `evaluate.ipynb` and set:

- `EXP_DIR` – experiment directory, e.g. `./experiments/<exp_name>`
- `DATA_DIR` – decomposed data, e.g. `./datas/decomposed`
- `CKPT_EPOCH` – `'best'` or an epoch number

3. Run the cells to get:

- per-sample and per-frame **PSNR / SSIM / LPIPS**
- metric distributions
- optionally saved reconstructions.

---

## 6. Minimal run (quick sanity check)

With already decomposed data in `./datas/decomposed`:

```bash
torchrun --nproc_per_node=1 train.py \
  --data_dir ./datas/decomposed \
  --save_dir ./experiments \
  --epochs 2 \
  --batch_size 2 \
  --val_interval 1 \
  --save_interval 1
```

Then run a quick diagnosis:

```bash
python diagnose.py ./experiments/<latest_exp_name> --n_samples 1
```

Replace `<latest_exp_name>` with the directory name created under `./experiments`.

This should finish quickly and verify that your environment and data
pipeline are working end-to-end.
