# Tensor PPO 2048

![Training Curve](plots/train_result.png)
![PPO Final Tile Distribution](plots/ppo_final_tile_distribution.png)

A PyTorch implementation of Proximal Policy Optimization (PPO) for playing 2048, using a fully vectorized LUT-based environment with optional Triton kernels, legal-action masking, and one-hot exponent encoding. Trained for **12,000 updates** total (~3.75 hours) on a single RTX 6000 Ada (2,048 parallel envs × 64 steps ≈ 1.57B transitions, pure model-free PPO with zero search and zero reward shaping), our greedy policy reaches **2048 in 99.5%** of games, **4096 in 98.6%**, **8192 in 91.1%**, and **16384 in 59.0%** (average score **251,622**, median **281,690**, max **394,508** over 1,000 full games).

## Results (1,000 greedy evaluation episodes)

| Metric | Value |
|--------|-------|
| Mean score | 251,622.2 (median 281,690.0, max 394,508.0) |
| Mean steps / episode | 9,815.9 |
| `>= 512` | 100.0% (1000/1000) |
| `>= 1024` | 99.9% (999/1000) |
| `>= 2048` | 99.5% (995/1000) |
| `>= 4096` | 98.6% (986/1000) |
| `>= 8192` | 91.1% (911/1000) |
| `>= 16384` | 59.0% (590/1000) |

### Environment Throughput (`batch=2048`, RTX 6000 Ada)

| Backend | Steps / sec | Latency / step |
|---------|-------------|----------------|
| PyTorch LUT (GPU) | 773,750 | 2.647 ms |
| Triton LUT kernel (GPU) | 1,190,812 | 1.720 ms |

## Authorship
This repo contains code for the Final Project of STATS-303 Statistical Machine Learning at Duke KunShan University.
Author: Shengyang Wang, Xudong Chen

## Directory Structure

```
.
├── models/           # Trained model checkpoints (.pth files)
├── plots/           # Performance plots and visualizations
├── tests/           # Test files
├── ppo2048.py      # Main PPO implementation
├── vector2048_env.py # Vectorized 2048 environment
├── evaluate.py      # Evaluation script
├── triton_kernels.py # Triton kernel implementations
├── mpc2048.py      # Model Predictive Control implementation
├── dqn2048.py      # DQN implementation
├── random2048.py   # Random policy implementation
├── ablation.py     # Ablation study script
├── benchmark.py    # Performance benchmarking
└── requirements.txt # Python dependencies
```

## Usage

1. Training PPO:
```bash
python ppo2048.py # On a single GPU, --com_reward if you want to enable a more sophisticated reward (Performance not increasing much)
```
Or with multiple gpu:
```bash
torchrun --nproc_per_node=8
```
2. Evaluating a trained model:
```bash
python evaluate.py --policy ppo --ppo-model models/ppo2048.pth --episodes 1000 --temperature 0.0
```

3. Running tests:
```bash
python -m pytest tests/
```

## Model Files

Trained models are stored in the `models/` directory:
- `ppo2048_final.pth`: Final trained PPO model
- `dqn2048.pth`: Trained DQN model
- Intermediate checkpoints: `ppo2048_epN.pth`

## Performance Plots

Training and evaluation plots are saved in the `plots/` directory:
- `*_reward_plot.png`: Reward curves
- `*_maxtile_plot.png`: Maximum tile achieved
- `*_tile_distribution.png`: Tile distribution statistics

## Installation

1. Create a conda/venv and install:
   ```bash
   pip install -r requirements.txt
   ```

## Single‑GPU (or CPU/MPS) Training

```bash
python ppo2048.py
```

This will use CUDA if available, else MPS (on Apple Silicon), else CPU.

## Multi‑GPU Distributed Training

Ensure you have `torchrun` (PyTorch >=1.9).

Example: train on 8 GPUs:

```bash
torchrun --nproc_per_node=8 ppo2048.py
```

- This will automatically set `WORLD_SIZE=8` and `LOCAL_RANK` for each process.
- The script splits `4096` envs evenly across GPUs (`4096/8=512` envs per GPU).
- Only the _rank 0_ process prints logs and saves the model (`ppo2048.pth`).

## Evaluation

```bash
python evaluate.py
```

Plays one greedy game and renders with Pygame.

## TensorBoard Logging

During training the script logs a wealth of metrics to TensorBoard via `SummaryWriter`, stored under the default `runs/` directory.

To launch TensorBoard (from the project root):
```bash
tensorboard --logdir=runs
```

Available metrics:
- **Performance/avg_return**: mean episode return
- **Performance/max_tile**: maximum tile reached in the batch
- **Loss/policy**: average policy loss per PPO epoch
- **Loss/value**: average value loss per PPO epoch
- **Loss/entropy**: average policy entropy per PPO epoch
- **Distributions/returns**, **Distributions/advantages**, **Distributions/actions**: histograms of batched returns, advantages, and chosen actions 

## How to Cite

If you use this codebase in your research or projects, please cite it as follows:

```
@misc{TensorPPO2048,
  author = {Shengyang Wang and Xudong Chen},
  title = {Tensor PPO 2048: A PyTorch implementation of Proximal Policy Optimization for 2048},
  year = {2024},
  howpublished = {\url{https://github.com/Wangshengyang2004/Tensor_PPO_2048}}
}
```

Repository: [https://github.com/Wangshengyang2004/Tensor_PPO_2048](https://github.com/Wangshengyang2004/Tensor_PPO_2048)

Authorship: Shengyang Wang, Xudong Chen 