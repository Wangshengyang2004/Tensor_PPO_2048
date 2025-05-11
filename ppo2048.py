# ppo2048.py
import argparse
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.distributions import Categorical
from torch.nn.parallel import DistributedDataParallel as DDP
from vector2048_env import Vector2048Env
from triton_kernels import compute_shaped_rewards, compute_gae_advantages

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

# Enable CuDNN autotuner and TF32 tensor cores for float32 matmuls
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

NUM_EXPONENT_BINS = 16  # 0 (empty), 1 (2), 2 (4), ..., 15 (32768)

# D4 symmetry action permutations for actions: 0=Up, 1=Right, 2=Down, 3=Left.
# D4_ACTION_PERM[sym][old_action] = new_action in transformed board.
D4_ACTION_PERM = [
    [0, 1, 2, 3],  # 0: identity
    [3, 0, 1, 2],  # 1: rot90 CCW x1
    [2, 3, 0, 1],  # 2: rot90 CCW x2
    [1, 2, 3, 0],  # 3: rot90 CCW x3
    [0, 3, 2, 1],  # 4: flip horizontal
    [1, 0, 3, 2],  # 5: rot90 CCW x1, flip horizontal
    [2, 1, 0, 3],  # 6: rot90 CCW x2, flip horizontal
    [3, 2, 1, 0],  # 7: rot90 CCW x3, flip horizontal
]
D4_INV_PERM = [
    [D4_ACTION_PERM[s].index(a) for a in range(4)] for s in range(8)
]


def apply_d4_board(states: torch.Tensor, sym_id: int) -> torch.Tensor:
    """Apply D4 symmetry `sym_id` in 0..7 to a batch of boards (B, H, W)."""
    k = sym_id % 4
    flip = sym_id >= 4
    out = torch.rot90(states, k=k, dims=(1, 2)) if k else states
    if flip:
        out = torch.flip(out, dims=(2,))
    return out


def apply_d4_legal(legal: torch.Tensor, sym_id: int) -> torch.Tensor:
    """Permute (B, 4) legal action mask to match `apply_d4_board(states, sym_id)`."""
    inv = D4_INV_PERM[sym_id]
    return legal[:, inv]


def apply_d4_probs_back(log_probs_sym: torch.Tensor, sym_id: int) -> torch.Tensor:
    """Un-permute log_probs computed on `apply_d4_board(s, sym_id)` back to original orientation."""
    perm = D4_ACTION_PERM[sym_id]
    return log_probs_sym[:, perm]


def encode_board(x: torch.Tensor) -> torch.Tensor:
    """
    Encode board tensor (B, H, W) of tile values {0, 2, 4, ...} into
    one-hot exponent planes (B, 16, H, W).
    """
    if x.dim() == 4 and x.size(1) == NUM_EXPONENT_BINS:
        return x.float()
    if x.dim() == 2:
        x = x.unsqueeze(0)
    exps = torch.where(
        x == 0,
        torch.zeros_like(x, dtype=torch.int64),
        torch.round(torch.log2(x.float().clamp(min=1.0))).to(torch.int64),
    ).clamp(0, NUM_EXPONENT_BINS - 1)
    return F.one_hot(exps, num_classes=NUM_EXPONENT_BINS).permute(0, 3, 1, 2).float()


def _init_layer(layer, std=math.sqrt(2.0), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class SharedBackbone(nn.Module):
    """
    Convolutional backbone tailored for 4x4 2048 boards (no BatchNorm to avoid
    train/eval statistics mismatch in PPO).
    """

    def __init__(self, grid_size=4, hidden_size=512, num_res_blocks=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_res_blocks = num_res_blocks
        self.conv_h = _init_layer(nn.Conv2d(NUM_EXPONENT_BINS, 128, kernel_size=(1, 2)))
        self.conv_v = _init_layer(nn.Conv2d(NUM_EXPONENT_BINS, 128, kernel_size=(2, 1)))
        self.conv_sq = _init_layer(nn.Conv2d(NUM_EXPONENT_BINS, 128, kernel_size=(2, 2)))
        self.conv_h2 = _init_layer(nn.Conv2d(128, 128, kernel_size=(1, 2)))
        self.conv_v2 = _init_layer(nn.Conv2d(128, 128, kernel_size=(2, 1)))

        flat_dim = (
            128 * grid_size * (grid_size - 1)          # conv_h
            + 128 * (grid_size - 1) * grid_size        # conv_v
            + 128 * (grid_size - 1) * (grid_size - 1)  # conv_sq
            + 128 * grid_size * (grid_size - 2)        # conv_h2
            + 128 * (grid_size - 2) * grid_size        # conv_v2
        )
        self.input_proj = nn.Sequential(
            _init_layer(nn.Linear(flat_dim, hidden_size)),
            nn.ReLU(),
        )
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                _init_layer(nn.Linear(hidden_size, hidden_size)),
                nn.ReLU(),
                _init_layer(nn.Linear(hidden_size, hidden_size), std=1.0),
            )
            for _ in range(num_res_blocks)
        ])

    def forward(self, x):
        h = encode_board(x)
        f_h = F.relu(self.conv_h(h))
        f_v = F.relu(self.conv_v(h))
        f_sq = F.relu(self.conv_sq(h))
        f_h2 = F.relu(self.conv_h2(f_h))
        f_v2 = F.relu(self.conv_v2(f_v))
        feat = torch.cat(
            [f_h.flatten(1), f_v.flatten(1), f_sq.flatten(1), f_h2.flatten(1), f_v2.flatten(1)],
            dim=1,
        )
        z = self.input_proj(feat)
        for block in self.res_blocks:
            z = F.relu(z + block(z))
        return z


class PPOAgent(nn.Module):
    def __init__(self, grid_size=4, num_envs=1, hidden_size=512, num_res_blocks=2):
        super().__init__()
        self.grid_size = grid_size
        self.num_actions = 4
        self.num_envs = num_envs
        self.hidden_size = hidden_size
        self.num_res_blocks = num_res_blocks

        self.backbone = SharedBackbone(
            grid_size=grid_size, hidden_size=hidden_size, num_res_blocks=num_res_blocks
        )
        self.policy_head = _init_layer(nn.Linear(hidden_size, self.num_actions), std=0.01)
        self.value_head = _init_layer(nn.Linear(hidden_size, 1), std=1.0)

    def _masked_log_probs(self, logits, legal_actions=None):
        if legal_actions is not None:
            mask = legal_actions.bool()
            any_legal = mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(any_legal, mask, torch.ones_like(mask))
            logits = logits.masked_fill(~safe_mask, -1e9)
        return F.log_softmax(logits, dim=-1)

    def get_value(self, x):
        feat = self.backbone(x)
        return self.value_head(feat).squeeze(-1)

    def get_action_and_value(self, x, action=None, legal_actions=None, greedy=False):
        feat = self.backbone(x)
        logits = self.policy_head(feat)
        log_probs = self._masked_log_probs(logits, legal_actions)
        policy_dist = Categorical(logits=log_probs)
        if action is None:
            action = log_probs.argmax(dim=-1) if greedy else policy_dist.sample()
        value = self.value_head(feat).squeeze(-1)
        return action, policy_dist.log_prob(action), policy_dist.entropy(), value

    def forward(self, x, action=None, legal_actions=None):
        if action is not None:
            return self.get_action_and_value(x, action=action, legal_actions=legal_actions)
        feat = self.backbone(x)
        logits = self.policy_head(feat)
        log_probs = self._masked_log_probs(logits, legal_actions)
        value = self.value_head(feat).squeeze(-1)
        return log_probs, value


def log_model_info(agent, writer):
    if writer is not None:
        core = agent.module if hasattr(agent, 'module') else agent
        total_params = sum(p.numel() for p in core.parameters())
        writer.add_text('Model/arch', str(core), 0)
        writer.add_scalar('Model/param_count', total_params, 0)


def train(
    agent,
    use_shaping=False,
    seed=42,
    epochs=3000,
    rollout_length=64,
    global_num_envs=2048,
    ppo_epochs=4,
    minibatch_size=8192,
    lr=3e-4,
    lr_min=1e-5,
    gamma=0.999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.01,
    ent_coef_end=0.002,
    vf_coef=0.5,
    sym_coef=0.0,
    reward_scale=1.0 / 256.0,
    max_grad_norm=0.5,
    log_interval=25,
    ckpt_interval=500,
    writer=None,
    max_tile=None,
    save_path='models/ppo2048.pth',
):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    core_agent = agent.module if hasattr(agent, 'module') else agent
    rank0 = not distributed or local_rank == 0

    grid_size = 4
    num_envs = global_num_envs // world_size
    if torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}' if distributed else 'cuda')
    elif torch.backends.mps.is_available() and not distributed:
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    env = Vector2048Env(num_envs, grid_size, device)
    save_dir = os.path.dirname(save_path) or '.'
    os.makedirs(save_dir, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(save_path))

    if rank0 and writer is not None:
        log_model_info(agent, writer)

    optimizer = optim.AdamW(agent.parameters(), lr=lr, eps=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr_min)

    state, done = env.reset()
    historical_max_tile = 0
    best_ep_ret = -1.0

    ep_returns = torch.zeros(num_envs, device=device)
    recent_ep_returns = []
    recent_ep_max_tiles = []

    states_buf = torch.empty(rollout_length, num_envs, grid_size, grid_size, device=device, dtype=torch.int64)
    actions_buf = torch.empty(rollout_length, num_envs, dtype=torch.int64, device=device)
    legal_buf = torch.empty(rollout_length, num_envs, 4, dtype=torch.bool, device=device)
    raw_rewards_buf = torch.empty(rollout_length, num_envs, device=device)
    rewards_buf = torch.empty(rollout_length, num_envs, device=device)
    dones_buf = torch.empty(rollout_length, num_envs, device=device)
    values_buf = torch.empty(rollout_length, num_envs, device=device)
    logp_buf = torch.empty(rollout_length, num_envs, device=device)

    amp_enabled = device.type == 'cuda'
    ep_iter = tqdm(range(1, epochs + 1), desc="PPO Updates") if rank0 else range(1, epochs + 1)

    for ep in ep_iter:
        frac = (ep - 1) / max(1, epochs - 1)
        curr_ent_coef = ent_coef + (ent_coef_end - ent_coef) * frac

        # ---- 1. Collect on-policy rollout ----
        for t in range(rollout_length):
            legal_actions = env.get_legal_actions(state)
            with torch.no_grad():
                action, logp, _, val = core_agent.get_action_and_value(
                    state, legal_actions=legal_actions
                )

            next_state, raw_rew, done = env.step(action)
            if max_tile is not None:
                max_vals = next_state.view(num_envs, -1).max(dim=1)[0]
                done = done | (max_vals >= max_tile)

            rew = raw_rew
            if use_shaping:
                shaped_rew, _, _, _ = compute_shaped_rewards(state, next_state, raw_rew)
                rew = shaped_rew

            scaled_rew = rew * reward_scale

            states_buf[t].copy_(state)
            actions_buf[t].copy_(action)
            legal_buf[t].copy_(legal_actions)
            raw_rewards_buf[t].copy_(raw_rew)
            rewards_buf[t].copy_(scaled_rew)
            dones_buf[t].copy_(done.float())
            values_buf[t].copy_(val)
            logp_buf[t].copy_(logp)

            ep_returns += raw_rew
            curr_max_tile = int(next_state.max().item())
            if curr_max_tile > historical_max_tile:
                historical_max_tile = curr_max_tile

            if done.any():
                if rank0:
                    finished_rets = ep_returns[done].detach().cpu().tolist()
                    finished_tiles = next_state[done].view(-1, grid_size * grid_size).max(dim=1)[0].detach().cpu().tolist()
                    recent_ep_returns.extend(finished_rets)
                    recent_ep_max_tiles.extend(finished_tiles)
                ep_returns[done] = 0.0
                state, done = env.reset_indices(done)
            else:
                state = next_state

        # ---- 2. Compute GAE advantages & returns ----
        with torch.no_grad():
            next_val = core_agent.get_value(state)
        advantages_t, returns_t = compute_gae_advantages(
            rewards_buf, values_buf, dones_buf, next_val, gamma, gae_lambda
        )

        # ---- 3. Flatten rollout & run K PPO epochs over shuffled minibatches ----
        batch_size = rollout_length * num_envs
        b_states = states_buf.reshape(batch_size, grid_size, grid_size)
        b_actions = actions_buf.reshape(batch_size)
        b_legal = legal_buf.reshape(batch_size, 4)
        b_logp_old = logp_buf.reshape(batch_size).detach()
        b_values_old = values_buf.reshape(batch_size).detach()
        b_returns = returns_t.reshape(batch_size).detach()
        b_advantages = advantages_t.reshape(batch_size).detach()
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std(unbiased=False) + 1e-8)

        mb_size = min(minibatch_size, batch_size)
        policy_losses, value_losses, entropies, clipfracs, kls, sym_losses = [], [], [], [], [], []

        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                mb_idx = perm[start:start + mb_size]
                mb_states = b_states[mb_idx]
                mb_actions = b_actions[mb_idx]
                mb_legal = b_legal[mb_idx]
                mb_logp_old = b_logp_old[mb_idx]
                mb_adv = b_advantages[mb_idx]
                mb_ret = b_returns[mb_idx]
                mb_val_old = b_values_old[mb_idx]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_enabled):
                    # Exact PPO objective on original orientation (zero ratio bias)
                    _, new_logp, entropy, new_val = agent(mb_states, mb_actions, mb_legal)
                    log_ratio = (new_logp - mb_logp_old).float()
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > clip_eps).float().mean()

                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    vpred = new_val.float().view(-1)
                    v_unclipped = (vpred - mb_ret).pow(2)
                    v_clipped = mb_val_old + torch.clamp(vpred - mb_val_old, -clip_eps, clip_eps)
                    v_clipped_loss = (v_clipped - mb_ret).pow(2)
                    value_loss = 0.5 * torch.max(v_unclipped, v_clipped_loss).mean()

                    ent_loss = entropy.float().mean()
                    loss = policy_loss + vf_coef * value_loss - curr_ent_coef * ent_loss

                    # D4 symmetry auxiliary loss (equivariant policy + invariant critic)
                    sym_loss_val = 0.0
                    if sym_coef > 0.0:
                        sym_id = int(torch.randint(1, 8, (1,)).item())
                        sym_states = apply_d4_board(mb_states, sym_id)
                        sym_legal = apply_d4_legal(mb_legal, sym_id)
                        with torch.no_grad():
                            orig_logp_all, _ = agent(mb_states, legal_actions=mb_legal)
                            orig_probs = orig_logp_all.float().exp()
                        sym_logp_all, sym_val = agent(sym_states, legal_actions=sym_legal)
                        sym_logp_back = apply_d4_probs_back(sym_logp_all.float(), sym_id)
                        # Forward KL over legal actions: sum_a p(a|s) * (log p(a|s) - log p(T(a)|T(s)))
                        mask_f = mb_legal.float()
                        kl_sym = (orig_probs * (orig_logp_all.float() - sym_logp_back) * mask_f).sum(dim=-1).mean()
                        # Critic directly trained on symmetric board against exact return target (unbiased!)
                        v_sym = sym_val.float().view(-1)
                        v_sym_loss = 0.5 * (v_sym - mb_ret).pow(2).mean()
                        sym_loss = kl_sym + 0.5 * v_sym_loss
                        loss = loss + sym_coef * sym_loss
                        sym_loss_val = sym_loss.item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(ent_loss.item())
                clipfracs.append(clipfrac.item())
                kls.append(approx_kl.item())
                if sym_coef > 0.0:
                    sym_losses.append(sym_loss_val)

        scheduler.step()

        # ---- 4. Logging & Checkpointing ----
        if rank0 and (ep % log_interval == 0 or ep == 1 or ep == epochs):
            rollout_ret = raw_rewards_buf.sum(dim=0).mean().item()
            curr_max = int(state.max().item())
            p_loss = float(np.mean(policy_losses))
            v_loss = float(np.mean(value_losses))
            ent = float(np.mean(entropies))
            cf = float(np.mean(clipfracs))
            kl = float(np.mean(kls))
            sl = float(np.mean(sym_losses)) if sym_losses else 0.0

            ep_ret_mean = float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0
            ep_tile_mean = float(np.mean(recent_ep_max_tiles)) if recent_ep_max_tiles else 0.0
            rate_2048 = float(np.mean([t >= 2048 for t in recent_ep_max_tiles])) if recent_ep_max_tiles else 0.0
            rate_4096 = float(np.mean([t >= 4096 for t in recent_ep_max_tiles])) if recent_ep_max_tiles else 0.0
            rate_8192 = float(np.mean([t >= 8192 for t in recent_ep_max_tiles])) if recent_ep_max_tiles else 0.0
            rate_16384 = float(np.mean([t >= 16384 for t in recent_ep_max_tiles])) if recent_ep_max_tiles else 0.0
            rate_32768 = float(np.mean([t >= 32768 for t in recent_ep_max_tiles])) if recent_ep_max_tiles else 0.0

            print(
                f"Update {ep:4d}/{epochs} | EpRet={ep_ret_mean:8.1f} | MeanTile={ep_tile_mean:7.1f} "
                f"| >=8k={rate_8192:5.1%} >=16k={rate_16384:5.1%} >=32k={rate_32768:5.1%} "
                f"| KL={kl:.4f} CF={cf:.3f} Ent={ent:.3f} "
                f"| VLoss={v_loss:.3f} LR={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )

            if writer is not None:
                writer.add_scalar('Performance/rollout_return', rollout_ret, ep)
                writer.add_scalar('Performance/current_max_tile', curr_max, ep)
                writer.add_scalar('Performance/historical_max_tile', historical_max_tile, ep)
                writer.add_scalar('Performance/mean_episode_return', ep_ret_mean, ep)
                writer.add_scalar('Performance/mean_max_tile', ep_tile_mean, ep)
                writer.add_scalar('Performance/rate_2048', rate_2048, ep)
                writer.add_scalar('Performance/rate_4096', rate_4096, ep)
                writer.add_scalar('Performance/rate_8192', rate_8192, ep)
                writer.add_scalar('Loss/policy', p_loss, ep)
                writer.add_scalar('Loss/value', v_loss, ep)
                writer.add_scalar('Loss/entropy', ent, ep)
                writer.add_scalar('Loss/sym', sl, ep)
                writer.add_scalar('Loss/clipfrac', cf, ep)
                writer.add_scalar('Stats/approx_kl', kl, ep)
                writer.add_scalar('Train/lr', optimizer.param_groups[0]['lr'], ep)
                writer.add_scalar('Train/ent_coef', curr_ent_coef, ep)

            if len(recent_ep_returns) >= 200 and ep_ret_mean > best_ep_ret:
                best_ep_ret = ep_ret_mean
                state_to_save = agent.module.state_dict() if hasattr(agent, 'module') else agent.state_dict()
                best_path = os.path.join(save_dir, f"{stem}_best{ext}")
                torch.save(state_to_save, best_path)

            if len(recent_ep_returns) > 500:
                recent_ep_returns = recent_ep_returns[-500:]
                recent_ep_max_tiles = recent_ep_max_tiles[-500:]

        if rank0 and ckpt_interval > 0 and ep % ckpt_interval == 0:
            state_to_save = agent.module.state_dict() if hasattr(agent, 'module') else agent.state_dict()
            ckpt_path = os.path.join(save_dir, f"{stem}_ep{ep}{ext}")
            torch.save(state_to_save, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}", flush=True)

    if rank0:
        state_to_save = agent.module.state_dict() if hasattr(agent, 'module') else agent.state_dict()
        torch.save(state_to_save, save_path)
        print(f"Saved final model: {save_path} (best training EpRet={best_ep_ret:.1f})", flush=True)
        if writer is not None:
            writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PPO for 2048 with legal-action masking and D4 symmetry')
    parser.add_argument('--com_reward', action='store_true', help='enable composite reward shaping')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=3000, help='number of PPO rollout/update iterations')
    parser.add_argument('--rollout-length', type=int, default=64, help='rollout length per update')
    parser.add_argument('--global-num-envs', type=int, default=2048, help='total parallel environments')
    parser.add_argument('--ppo-epochs', type=int, default=4, help='PPO optimization epochs per rollout')
    parser.add_argument('--minibatch-size', type=int, default=8192, help='minibatch size for PPO updates')
    parser.add_argument('--hidden-size', type=int, default=512, help='MLP hidden width')
    parser.add_argument('--num-res-blocks', type=int, default=2, help='residual MLP blocks')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--lr-min', type=float, default=1e-5)
    parser.add_argument('--gamma', type=float, default=0.999)
    parser.add_argument('--ent-coef', type=float, default=0.01)
    parser.add_argument('--ent-coef-end', type=float, default=0.002)
    parser.add_argument('--sym-coef', type=float, default=0.1, help='D4 symmetry consistency coefficient (0 disables)')
    parser.add_argument('--reward-scale', type=float, default=1.0 / 256.0)
    parser.add_argument('--log-interval', type=int, default=25)
    parser.add_argument('--ckpt-interval', type=int, default=500)
    parser.add_argument('--max-tile', type=int, default=None)
    parser.add_argument('--resume', type=str, default=None, help='path to checkpoint .pth to resume weights from')
    parser.add_argument('--output', type=str, default='models/ppo2048.pth')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    writer = None
    if (world_size == 1 or local_rank == 0) and SummaryWriter is not None:
        try:
            writer = SummaryWriter()
        except Exception as e:
            print(f"Warning: TensorBoard disabled: {e}")

    if torch.cuda.is_available():
        if world_size > 1:
            torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}' if world_size > 1 else 'cuda')
    elif torch.backends.mps.is_available() and world_size == 1:
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    num_envs = args.global_num_envs // world_size
    agent = PPOAgent(
        grid_size=4,
        num_envs=num_envs,
        hidden_size=args.hidden_size,
        num_res_blocks=args.num_res_blocks,
    ).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        if any(k.startswith('module.') for k in ckpt.keys()):
            ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}
        agent.load_state_dict(ckpt)
        if world_size == 1 or local_rank == 0:
            print(f"Resumed weights from: {args.resume}", flush=True)
    if world_size > 1:
        dist.init_process_group(backend='nccl', init_method='env://')
        agent = DDP(agent, device_ids=[local_rank], output_device=local_rank)

    train(
        agent=agent,
        use_shaping=args.com_reward,
        seed=args.seed,
        epochs=args.epochs,
        rollout_length=args.rollout_length,
        global_num_envs=args.global_num_envs,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        lr_min=args.lr_min,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        sym_coef=args.sym_coef,
        reward_scale=args.reward_scale,
        log_interval=args.log_interval,
        ckpt_interval=args.ckpt_interval,
        writer=writer,
        max_tile=args.max_tile,
        save_path=args.output,
    )
