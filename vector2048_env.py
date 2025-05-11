# vector2048_env.py
import math
import platform
import torch

# detect if Triton is available on Linux
try:
    import triton
    import triton.language as tl
    from triton_kernels import compute_row_move
    _HAS_TRITON = platform.system() == 'Linux'
except ImportError:
    _HAS_TRITON = False

    class _DummyTriton:
        @staticmethod
        def jit(fn):
            return fn

    triton = _DummyTriton()

    class _DummyTL:
        @staticmethod
        def constexpr(x=None, **kwargs):
            return None

    tl = _DummyTL

# Precompute LUT for row moves: 4 cells, 4-bit exponents (0..15), total 16-bit index
_ROW_COUNT = 1 << 16
_LUT_ROW = torch.zeros(_ROW_COUNT, 4, dtype=torch.int64)
_LUT_REWARD = torch.zeros(_ROW_COUNT, dtype=torch.float32)
for idx in range(_ROW_COUNT):
    e0 = (idx >> 12) & 0xF
    e1 = (idx >> 8) & 0xF
    e2 = (idx >> 4) & 0xF
    e3 = idx & 0xF
    tiles = [0 if e == 0 else (1 << e) for e in (e0, e1, e2, e3)]
    merged = []
    reward = 0
    i = 0
    while i < 4:
        if i < 3 and tiles[i] == tiles[i + 1] and tiles[i] != 0:
            mv = tiles[i] * 2
            reward += mv
            merged.append(mv)
            i += 2
        else:
            if tiles[i] != 0:
                merged.append(tiles[i])
            i += 1
    while len(merged) < 4:
        merged.append(0)
    new_exps = [0 if v == 0 else min(15, int(math.log2(v))) for v in merged]
    _LUT_ROW[idx] = torch.tensor(new_exps, dtype=torch.int64)
    _LUT_REWARD[idx] = reward


class Vector2048Env:
    """
    A vectorized 2048 environment supporting batch operations in PyTorch.
    State is represented as an integer tensor of shape (num_envs, grid_size, grid_size).
    Actions: 0=up, 1=right, 2=down, 3=left.
    """

    def __init__(self, num_envs, grid_size=4, device='cpu', use_triton=None):
        self.num_envs = num_envs
        self.grid_size = grid_size
        self.device = torch.device(device)
        is_cuda = self.device.type == 'cuda'
        if use_triton is None:
            self.use_triton = _HAS_TRITON and is_cuda
        else:
            self.use_triton = bool(use_triton) and _HAS_TRITON and is_cuda
        self._LUT_ROW = _LUT_ROW.to(self.device)
        self._LUT_REWARD = _LUT_REWARD.to(self.device)
        self._env_idx = torch.arange(self.num_envs, device=self.device)
        self.reset()

    def reset(self):
        """
        Resets all environments by zeroing states and spawning two initial tiles.
        Does NOT mutate the global PyTorch RNG seed.
        """
        self.state = torch.zeros(
            self.num_envs, self.grid_size, self.grid_size,
            device=self.device, dtype=torch.int64,
        )
        self.done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.score = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        all_active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._add_random_tiles(count=2, active_mask=all_active)
        return self.state.clone(), self.done.clone()

    def reset_indices(self, mask):
        """
        Resets only environments where mask (BoolTensor of shape [num_envs]) is True.
        Preserves all other active environments and does NOT reset the global RNG.
        """
        if not mask.any():
            return self.state.clone(), self.done.clone()
        self.state[mask] = 0
        self.done[mask] = False
        self.score[mask] = 0.0
        self._add_random_tiles(count=2, active_mask=mask)
        return self.state.clone(), self.done.clone()

    def _compute_all_moves(self, states):
        moved0, rew0 = self._move(states, 0)
        moved1, rew1 = self._move(states, 1)
        moved2, rew2 = self._move(states, 2)
        moved3, rew3 = self._move(states, 3)
        moved_stack = torch.stack([moved0, moved1, moved2, moved3], dim=1)
        rew_stack = torch.stack([rew0, rew1, rew2, rew3], dim=1)
        return moved_stack, rew_stack

    def get_legal_actions(self, states=None):
        """
        Returns a BoolTensor of shape (batch, 4) where entry (i, a) is True iff
        taking action a strictly changes board i.
        """
        if states is None:
            states = self.state
        moved_stack, _ = self._compute_all_moves(states)
        legal = (moved_stack != states.unsqueeze(1)).flatten(2).any(dim=2)
        return legal

    def step(self, actions):
        """
        Steps the batch of environments with the provided actions.
        A new random tile is spawned ONLY for environments whose board actually changed
        and that have at least one empty cell.
        """
        prev = self.state
        moved_stack, rew_stack = self._compute_all_moves(prev)
        actions = actions.to(self.device, dtype=torch.int64)
        idx = self._env_idx
        next_state = moved_stack[idx, actions]
        rewards = rew_stack[idx, actions]

        changed = (next_state != prev).view(self.num_envs, -1).any(dim=1)
        self.state = next_state
        if changed.any():
            self._add_random_tiles(count=1, active_mask=changed)

        self.score += rewards
        done = self._check_done(self.state)
        self.done = done
        return self.state.clone(), rewards.clone(), done.clone()

    def _add_random_tiles(self, count=1, active_mask=None):
        """
        Adds `count` random tiles (2 with p=0.9, 4 with p=0.1) to empty cells.
        If `active_mask` is provided, only environments with active_mask & has_empty
        are modified. Never overwrites a filled cell.
        """
        if active_mask is None:
            active_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            active_mask = active_mask.to(self.device, dtype=torch.bool)

        for _ in range(count):
            flat = self.state.view(self.num_envs, -1)
            empty_mask = (flat == 0)
            has_empty = empty_mask.any(dim=1)
            spawn_mask = active_mask & has_empty
            if not spawn_mask.any():
                return

            rnd = torch.rand(self.num_envs, flat.size(1), device=self.device)
            scores = torch.where(empty_mask, rnd, torch.full_like(rnd, -1.0))
            pos = scores.argmax(dim=1)
            row = pos // self.grid_size
            col = pos % self.grid_size

            dtype = self.state.dtype
            tiles = torch.where(
                torch.rand(self.num_envs, device=self.device) < 0.9,
                torch.full((self.num_envs,), 2, device=self.device, dtype=dtype),
                torch.full((self.num_envs,), 4, device=self.device, dtype=dtype),
            )
            env_ids = self._env_idx[spawn_mask]
            self.state[env_ids, row[spawn_mask], col[spawn_mask]] = tiles[spawn_mask]

    def _check_done(self, states):
        """
        Returns BoolTensor (batch,) True iff no empty cell and no adjacent equal pair exist.
        """
        batch = states.shape[0]
        empty = (states == 0).view(batch, -1).any(dim=1)
        h = (states[:, :, :-1] == states[:, :, 1:]).view(batch, -1).any(dim=1)
        v = (states[:, :-1, :] == states[:, 1:, :]).view(batch, -1).any(dim=1)
        return ~(empty | h | v)

    def _move_triton(self, states, action):
        """
        Triton-based row merge via LUT lookup on GPU.
        """
        if action == 0:
            s = states.permute(0, 2, 1)
        elif action == 2:
            s = states.permute(0, 2, 1).flip(dims=[2])
        elif action == 1:
            s = states.flip(dims=[2])
        else:
            s = states
        batch = s.shape[0]
        exps = torch.where(
            s == 0,
            torch.zeros_like(s, dtype=torch.int32),
            torch.log2(s.float().clamp(min=1.0)).to(torch.int32).clamp(max=15),
        )
        rows_exps = exps.reshape(batch * self.grid_size, self.grid_size).contiguous()
        num_rows = rows_exps.shape[0]

        out_exps, row_rewards = compute_row_move(
            rows_exps, self._LUT_ROW, self._LUT_REWARD, num_rows
        )

        out_vals = torch.where(
            out_exps > 0,
            1 << out_exps,
            torch.zeros_like(out_exps),
        )
        out = out_vals.reshape(batch, self.grid_size, self.grid_size)
        rewards = row_rewards.reshape(batch, self.grid_size).sum(dim=1)
        if action == 0:
            out = out.permute(0, 2, 1)
        elif action == 2:
            out = out.flip(dims=[2]).permute(0, 2, 1)
        elif action == 1:
            out = out.flip(dims=[2])
        return out.to(self.state.dtype), rewards.to(torch.float32)

    def _move_lut(self, states, action):
        """
        Vectorized PyTorch LUT row merge (CPU or GPU).
        """
        if action == 0:    # up
            s = states.permute(0, 2, 1)
        elif action == 2:  # down
            s = states.permute(0, 2, 1).flip(dims=[2])
        elif action == 1:  # right
            s = states.flip(dims=[2])
        else:              # left
            s = states
        batch = s.shape[0]
        rows = s.reshape(batch * self.grid_size, self.grid_size)
        exps = torch.where(
            rows == 0,
            torch.zeros_like(rows, dtype=torch.int64),
            torch.log2(rows.float().clamp(min=1.0)).to(torch.int64).clamp(max=15),
        )
        idx = (
            (exps[:, 0] << 12)
            | (exps[:, 1] << 8)
            | (exps[:, 2] << 4)
            | exps[:, 3]
        ).to(torch.int64)
        new_exps = self._LUT_ROW[idx]
        row_rewards = self._LUT_REWARD[idx]
        out_vals = torch.where(
            new_exps > 0,
            1 << new_exps,
            torch.zeros_like(new_exps),
        )
        out = out_vals.reshape(batch, self.grid_size, self.grid_size)
        rewards = row_rewards.reshape(batch, self.grid_size).sum(dim=1)
        if action == 0:
            out = out.permute(0, 2, 1)
        elif action == 2:
            out = out.flip(dims=[2]).permute(0, 2, 1)
        elif action == 1:
            out = out.flip(dims=[2])
        return out.to(self.state.dtype), rewards.to(torch.float32)

    def _move(self, states, action):
        if self.use_triton:
            return self._move_triton(states, action)
        return self._move_lut(states, action)
