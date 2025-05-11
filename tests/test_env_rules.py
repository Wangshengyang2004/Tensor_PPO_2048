import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from vector2048_env import Vector2048Env
from ppo2048 import (
    PPOAgent, D4_ACTION_PERM, apply_d4_board, apply_d4_legal, apply_d4_probs_back
)


def _get_devices():
    devs = [torch.device('cpu')]
    if torch.cuda.is_available():
        devs.append(torch.device('cuda'))
    return devs


def test_no_spawn_on_unchanged_board():
    """Illegal/no-op moves in one env must NOT spawn a tile, even when other envs change."""
    for device in _get_devices():
        env = Vector2048Env(num_envs=2, grid_size=4, device=device)
        board_no_left = torch.tensor([
            [2, 4, 0, 0],
            [8, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=torch.int64, device=device)
        board_can_left = torch.tensor([
            [0, 0, 0, 2],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=torch.int64, device=device)
        env.state = torch.stack([board_no_left, board_can_left], dim=0)
        # action 3 = left
        next_state, rewards, done = env.step(torch.tensor([3, 3], device=device))
        assert torch.equal(next_state[0], board_no_left), "Unchanged board must not spawn a tile!"
        assert not torch.equal(next_state[1], board_can_left), "Changed board must move and spawn!"


def test_full_board_never_overwritten():
    """A completely full deadlocked board must remain identical and done=True after step."""
    for device in _get_devices():
        env = Vector2048Env(num_envs=2, grid_size=4, device=device)
        deadlock = torch.tensor([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ], dtype=torch.int64, device=device)
        alive = torch.tensor([
            [0, 0, 0, 2],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=torch.int64, device=device)
        env.state = torch.stack([deadlock, alive], dim=0)
        next_state, _, done = env.step(torch.tensor([0, 3], device=device))
        assert torch.equal(next_state[0], deadlock), "Deadlocked board (0,0) must never be overwritten!"
        assert done[0].item() is True


def test_reset_does_not_reset_global_rng():
    """Calling env.reset() must not reset the global PyTorch RNG to a constant seed."""
    for device in _get_devices():
        env = Vector2048Env(num_envs=4, grid_size=4, device=device)
        s1, _ = env.reset()
        s2, _ = env.reset()
        assert not torch.equal(s1, s2), "Consecutive resets should produce different random boards!"


def test_reset_indices_preserves_other_envs():
    for device in _get_devices():
        env = Vector2048Env(num_envs=4, grid_size=4, device=device)
        before = env.state.clone()
        mask = torch.tensor([False, True, False, True], device=device)
        after, done = env.reset_indices(mask)
        assert torch.equal(after[0], before[0])
        assert torch.equal(after[2], before[2])
        assert (after[1] != 0).sum().item() == 2
        assert (after[3] != 0).sum().item() == 2
        assert not done[1].item() and not done[3].item()


def test_ppo_legal_action_masking():
    for device in _get_devices():
        env = Vector2048Env(num_envs=2, grid_size=4, device=device)
        board = torch.tensor([
            [2, 4, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=torch.int64, device=device)
        # Only right (1) and down (2) are legal
        env.state = torch.stack([board, board], dim=0)
        legal = env.get_legal_actions()
        assert legal[0, 0].item() is False  # up
        assert legal[0, 1].item() is True   # right
        assert legal[0, 2].item() is True   # down
        assert legal[0, 3].item() is False  # left

        agent = PPOAgent(grid_size=4, num_envs=2).to(device)
        actions, logp, ent, val = agent.get_action_and_value(env.state, legal_actions=legal)
        assert not torch.isnan(logp).any()
        assert not torch.isnan(ent).any()
        assert all(legal[i, actions[i]].item() for i in range(2))


def test_d4_symmetry_equivariance():
    """Verify all 8 D4 transforms commute with 2048 moves, rewards, legal mask, and log_prob un-perm."""
    for device in _get_devices():
        env = Vector2048Env(num_envs=6, grid_size=4, device=device)
        exps = torch.randint(0, 8, (6, 4, 4), device=device)
        states = torch.where(exps == 0, torch.zeros_like(exps), 1 << exps)
        legal = env.get_legal_actions(states)
        fake_logp = torch.randn(6, 4, device=device)

        for sym_id in range(8):
            s_sym = apply_d4_board(states, sym_id)
            legal_sym_expected = apply_d4_legal(legal, sym_id)
            legal_sym_actual = env.get_legal_actions(s_sym)
            assert torch.equal(legal_sym_actual, legal_sym_expected), f"legal mismatch sym={sym_id}"

            # Check probs un-permutation is exact inverse of legal permutation
            perm_logp = fake_logp[:, [D4_ACTION_PERM[sym_id].index(a) for a in range(4)]]
            back_logp = apply_d4_probs_back(perm_logp, sym_id)
            assert torch.equal(back_logp, fake_logp), f"logp roundtrip mismatch sym={sym_id}"

            for a in range(4):
                a_sym = D4_ACTION_PERM[sym_id][a]
                moved_orig, rew_orig = env._move(states, a)
                moved_sym, rew_sym = env._move(s_sym, a_sym)
                assert torch.equal(moved_sym, apply_d4_board(moved_orig, sym_id)), (
                    f"move mismatch sym={sym_id}, a={a}->{a_sym}"
                )
                assert torch.allclose(rew_sym, rew_orig), (
                    f"reward mismatch sym={sym_id}, a={a}->{a_sym}"
                )
