# evaluate.py
import argparse
import os
import random
from collections import Counter
import numpy as np
import torch
from vector2048_env import Vector2048Env
from ppo2048 import PPOAgent
from dqn2048 import DQN
from mpc2048 import mpc_policy

grid_size = 4
TILE_SIZE = 120
WINDOW_SIZE = grid_size * TILE_SIZE
FPS = 2

TILE_COLORS = {
    0: (205, 193, 180),
    2: (238, 228, 218), 4: (237, 224, 200), 8: (242, 177, 121), 16: (245, 149, 99),
    32: (246, 124, 95), 64: (246, 94, 59), 128: (237, 207, 114), 256: (237, 204, 97),
    512: (237, 200, 80), 1024: (237, 197, 63), 2048: (237, 194, 46),
}
TEXT_COLOR_LIGHT = (249, 246, 242)
TEXT_COLOR_DARK = (119, 110, 101)
ACTION_NAMES = {0: 'Up', 1: 'Right', 2: 'Down', 3: 'Left'}


def load_ppo(path, device):
    state_dict = torch.load(path, map_location=device, weights_only=True)
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    hidden_size = state_dict['policy_head.weight'].shape[1]
    res_ids = [int(k.split('.')[2]) for k in state_dict.keys() if k.startswith('backbone.res_blocks.')]
    num_res_blocks = (max(res_ids) + 1) if res_ids else 0
    agent = PPOAgent(
        grid_size=grid_size, num_envs=1, hidden_size=hidden_size, num_res_blocks=num_res_blocks
    ).to(device)
    agent.load_state_dict(state_dict)
    agent.eval()
    return agent


def evaluate_ppo_batch(agent, num_episodes, max_steps, temperature, device, save_plot=None):
    """
    Fast vectorized evaluation over `num_episodes` full games (with legal action masking).
    """
    env = Vector2048Env(num_episodes, grid_size=grid_size, device=device)
    state, done = env.reset()
    scores = torch.zeros(num_episodes, device=device)
    finished = torch.zeros(num_episodes, dtype=torch.bool, device=device)
    final_tiles = torch.zeros(num_episodes, dtype=torch.int64, device=device)
    steps_taken = torch.zeros(num_episodes, dtype=torch.int64, device=device)

    for _ in range(max_steps):
        if finished.all():
            break
        legal = env.get_legal_actions(state)
        with torch.no_grad():
            log_probs, _ = agent(state, legal_actions=legal)
            if temperature <= 0.0:
                actions = log_probs.argmax(dim=-1)
            else:
                probs = torch.softmax(log_probs / temperature, dim=-1)
                actions = torch.multinomial(probs, 1).squeeze(-1)

        next_state, rew, step_done = env.step(actions)
        active = ~finished
        scores[active] += rew[active]
        steps_taken[active] += 1
        newly_done = active & step_done
        if newly_done.any():
            final_tiles[newly_done] = next_state[newly_done].view(-1, grid_size * grid_size).max(dim=1)[0]
            finished[newly_done] = True
        state = next_state

    # Record any games that hit max_steps
    still_active = ~finished
    if still_active.any():
        final_tiles[still_active] = state[still_active].view(-1, grid_size * grid_size).max(dim=1)[0]

    scores_np = scores.cpu().numpy()
    tiles_np = final_tiles.cpu().numpy()
    steps_np = steps_taken.cpu().numpy()

    counter = Counter(int(t) for t in tiles_np)
    tiles_sorted = sorted(counter.keys())
    counts = [counter[t] for t in tiles_sorted]

    print(f"\nPPO Evaluation over {num_episodes} episodes (temperature={temperature}):")
    print(f"  Avg score:    {scores_np.mean():.1f}  (median {np.median(scores_np):.1f}, max {scores_np.max():.1f})")
    print(f"  Avg steps:    {steps_np.mean():.1f}")
    for thresh in [512, 1024, 2048, 4096, 8192]:
        rate = float((tiles_np >= thresh).mean())
        if rate > 0 or thresh in (1024, 2048, 4096):
            print(f"  >= {thresh:4d}:      {rate:.1%} ({int((tiles_np >= thresh).sum())}/{num_episodes})")
    print("  Tile distribution:")
    for t, c in zip(tiles_sorted, counts):
        print(f"    {t:5d}: {c:4d} ({c / num_episodes:.1%})")

    if save_plot:
        import matplotlib.pyplot as plt
        os.makedirs(os.path.dirname(save_plot) or '.', exist_ok=True)
        plt.figure(figsize=(8, 4.5))
        bars = plt.bar([str(t) for t in tiles_sorted], [c / num_episodes * 100 for c in counts], color='#f2b179', edgecolor='#8f7a66')
        for bar, c in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{c}", ha='center', va='bottom', fontsize=9)
        plt.xlabel('Final Max Tile')
        plt.ylabel('Percentage of Episodes (%)')
        plt.title(f'PPO Final Tile Distribution ({num_episodes} episodes, greedy)')
        plt.tight_layout()
        plt.savefig(save_plot, dpi=150)
        plt.close()
        print(f"  Saved plot to {save_plot}")


def render_board(state):
    grid_arr = state.cpu().numpy()
    if grid_arr.ndim == 3:
        grid_arr = grid_arr[0]
    for row in grid_arr:
        print(" ".join(f"{int(v):4d}" if v != 0 else "   ." for v in row))
    print()


def draw_board(screen, grid, font):
    import pygame
    for i in range(grid_size):
        for j in range(grid_size):
            val = grid[i, j]
            color = TILE_COLORS.get(val, TILE_COLORS[0])
            rect = pygame.Rect(j * TILE_SIZE, i * TILE_SIZE, TILE_SIZE, TILE_SIZE)
            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, (187, 173, 160), rect, 2)
            if val != 0:
                text_surf = font.render(
                    str(val), True,
                    TEXT_COLOR_DARK if val <= 4 else TEXT_COLOR_LIGHT,
                )
                screen.blit(text_surf, text_surf.get_rect(center=rect.center))


def random_policy(env, state):
    legal = env.get_legal_actions(state)[0]
    valid = torch.nonzero(legal, as_tuple=False).squeeze(-1).tolist()
    return random.choice(valid) if valid else 0


def dqn_policy(env, state, net, device):
    legal = env.get_legal_actions(state)[0]
    with torch.no_grad():
        q = net(state.to(device))[0]
        q = q.masked_fill(~legal, -1e9)
    return int(q.argmax().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', choices=['ppo', 'random', 'mpc', 'dqn'], default='ppo')
    parser.add_argument('--ppo-model', type=str, default='models/ppo2048.pth')
    parser.add_argument('--dqn-model', type=str, default='models/dqn2048.pth')
    parser.add_argument('--episodes', type=int, default=1, help='number of episodes (batch eval when >1 for ppo)')
    parser.add_argument('--horizon', type=int, default=3)
    parser.add_argument('--samples', type=int, default=512)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps', 'auto'], default='auto')
    parser.add_argument('--max-steps', type=int, default=10000)
    parser.add_argument('--render-mode', choices=['terminal', 'pygame'], default='terminal')
    parser.add_argument('--temperature', type=float, default=0.0, help='0.0 for greedy argmax')
    parser.add_argument('--max-tile', type=int, default=None, help='optional early-stop win tile')
    parser.add_argument('--save-plot', type=str, default=None, help='optional path for tile distribution plot')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif args.device == 'mps':
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    if args.policy == 'ppo' and args.episodes > 1:
        agent = load_ppo(args.ppo_model, device)
        evaluate_ppo_batch(agent, args.episodes, args.max_steps, args.temperature, device, args.save_plot)
        return

    env = Vector2048Env(1, grid_size, device)
    agent = None
    net = None
    if args.policy == 'ppo':
        agent = load_ppo(args.ppo_model, device)
    elif args.policy == 'dqn':
        net = DQN(grid_size).to(device)
        net.load_state_dict(torch.load(args.dqn_model, map_location=device, weights_only=True))
        net.eval()

    state, done = env.reset()
    score = 0.0
    step = 0
    screen = font = header_font = clock = None
    if args.render_mode == 'pygame':
        import pygame
        pygame.init()
        screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption(f"2048 {args.policy.upper()}")
        font = pygame.font.SysFont('arial', TILE_SIZE // 4, bold=True)
        header_font = pygame.font.SysFont('arial', TILE_SIZE // 6, bold=True)
        clock = pygame.time.Clock()

    try:
        while not done.item() and step < args.max_steps:
            if args.policy == 'ppo':
                legal = env.get_legal_actions(state)
                with torch.no_grad():
                    log_probs, _ = agent(state, legal_actions=legal)
                    if args.temperature <= 0.0:
                        action = log_probs[0].argmax()
                    else:
                        probs = torch.softmax(log_probs[0] / args.temperature, dim=0)
                        action = torch.multinomial(probs, 1)[0]
            elif args.policy == 'dqn':
                action = dqn_policy(env, state, net, device)
            elif args.policy == 'mpc':
                action = mpc_policy(env, state, args.horizon, args.samples, device)
            else:
                action = random_policy(env, state)

            action_val = action.item() if isinstance(action, torch.Tensor) else int(action)
            action_name = ACTION_NAMES.get(action_val, str(action_val))
            state, reward, done = env.step(torch.tensor([action_val], dtype=torch.int64, device=device))
            step += 1
            score += float(reward.item())
            maxt = int(state.max().item())

            if args.render_mode == 'terminal':
                print(
                    f"{args.policy.upper()} | Step {step} | Action {action_name}({action_val}) "
                    f"| Score {int(score)} | Reward {int(reward.item())} | Max {maxt}"
                )
                render_board(state)
            else:
                import pygame
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                        raise KeyboardInterrupt
                screen.fill((187, 173, 160))
                draw_board(screen, state.cpu().numpy()[0], font)
                header = f"{args.policy.upper()} | Step {step} | {action_name} | Score {int(score)} | Max {maxt}"
                screen.blit(header_font.render(header, True, TEXT_COLOR_DARK), (10, 10))
                pygame.display.flip()
                clock.tick(FPS)

            if args.max_tile is not None and maxt >= args.max_tile:
                break
    finally:
        if args.render_mode == 'pygame':
            import pygame
            pygame.quit()
        print(f"Finished: steps={step}, score={int(score)}, max_tile={int(state.max().item())}")


if __name__ == '__main__':
    main()
