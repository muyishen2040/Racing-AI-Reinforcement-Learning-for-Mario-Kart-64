"""Behavior cloning of the SAC actor and critic from recorded demonstrations.

Usage: python train_bc.py demo1.pkl demo2.pkl ... [--epochs 150]
Checkpoints and losses.csv (mean losses per epoch) go to checkpoints/bc/.
Every --eval-every epochs the actor drives one episode in the environment.
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from mk64_env.wrappers import make_pixel_env
from src.model import ActorNet, CriticNet

GAMMA = 0.99
BATCH_SIZE = 256
WARMUP_FRACTION = 0.05
LOSS_COLUMNS = ("epoch", "steer_mse", "button_bce", "critic_mse")


def discounted_returns(rewards: list[float], dones: list[bool], gamma: float) -> torch.Tensor:
    """Monte Carlo return of each step, bootstrapped with 0.5 at the final step."""
    q = torch.zeros((len(rewards), 1))
    q[-1] = 0.5
    for i in range(len(rewards) - 2, -1, -1):
        q[i] = rewards[i] + gamma * q[i + 1] * (1 - float(dones[i]))
    return q


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))


def load_demos(paths: list[str], device: torch.device):
    """Concatenate observations, actions, and returns from the recordings."""
    obs, actions, returns = [], [], []
    for path in tqdm(paths, desc="Loading recordings", unit="file"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        obs.append(torch.from_numpy(np.stack(data["obs"])).float().div(255))
        actions.append(torch.tensor(np.stack(data["action"]), dtype=torch.float32))
        returns.append(discounted_returns(data["reward"], data["done"], GAMMA))
    return torch.cat(obs).to(device), torch.cat(actions).to(device), torch.cat(returns).to(device)


def evaluate(actor: ActorNet, course: str, device: torch.device) -> float:
    """Drive one episode with the actor's mean action and return the reward sum."""
    env = make_pixel_env(course)
    obs, _ = env.reset()
    done = False
    total = 0.0
    while not done:
        state = torch.from_numpy(np.asarray(obs)).unsqueeze(0).float().div(255).to(device)
        with torch.no_grad():
            mean, _, binary_logits = actor(state)
        action = np.concatenate([(torch.tanh(mean) * 80).squeeze(0).cpu().numpy(), (binary_logits.squeeze(0).cpu().numpy() > 0).astype(np.float32)])
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    env.close()
    return total


def main() -> None:
    """Fit the actor to the demonstrated actions and the critic to the returns."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--course", default="LuigiRaceway")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=150, help="epochs between evaluation episodes, or 0 to disable them")
    parser.add_argument("--checkpoint-dir", default="checkpoints/bc")
    parser.add_argument("--seed", type=int, help="seed network initialization, sampling and dataset shuffling")
    args = parser.parse_args()
    if args.epochs < 1 or args.eval_every < 0:
        parser.error("epochs must be positive and eval-every must be nonnegative")
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 2**32-1")
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs_all, action_all, q_all = load_demos(args.recordings, device)
    order = np.arange(obs_all.shape[0])

    actor = ActorNet(80).to(device)
    critic = CriticNet().to(device)
    actor_lr, critic_lr = 5e-4, 1e-5
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    total_steps = args.epochs * math.ceil(len(order) / BATCH_SIZE)
    schedule = lambda step: warmup_cosine(step, round(WARMUP_FRACTION * total_steps), total_steps)
    actor_scheduler = torch.optim.lr_scheduler.LambdaLR(actor_optimizer, schedule)
    critic_scheduler = torch.optim.lr_scheduler.LambdaLR(critic_optimizer, schedule)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    loss_rows: list[tuple[float, ...]] = []
    progress = tqdm(range(1, args.epochs + 1), desc="Training", unit="epoch")
    for epoch in progress:
        np.random.shuffle(order)
        loss_sums = torch.zeros(3, device=device)
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            obs, action, q = obs_all[idx], action_all[idx], q_all[idx]
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            mean, std, binary_logits = actor(obs)
            continuous = torch.tanh(torch.distributions.Normal(mean, std).rsample()) * 80
            loss_c = torch.nn.functional.mse_loss(continuous, action[:, :2])
            loss_d = torch.nn.functional.binary_cross_entropy_with_logits(binary_logits, action[:, 2:])
            q1, q2 = critic(obs, action)
            loss_q = torch.nn.functional.mse_loss(q1, q) + torch.nn.functional.mse_loss(q2, q)
            (loss_c + loss_d + loss_q).backward()
            actor_optimizer.step()
            critic_optimizer.step()
            actor_scheduler.step()
            critic_scheduler.step()
            loss_sums += torch.stack([loss_c, loss_d, loss_q]).detach() * len(idx)
        steer_mse, button_bce, critic_mse = (loss_sums / len(order)).tolist()
        loss_rows.append((epoch, steer_mse, button_bce, critic_mse))
        progress.set_postfix(actor_loss=f"{steer_mse + button_bce:.4f}", critic_loss=f"{critic_mse:.4f}")
        evaluating = args.eval_every > 0 and epoch % args.eval_every == 0
        if evaluating or epoch == args.epochs:
            torch.save(actor.state_dict(), checkpoint_dir / f"actor_{epoch}.pth")
            torch.save(critic.state_dict(), checkpoint_dir / f"critic_{epoch}.pth")
        if evaluating:
            tqdm.write(f"epoch {epoch} evaluation reward {evaluate(actor, args.course, device):.2f}")
    with open(checkpoint_dir / "losses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOSS_COLUMNS)
        writer.writerows(loss_rows)


if __name__ == "__main__":
    main()
