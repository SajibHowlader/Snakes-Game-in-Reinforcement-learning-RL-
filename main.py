import argparse
import time
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
import matplotlib.pyplot as plt

from env import ContinuousMazeEnv
from DQN_model import DuelingDQN as DQN, ReplayBuffer
from utils import save_model

# ── Configuration ──
MAX_STEPS         = 200
RENDER_TRAIN      = True
RENDER_EVAL       = True

# ── Hyperparameters ──
EPISODES          = 5000
GAMMA             = 0.99
LR                = 5e-4
BATCH_SIZE        = 128
MEMORY_SIZE       = 30000

EPS_START         = 1.0
EPS_END           = 0.1
EPS_DECAY_EPISODES= 3000    # linearly decay ε over these episodes

TAU               = 0.005

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_epsilon(ep: int) -> float:
    """Linear decay from EPS_START → EPS_END over EPS_DECAY_EPISODES episodes."""
    if ep >= EPS_DECAY_EPISODES:
        return EPS_END
    frac = (ep - 1) / (EPS_DECAY_EPISODES - 1)
    return EPS_START - frac * (EPS_START - EPS_END)

def select_action(state, eps, net, env):
    if random.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        s = torch.FloatTensor(state).unsqueeze(0).to(device)
        return net(s).argmax(dim=1).item()

def soft_update(target, source, tau):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau)
        tp.data.add_(sp.data * tau)

def train():
    env = ContinuousMazeEnv(render_mode="human" if RENDER_TRAIN else None)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n

    policy_net = DQN(obs_dim, n_actions).to(device)
    target_net = DQN(obs_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    buffer    = ReplayBuffer(MEMORY_SIZE)

    streak     = 0
    successes  = []
    epsilons   = []

    for ep in range(1, EPISODES + 1):
        eps = get_epsilon(ep)
        state, _ = env.reset()
        total_r, done, steps = 0.0, False, 0

        while not done and steps < MAX_STEPS:
            if RENDER_TRAIN:
                env.render()

            action = select_action(state, eps, policy_net, env)
            next_state, reward, done, _, _ = env.step(action)

            buffer.push(state, action, reward, next_state, done)
            state, total_r, steps = next_state, total_r + reward, steps + 1

            if len(buffer) >= BATCH_SIZE:
                sb, ab, rb, nsb, db = buffer.sample(BATCH_SIZE)

                s  = torch.FloatTensor(sb).to(device)
                a  = torch.LongTensor(ab).unsqueeze(1).to(device)
                r_ = torch.FloatTensor(rb).unsqueeze(1).to(device)
                ns = torch.FloatTensor(nsb).to(device)
                d  = torch.FloatTensor(db).unsqueeze(1).to(device)

                q_vals = policy_net(s).gather(1, a)
                with torch.no_grad():
                    na   = policy_net(ns).argmax(dim=1, keepdim=True)
                    qn   = target_net(ns).gather(1, na)
                target = r_ + (1 - d) * GAMMA * qn

                loss = F.smooth_l1_loss(q_vals, target)
                optimizer.zero_grad()
                loss.backward()
                clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()
                soft_update(target_net, policy_net, TAU)

        # enforce step cap
        if steps >= MAX_STEPS:
            done = True

        success = 1 if (reward > 0 and done) else 0
        successes.append(success)
        epsilons.append(eps)

        # only start counting streak once eps is at floor
        if success and eps <= EPS_END:
            streak += 1
        else:
            streak = 0

        print(f"[EP {ep:04d}] R:{total_r:+.2f} | steps:{steps:03d}/{MAX_STEPS} "
              f"| ε:{eps:.3f} | streak:{streak}")

        if streak >= 100:
            print("✅ Trained: 100 consecutive goals at ε=0.1! Stopping.")
            break

    save_model(policy_net, "DQN_model.pth")
    time.sleep(1.0)
    if RENDER_TRAIN:
        env.close()

    return policy_net, successes, epsilons

def evaluate(policy_net, episodes=5):
    env = ContinuousMazeEnv(render_mode="human" if RENDER_EVAL else None)
    print("\n=== Evaluation: ε=0 (pure greedy) ===")
    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        total_r, done, steps = 0.0, False, 0
        print(f"\n-- Eval Episode {ep} --")
        while not done and steps < MAX_STEPS:
            if RENDER_EVAL:
                env.render()
            with torch.no_grad():
                s = torch.FloatTensor(state).unsqueeze(0).to(device)
                action = policy_net(s).argmax(dim=1).item()
            state, reward, done, _, _ = env.step(action)
            total_r, steps = total_r + reward, steps + 1
        print(f"  → Reward: {total_r:.2f} in {steps} steps")
    env.close()

def plot_metrics(successes, epsilons):
    episodes = np.arange(1, len(successes) + 1)

    plt.figure(figsize=(10, 4))
    plt.bar(episodes, successes, color="tab:blue")
    plt.xlabel("Episode")
    plt.ylabel("Success (1=goal)")
    plt.title("Episode Successes")
    plt.ylim(-0.1, 1.1)

    plt.figure(figsize=(10, 4))
    plt.plot(episodes, epsilons, color="tab:orange")
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.title("Epsilon Decay")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Skip training; load model and evaluate purely greedy (ε=0)",
    )
    args = parser.parse_args()

    if args.no_train:
        dummy_env    = ContinuousMazeEnv(render_mode=None)
        policy_net   = DQN(
            dummy_env.observation_space.shape[0], dummy_env.action_space.n
        ).to(device)
        policy_net.load_state_dict(
            torch.load("DQN_model.pth", map_location=device)
        )
    else:
        policy_net, successes, epsilons = train()
        plot_metrics(successes, epsilons)

    evaluate(policy_net, episodes=5)
