import matplotlib.pyplot as plt
import torch

def plot_rewards(rewards, save_path="rewards_plot.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label='Episode Reward')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Rewards')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def save_model(model, path="DQN_model.pth"):
    torch.save(model.state_dict(), path)

def load_model(model, path="DQN_model.pth"):
    model.load_state_dict(torch.load(path))
    model.eval()
    return model
