"""Custom PPO + GAE training loop for Isaac-Cartpole (Isaac Lab 3.0 / Isaac Sim 6.2).

使用新環境：source ../env_isaaclab3/bin/activate

    python train_ppo_cartpole.py                         # 預設：Viser 網頁即時畫面 (http://localhost:8080)
    python train_ppo_cartpole.py physics=isaacsim_physx  # 物理引擎改用 Isaac Sim PhysX（預設是 Newton MJWarp）
    python train_ppo_cartpole.py --viz none              # 不開視覺化，純訓練（最快）
    python train_ppo_cartpole.py --gpus 2                # 指定 GPU（nvidia-smi 的編號）；預設自動挑最閒的

從自己電腦看畫面：ssh -L 8080:localhost:8080 <user>@<server>，再開 http://localhost:8080
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

from gpu_select import add_gpu_args, apply_gpu_selection, pin_renderer_to_device

parser = argparse.ArgumentParser(description="Custom PPO + GAE on Isaac-Cartpole")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--iterations", type=int, default=500)
parser.add_argument("--viser_port", type=int, default=8080, help="Viser 網頁的 port（只綁 127.0.0.1）")
add_gpu_args(parser)
add_launcher_args(parser)
# 預設開 Viser、畫面只顯示 16 個環境（--viz none 關閉；--max_visible_envs 調整數量）
parser.set_defaults(visualizer=["viser"], max_visible_envs=16)
# 不認得的 key=value 參數（例如 physics=isaacsim_physx）會當成 Hydra override 傳給環境設定
args_cli, hydra_overrides = parser.parse_known_args()
# 用 nvidia-smi 看各卡型號與使用量，挑最閒的；程式只看得到選中的卡（CUDA_VISIBLE_DEVICES），device=cuda:0
apply_gpu_selection(args_cli)
pin_renderer_to_device(args_cli)  # Isaac Sim 的 RTX 渲染器也用同一張卡

"""Rest everything follows."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from isaaclab.cloner.clone_plan import grid_transforms
from isaaclab.utils import instantiate
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

# ---------------- 超參數 ----------------
device = args_cli.device
num_steps = 32
gamma = 0.99
lam = 0.95
clip_eps = 0.2
lr = 3e-4
epochs_per_update = 5
minibatch_size = 2048
ent_coef = 0.01  # entropy
val_coef = 0.5

# ---------------- 環境設定 ----------------
env_cfg = parse_env_cfg("Isaac-Cartpole", device=device, num_envs=args_cli.num_envs, overrides=hydra_overrides)
# 環境以原點為中心排成格子、鏡頭對著原點；依離原點的距離排序，畫面只顯示最前面 --max_visible_envs 個
env_pos, _ = grid_transforms(args_cli.num_envs, env_cfg.scene.env_spacing)
envs_near_camera = np.argsort(np.linalg.norm(env_pos[:, :2], axis=1)).tolist()
# Viser 預設綁 0.0.0.0（整個網路都連得到）；共用機器改成只綁本機，用 ssh -L 存取
env_cfg.sim.visualizer_cfgs = [
    ViserVisualizerCfg(
        port=args_cli.viser_port,
        bind_address="127.0.0.1",
        visible_env_indices=envs_near_camera,
        randomly_sample_visible_envs=False,
    )
]


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(act_dim))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def get_action_value(self, obs, action=None):
        mean = self.actor_mean(obs)
        std = self.actor_logstd.exp()
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(obs).squeeze(-1)
        return action, logprob, entropy, value


def train(env):
    obs_dim = env.observation_manager.group_obs_dim["policy"][-1]
    act_dim = env.action_manager.total_action_dim
    num_envs = env.num_envs
    print(f"[INFO]: obs_dim={obs_dim}, act_dim={act_dim}, num_envs={num_envs}, device={device}, "
          f"physics={type(env_cfg.sim.physics).__name__}")

    model = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    for iteration in range(args_cli.iterations):
        b_obs = torch.zeros((num_steps, num_envs, obs_dim), device=device)
        b_actions = torch.zeros((num_steps, num_envs, act_dim), device=device)
        b_logprobs = torch.zeros((num_steps, num_envs), device=device)
        b_rewards = torch.zeros((num_steps, num_envs), device=device)
        b_dones = torch.zeros((num_steps, num_envs), device=device)
        b_values = torch.zeros((num_steps, num_envs), device=device)

        for t in range(num_steps):
            with torch.no_grad():
                action, logprob, _, value = model.get_action_value(obs)
            next_obs_dict, reward, terminated, truncated, _ = env.step(action)
            done = (terminated | truncated).float()

            b_obs[t] = obs
            b_actions[t] = action
            b_logprobs[t] = logprob
            b_values[t] = value
            b_rewards[t] = reward
            b_dones[t] = done

            obs = next_obs_dict["policy"]

        with torch.no_grad():
            _, _, _, last_value = model.get_action_value(obs)
            advantages = torch.zeros_like(b_rewards)
            lastgaelam = torch.zeros(num_envs, device=device)
            for t in reversed(range(num_steps)):  # calculate GAE advantages
                nextnonterminal = 1.0 - (b_dones[t])
                nextvalue = last_value if t == num_steps - 1 else b_values[t + 1]
                delta = b_rewards[t] + gamma * nextvalue * nextnonterminal - b_values[t]
                lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + b_values

        flat_obs = b_obs.reshape(-1, obs_dim)
        flat_actions = b_actions.reshape(-1, act_dim)
        flat_logprobs = b_logprobs.reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)

        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)

        total_samples = flat_obs.shape[0]
        indices = torch.randperm(total_samples, device=device)

        for epoch in range(epochs_per_update):
            for start in range(0, total_samples, minibatch_size):
                mb_idx = indices[start:start + minibatch_size]

                _, new_logprob, entropy, new_value = model.get_action_value(
                    flat_obs[mb_idx], flat_actions[mb_idx]
                )
                ratio = (new_logprob - flat_logprobs[mb_idx]).exp()

                mb_adv = flat_advantages[mb_idx]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()  # 悲觀

                value_loss = ((new_value - flat_returns[mb_idx]) ** 2).mean()
                entropy_loss = entropy.mean()

                loss = policy_loss + val_coef * value_loss - ent_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        mean_reward = b_rewards.mean().item()
        print(f"[Iter {iteration}] mean_reward={mean_reward:.3f} policy_loss={policy_loss.item():.4f} value_loss={value_loss.item():.4f}")


def patch_viser_to_numpy():
    """Workaround for an Isaac Lab 3.0.0 bug: its NewtonViewerViser calls ``self._to_numpy`` when drawing
    ground planes, but Newton 1.6.1's ViewerViser has no such method
    ("Error stepping visualizer 'ViserVisualizer': ... no attribute '_to_numpy'", then Viser stops).
    Only adds the method if it is missing, so a fixed upstream version is left untouched."""
    from isaaclab_visualizers.viser.viser_visualizer import NewtonViewerViser

    if hasattr(NewtonViewerViser, "_to_numpy"):
        return

    def _to_numpy(arr):
        if arr is None:
            return None
        if hasattr(arr, "numpy") and not isinstance(arr, torch.Tensor):  # warp array
            return arr.numpy()
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    NewtonViewerViser._to_numpy = staticmethod(_to_numpy)


# launch_simulation 會依設定決定要不要啟動 Isaac Sim（Newton 物理不需要），結束時自動關閉
with launch_simulation(env_cfg, args_cli):
    if "viser" in (args_cli.visualizer or []):
        patch_viser_to_numpy()
    env = instantiate(env_cfg)
    train(env)
    env.close()
