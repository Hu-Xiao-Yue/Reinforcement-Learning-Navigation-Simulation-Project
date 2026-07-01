import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import numpy as np
from tqdm import tqdm
from common import ReplayMemory, Transition
from utils import get_epsilon, get_saved_suffix, reset_random_seed
from net import MLP, CNN
import torch
from torch import nn, optim
from cliff_env_update import CliffWalkingEnv

class QNetModel():
    def __init__(self, map_size, input_channel, device, restart, num_action=4, gamma=0.9, alpha=5e-4, batch_size=1024):
        self.device = device
        self.map_size = map_size
        self.num_action = num_action
        self.net_kwargs = dict(input_shape=(input_channel, *self.map_size), output_shape=(self.num_action,))
        self.policy_net = CNN(**self.net_kwargs).to(self.device)
        self.target_net = CNN(**self.net_kwargs).to(self.device)

        if restart!=" ":
            self.policy_net.load_state_dict(torch.load(restart))

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.gamma = gamma
        self.alpha = alpha
        self.batch_size = batch_size

        self.criterion = nn.SmoothL1Loss()
        self.optimizer = optim.RMSprop(self.policy_net.parameters(), lr=self.alpha)
        self.memory = ReplayMemory(1024*8)
        print(self.policy_net)

    def decide(self, state: torch.Tensor, epsilon=0) -> int:
        if np.random.rand() > epsilon:
            self.policy_net.eval()
            with torch.no_grad():
                state = state.to(self.device)
                action = self.policy_net(state).squeeze(0).argmax().item()
        else:
            action = np.random.randint(self.num_action)
        return action

    def update(self) -> float:
        if len(self.memory) < self.batch_size:
            return None

        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        final_mask = torch.tensor([
            s is None for s in batch.next_state
        ], dtype=torch.bool)
        channel, row, col = self.net_kwargs["input_shape"]
        next_state_batch = torch.cat([
            x if x is not None else
                torch.zeros((1, channel, row, col))
            for x in batch.next_state
        ], dim=0).to(self.device)

        state_batch = torch.cat(batch.state, dim=0).to(self.device)
        # print(state_batch.shape)
        action_batch = torch.tensor(batch.action).unsqueeze(1).to(self.device)
        reward_batch = torch.tensor(batch.reward).unsqueeze(1).to(self.device)

        self.policy_net.train()
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)
        next_state_values = self.target_net(next_state_batch).max(dim=1, keepdim=True)[0].detach()
        next_state_values[final_mask, :] = 0
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch

        loss = self.criterion(state_action_values, expected_state_action_values)

        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

        return loss.item() / self.batch_size

    def sync(self) -> None:
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def get_q(self, map_vec) -> np.ndarray:
        state_list = []
        ij_list = []
        for i in range(self.map_size[0]):
            for j in range(self.map_size[1]):
                state_list.append(self.get_state(map_vec, (i, j)))
                ij_list.append((i, j))
        states = torch.cat(state_list, dim=0).to(self.device)
        self.policy_net.eval()
        with torch.no_grad():
            _q = self.policy_net(states).cpu().numpy()
        np_q = np.zeros((*self.map_size, 4))
        for n, (i, j) in enumerate(ij_list):
            np_q[i, j, :] = _q[n, :]
        return np_q

@dataclass
class StatusCounter():
    episode: int = 0
    step: int = 0

    drop: int = 0
    limit: int = 0
    goal: int = 0
    level: int = 0

    epsilon: float = 0
    reward: float = 0
    avg_reward: float = None
    avg_goal_per: float = None
    result: str = "unknow"

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--restart", type=str, default=" ")
    args = parser.parse_args()

    reset_random_seed()
    saved_suffix = "_all_Level"

    env = CliffWalkingEnv(level=2, dynamic_cliff_interval=5, render_mode = "")

    map_size = (11, 8)
    max_steps = np.prod(map_size)

    num_episodes = int(15e5)
    eps_range = (0.9, 0.05)
    eps_deacy = 8e4 # The smaller, the faster drop

    avg_alpha = 1e-3
    sync_interval = 16

    saved_path = Path(f"saved/advanced_dqn{saved_suffix}/{time.time():.3f}")
    saved_path.mkdir(exist_ok=True, parents=True)
    save_episodes = int(5e3)

    model = QNetModel(map_size=map_size, input_channel=env.observation_layers, device=torch.device(args.device), restart = args.restart)
    print(model.policy_net)

    pbar_episode = tqdm(range(num_episodes), desc="Train")
    status_counter = StatusCounter()
    status_counter_dic_list = []
    levels = [1,2,2,3,3,3,4,4,4,4]
    for status_counter.episode in pbar_episode:
        current_level_index = status_counter.episode % len(levels)
        env = CliffWalkingEnv(level=levels[current_level_index], dynamic_cliff_interval=5, render_mode="")
        obs, _ = env.reset()
        state = torch.tensor(obs[0]).float().unsqueeze(0)

        epsilon = get_epsilon(status_counter.episode, eps_range, eps_deacy)
        status_counter.reward = 0
        for step in range(max_steps):
            status_counter.step += 1
            status_counter.epsilon = epsilon

            action = model.decide(state, epsilon)
            obs, reward, done, _, info = env.step(action)
            # print("reward: ", reward)
            status_counter.reward += reward[0]
            status_counter.level = info["level"]
            match info["result"]:
                case "drop":
                    next_state = None
                    status_counter.drop += 1
                case "goal":
                    next_state = None
                    status_counter.goal += 1
                case _:
                    next_state = torch.tensor(obs[0]).float().unsqueeze(0)
            model.memory.push(state, action, next_state, reward[0])
            if next_state is None:
                break
            else:
                state = next_state

        status_counter.avg_reward = status_counter.avg_reward*(1-avg_alpha) + \
            status_counter.reward*avg_alpha \
                if status_counter.avg_reward is not None else \
            status_counter.reward

        if info["result"] == "continue":
            status_counter.limit += 1
            status_counter.result = "limit"
        else:
            status_counter.result = info["result"]

        goal_per = 1 if status_counter.result == "goal" else 0
        status_counter.avg_goal_per = status_counter.avg_goal_per*(1-avg_alpha) + \
            goal_per*avg_alpha \
                if status_counter.avg_goal_per is not None else \
            goal_per

        status_counter.avg_loss = model.update()

        status_counter_dic = asdict(status_counter)
        status_counter_dic_list.append(status_counter_dic)
        pbar_episode.set_postfix(status_counter_dic, refresh=False)

        if status_counter.episode % sync_interval == 0:
            model.sync()

        if status_counter.episode % save_episodes == 0:
            weight_path = saved_path / f"episode={status_counter.episode:08d},avg_reward={status_counter.avg_reward:.3f}.pt"
            status_path = saved_path / "status_counter_dic_list.json"
            torch.save(model.policy_net.state_dict(), weight_path)
            with open(status_path, 'w') as f:
                json.dump(status_counter_dic_list, f, indent=4)
