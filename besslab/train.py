"""Small CPU Double-DQN experiment. PyTorch is an optional training dependency."""
from collections import deque
from dataclasses import asdict
import numpy as np
from .core import Battery, observation, transition, simulate
from .policies import NeuralPolicy


def train_dqn(train, validation, seed=7, episodes=160, battery=Battery(), signal_column=None):
    import torch
    from torch import nn
    if episodes < 1:
        raise ValueError("episodes must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
    target = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))
    target.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    memory = deque(maxlen=20000)
    mean, std = float(train.price_aud_mwh.mean()), max(float(train.price_aud_mwh.std()), 1.0)
    days = [(g.price_aud_mwh.to_numpy(), g[signal_column or "price_aud_mwh"].to_numpy())
            for _, g in train.groupby(train.timestamp.dt.date)]
    reward_scale = max(std*battery.power_mw*battery.dt_hours, 1.0)
    best, best_score, history = None, -np.inf, []

    def export():
        return dict(format_version=1, algorithm="Double DQN", seed=seed,
                    signal_column=signal_column or "price_aud_mwh",
                    price_mean=mean, price_std=std, battery=asdict(battery),
                    reward_scale=reward_scale, gamma=0.99,
                    layers=[dict(weight=m.weight.detach().numpy().tolist(),
                                 bias=m.bias.detach().numpy().tolist())
                            for m in net if isinstance(m, nn.Linear)])

    for episode in range(episodes):
        prices, signals = days[int(rng.integers(len(days)))]
        energy, total = battery.initial_energy, 0.0
        epsilon = max(0.05, 1.0-episode/(episodes*0.8))
        for t, price in enumerate(prices):
            state = observation(energy, signals[t], t, len(prices), mean, std, battery)
            with torch.no_grad():
                action = int(rng.integers(3)) if rng.random() < epsilon else int(net(torch.tensor(state)).argmax())
            energy, power = transition(energy, [0, battery.power_mw, -battery.power_mw][action],
                                       len(prices)-t-1, battery)
            reward = -power*battery.dt_hours*price-abs(power)*battery.dt_hours*battery.degradation_per_mwh
            total += reward
            done = t == len(prices)-1
            nxt = np.zeros(5, dtype=np.float32) if done else observation(
                energy, signals[t+1], t+1, len(prices), mean, std, battery)
            memory.append((state, action, reward/reward_scale, nxt, float(done)))
            if len(memory) >= 64 and t % 2 == 0:
                batch = [memory[int(i)] for i in rng.choice(len(memory), 64, replace=False)]
                states, actions, rewards, next_states, dones = zip(*batch)
                x, xn = torch.tensor(np.array(states)), torch.tensor(np.array(next_states))
                q = net(x).gather(1, torch.tensor(actions)[:, None]).squeeze(1)
                with torch.no_grad():
                    chosen = net(xn).argmax(dim=1, keepdim=True)
                    y = torch.tensor(rewards, dtype=torch.float32) + 0.99*(1-torch.tensor(dones))*target(xn).gather(1, chosen).squeeze(1)
                loss = nn.functional.smooth_l1_loss(q, y.float())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
        if (episode+1) % 5 == 0:
            target.load_state_dict(net.state_dict())
        if (episode+1) % 10 == 0 or episode == episodes-1:
            artifact = export()
            score = float(simulate(validation, NeuralPolicy(artifact, battery), battery,
                                  decision_prices=validation[signal_column].to_numpy() if signal_column else None).net_aud.sum())
            history.append(dict(episode=episode+1, validation_net_aud=score, training_day_net_aud=total))
            if score > best_score:
                best_score, best = score, artifact
                best["selected_episode"] = episode+1
    best.update(validation_net_aud=best_score, requested_episodes=episodes, history=history)
    return best
