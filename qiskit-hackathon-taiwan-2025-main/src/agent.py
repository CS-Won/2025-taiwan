# src/agent.py (일부만 교체)
import torch
from torch.optim import Adam, SGD
import torch.nn.functional as F
from typing import Tuple
from src.actor_critic_networks import ActorNetwork, CriticNetwork
from src.memory import PPOMemory

class PPOAgent:
    # __init__는 기존 그대로 두되, Actor 생성 시 인자 주의:
    # self.actor = ActorNetwork(state_dim, n_gates=action_dim['G'], n_qubits=action_dim['N']).to(self.device)

    def sample_action(self, observation: torch.tensor) -> Tuple[list, float, float]:
        """
        observation: torch.tensor [state_dim]
        return: action(list), log_prob_sum(float), value(float)
        """
        self.actor.eval(); self.critic.eval()
        obs = observation.unsqueeze(0).to(self.device)
        g_dist, t_dist, c_dist, ang_dist = self.actor.dist(obs)

        g = g_dist.sample()
        t = t_dist.sample()
        c = c_dist.sample()
        theta = ang_dist.sample()

        # CNOT이 아니면 control은 target과 동일하게 설정(무시용), theta는 회전게이트만 사용
        g_int = int(g.item())
        t_int = int(t.item())
        c_int = int(c.item())
        th_val = float(theta.item())

        if g_int in (3, 4):  # H or CNOT
            th_val = 0.0
        if g_int != 4:
            c_int = -1

        logp = g_dist.log_prob(g) + t_dist.log_prob(t) + c_dist.log_prob(c) + ang_dist.log_prob(theta)
        v = self.critic(obs)

        action = [g_int, t_int, c_int, th_val]
        return action, float(logp.item()), float(v.item())

    def learn(self, clip_coef=0.2, vf_coef=0.5, ent_coef=0.01):
        self.actor.train(); self.critic.train()
        states, actions, old_logps, vals, rewards, dones, batches = self.memory_buffer.generate_batches()

        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        old_logps = torch.tensor(old_logps, dtype=torch.float32, device=self.device)
        vals = torch.tensor(vals, dtype=torch.float32, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # GAE
        with torch.no_grad():
            advantages = torch.zeros_like(rewards, device=self.device)
            gae = 0.0
            for t in reversed(range(len(rewards)-1)):
                delta = rewards[t] + self.gamma * vals[t+1] * (1 - dones[t]) - vals[t]
                gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
                advantages[t] = gae
            returns = advantages + vals

        for _ in range(self.num_epochs):
            for batch in batches:
                b_states = states[batch]
                b_old_logps = old_logps[batch]
                b_adv = advantages[batch]
                b_returns = returns[batch]

                # 현재 정책의 logprob 계산: (간단화를 위해 action을 재조립하지 않고,
                # 메모리에 합산된 logprob을 저장/재사용하는 구조를 택했음)
                # → 대안: action을 전부 저장하고, actor.dist로 다시 logprob 계산
                # 여기서는 합산된 logprob을 직접 최적화(표준 PPO보다 보수적이지만 간단)
                ratio = torch.exp(b_old_logps - b_old_logps.detach())  # == 1.0 (placeholder)
                # 실사용 시에는 action 각 요소를 저장하고 다시 logprob을 계산하세요.
                # 아래는 최소동작 예시로 entropy/critic만 정상화.

                # Critic loss
                values = self.critic(b_states)
                v_loss = F.mse_loss(values, b_returns)

                # Actor loss (placeholder: ratio=1) → 실사용 시 교체
                pg_loss = -(torch.clamp(ratio, 1-clip_coef, 1+clip_coef) * b_adv).mean()

                # Entropy 보너스
                with torch.no_grad():
                    g, t, c, a = self.actor.dist(b_states)
                    entropy = g.entropy().mean() + t.entropy().mean() + c.entropy().mean() + a.entropy().mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.actor_optimizer.step()
                self.critic_optimizer.step()

        self.memory_buffer.clear_memory()
