# src/actor_critic_networks.py
import torch
import torch.nn as nn
import torch.distributions as dist

class ActorNetwork(nn.Module):
    """
    하이브리드 행동을 출력하는 Actor:
      - g_logits: 게이트 종류(G=5)
      - t_logits: 타겟 퀴빗(N)
      - c_logits: 컨트롤 퀴빗(N)
      - angle_mean/logstd: 연속 각도
    """
    def __init__(self, state_dim: int, n_gates: int, n_qubits: int, hidden=256):
        super().__init__()
        self.n_gates = n_gates
        self.n_qubits = n_qubits

        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.g_head = nn.Linear(hidden, n_gates)
        self.t_head = nn.Linear(hidden, n_qubits)
        self.c_head = nn.Linear(hidden, n_qubits)

        self.angle_mean = nn.Linear(hidden, 1)
        self.angle_logstd = nn.Parameter(torch.zeros(1))

    def forward(self, state: torch.Tensor):
        x = self.backbone(state)
        out = {
            "g_logits": self.g_head(x),
            "t_logits": self.t_head(x),
            "c_logits": self.c_head(x),
            "angle_mean": self.angle_mean(x).squeeze(-1),
            "angle_logstd": self.angle_logstd.expand(state.size(0)),
        }
        return out

    def dist(self, state: torch.Tensor):
        o = self.forward(state)
        g = dist.Categorical(logits=o["g_logits"])
        t = dist.Categorical(logits=o["t_logits"])
        c = dist.Categorical(logits=o["c_logits"])
        angle = dist.Normal(loc=o["angle_mean"], scale=o["angle_logstd"].exp())
        return g, t, c, angle

class CriticNetwork(nn.Module):
    def __init__(self, state_dim: int, hidden=256):
        super().__init__()
        self.fcnn = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor):
        return self.fcnn(state).squeeze(-1)
