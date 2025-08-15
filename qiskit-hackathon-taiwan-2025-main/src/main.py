# src/main.py
from __future__ import annotations

import os
import sys
import time
import ast
import argparse
import configparser
import csv

import numpy as np
import torch

# ---- plotting (PNG/CSV 저장) ----
import matplotlib
matplotlib.use("Agg")  # GUI 없이 파일 저장
import matplotlib.pyplot as plt

from qiskit import qpy
from qiskit.quantum_info.operators.symplectic import SparsePauliOp

from src.env import VQEnv
from src.agent import PPOAgent


# ---- Minimal PPO memory buffer (drop-in) ----
class _PatchedPPOMemory:
    def __init__(self, batch_size=64, max_size=4096):
        self.batch_size = int(batch_size)
        self.max_size = int(max_size)
        self.states, self.actions = [], []
        self.logprobs, self.values = [], []
        self.rewards, self.dones = [], []

    def store_memory(self, state, action, reward, logprob, value, done):
        # state/action을 1D float32로 보관
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        a = np.asarray(action, dtype=np.float32).reshape(-1)

        # logprob/value를 float로
        def _to_float(x):
            try:
                if hasattr(x, "detach"):
                    x = x.detach()
                if hasattr(x, "cpu"):
                    x = x.cpu()
                if hasattr(x, "numpy"):
                    x = x.numpy()
                return float(x)
            except Exception:
                try:
                    return float(x.item())
                except Exception:
                    return float(x)

        lp = _to_float(logprob)
        v  = _to_float(value)
        r  = float(reward)
        d  = float(done)

        self.states.append(s)
        self.actions.append(a)
        self.logprobs.append(lp)
        self.values.append(v)
        self.rewards.append(r)
        self.dones.append(d)

        # 최대 용량 초과 시 앞에서 제거
        overflow = len(self.states) - self.max_size
        if overflow > 0:
            for arr in (self.states, self.actions, self.logprobs, self.values, self.rewards, self.dones):
                del arr[:overflow]

    def clear(self):
        self.states.clear(); self.actions.clear()
        self.logprobs.clear(); self.values.clear()
        self.rewards.clear(); self.dones.clear()

    # ✅ agent.learn() 호환: 여러 이름을 같은 동작으로 alias
    def clear_memory(self): self.clear()
    def reset(self):        self.clear()
    def flush(self):        self.clear()

    def generate_batches(self):
        N = len(self.states)
        idx = np.arange(N)
        np.random.shuffle(idx)

        states   = torch.tensor(np.array(self.states,   dtype=np.float32))
        actions  = torch.tensor(np.array(self.actions,  dtype=np.float32))
        old_logp = torch.tensor(np.array(self.logprobs, dtype=np.float32)).view(-1, 1)
        values   = torch.tensor(np.array(self.values,   dtype=np.float32)).view(-1, 1)
        rewards  = torch.tensor(np.array(self.rewards,  dtype=np.float32)).view(-1, 1)
        dones    = torch.tensor(np.array(self.dones,    dtype=np.float32)).view(-1, 1)

        batches = []
        for start in range(0, N, self.batch_size):
            end = min(start + self.batch_size, N)
            batches.append(idx[start:end])

        return states, actions, old_logp, values, rewards, dones, batches


# ---------------------------
# Config 로딩 (방어 코드 포함)
# ---------------------------
def _load_cfg_or_die(cfg_path: str) -> configparser.ConfigParser:
    abs_path = os.path.abspath(cfg_path)
    print(f"[CFG] trying to read: {abs_path}")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"[CFG] file not found: {cfg_path}")

    cfg = configparser.ConfigParser()
    read_files = cfg.read(cfg_path, encoding="utf-8")
    if not read_files:
        raise SystemExit(f"[CFG] failed to read (empty or unreadable): {cfg_path}")

    print(f"[CFG] sections found: {cfg.sections()}")
    required = ["MOL", "TRAIN"]
    missing = [s for s in required if s not in cfg]
    if missing:
        raise SystemExit(f"[CFG] missing section(s): {missing}")
    return cfg


# ---------------------------
# 연산자 로더 (NPZ 1순위, QPY도 지원)
# ---------------------------
def load_qubit_op(path: str) -> SparsePauliOp:
    lower = path.lower()
    if lower.endswith(".npz"):
        data = np.load(path, allow_pickle=True)
        labels = data["labels"].tolist()
        creal = data["creal"]
        cimag = data["cimag"]
        coeffs = creal + 1j * cimag
        pairs = list(zip(labels, coeffs))  # [(label, complex)]
        return SparsePauliOp.from_list(pairs)

    if lower.endswith(".qpy"):
        with open(path, "rb") as f:
            objs = list(qpy.load(f))
        for obj in objs:
            if isinstance(obj, SparsePauliOp) or (
                hasattr(obj, "num_qubits") and hasattr(obj, "primitive")
            ):
                return obj
        raise ValueError("No SparsePauliOp found in QPY file.")

    raise ValueError(f"Unsupported operator file format: {path}")


# ---------------------------
# 학습 곡선 저장 (PNG/CSV) — 이동평균 추가
# ---------------------------
def _save_training_curves(out_dir, returns, final_Es, best_Es, fci_target):
    os.makedirs(out_dir, exist_ok=True)

    # CSV 저장
    csv_path = os.path.join(out_dir, "training_log.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return", "final_energy", "best_energy"])
        for i, (r, e, b) in enumerate(zip(returns, final_Es, best_Es), start=1):
            w.writerow([i, r, e, b])

    x = np.arange(1, len(returns) + 1, dtype=float)

    def _ma(y, k):
        if len(y) < 3 or k <= 1:
            return np.asarray(y, dtype=float)
        k = int(max(2, min(k, len(y))))
        w = np.ones(k, dtype=float) / k
        return np.convolve(np.asarray(y, dtype=float), w, mode="valid")

    # 가변 윈도우 (전체의 ~2% 정도)
    k_ret = max(5, len(returns) // 50)
    k_en  = max(5, len(final_Es) // 50)

    # Return curve
    plt.figure()
    plt.plot(x, returns, alpha=0.35, label="episode return (raw)")
    r_ma = _ma(returns, k_ret)
    if len(r_ma) > 2:
        plt.plot(np.arange(len(r_ma)) + 1 + (k_ret - 1), r_ma, label=f"return MA(k={k_ret})")
    plt.xlabel("episode"); plt.ylabel("return"); plt.title("PPO Return per Episode")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "return_curve.png"), dpi=150)
    plt.close()

    # Energy curve
    plt.figure()
    plt.plot(x, final_Es, alpha=0.35, label="final energy / ep (raw)")
    e_ma = _ma(final_Es, k_en)
    if len(e_ma) > 2:
        plt.plot(np.arange(len(e_ma)) + 1 + (k_en - 1), e_ma, label=f"energy MA(k={k_en})")
    plt.plot(x, np.minimum.accumulate(final_Es), "--", label="running best (min)")
    if best_Es:
        plt.plot(x, best_Es, label="reported best")
    if fci_target is not None:
        plt.axhline(fci_target, ls="--", label="FCI target")
    plt.xlabel("episode"); plt.ylabel("energy (Ha)"); plt.title("Energy per Episode")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "energy_curve.png"), dpi=150)
    plt.close()


# ---------------------------
# 환경 빌드: 우선 .npz/.qpy 주입, 없으면 Nature 경로
# ---------------------------
def build_env_from_config(cfg: configparser.ConfigParser):
    MOL = cfg["MOL"]
    TRAIN = cfg["TRAIN"]

    # 학습 파라미터
    num_episodes = TRAIN.getint("num_episodes", fallback=200)
    learning_rate = TRAIN.getfloat("learning_rate", fallback=3e-4)
    max_steps = TRAIN.getint("num_steps", fallback=20)
    max_circuit_depth = TRAIN.getint("max_circuit_depth", fallback=50)
    seed = TRAIN.getint("seed", fallback=42)
    conv_tol = TRAIN.getfloat("conv_tol", fallback=1e-5)
    log_every = TRAIN.getint("log_every", fallback=1)

    # 분자/연산자 메타
    mol_name = MOL.get("mol_name", fallback="Unknown")
    mapper_name = MOL.get("mapper_name", fallback="Jordan-Wigner")
    basis = MOL.get("basis", fallback="sto3g")

    # 1) 운영자 파일(.npz/.qpy)이 있으면 주입 모드
    operators_path = MOL.get("operators_path", "").strip()
    if operators_path and os.path.exists(operators_path):
        qubit_operator = load_qubit_op(operators_path)
        num_qubits = MOL.getint("num_qubits", fallback=getattr(qubit_operator, "num_qubits", None) or 0)
        ns_orb = MOL.getint("num_spatial_orbitals", fallback=None)
        fci_energy = MOL.getfloat("fci_energy")  # 주입 모드에선 필수

        if ns_orb is None:
            raise SystemExit("[CFG] num_spatial_orbitals is required when using operator injection mode.")

        env = VQEnv(
            molecule_name=mol_name,
            mapper_name=mapper_name,
            basis=basis,
            conv_tol=conv_tol,
            max_circuit_depth=max_circuit_depth,
            max_steps_per_episode=max_steps,
            # A) 주입 모드
            qubit_operator=qubit_operator,
            num_qubits=num_qubits,
            fci_energy=fci_energy,
            num_spatial_orbitals=ns_orb,
        )
        # 주입 모드에선 HF를 별도로 구성하지 않도록 유지(필요 시 env.py에서 처리)
        env.HF = None
        return env, num_episodes, learning_rate, max_steps, seed, conv_tol, log_every

    # 2) 없으면 Nature 생성 모드 (cfg에 atoms/coordinates 등이 있어야 함)
    atoms = MOL.get("atoms", fallback="")
    coords = MOL.get("coordinates", fallback="")
    if not atoms or not coords:
        raise SystemExit(
            "[CFG] operators_path not found and no atoms/coordinates provided.\n"
            "Provide 'operators_path' (.npz/.qpy) OR 'atoms' and 'coordinates' for Nature mode."
        )

    try:
        symbols = ast.literal_eval(atoms)            # ["Li","H"]
        geometry = ast.literal_eval(coords)          # ([...],[...])
    except Exception as e:
        raise SystemExit(f"[CFG] Failed to parse atoms/coordinates: {e}")

    multiplicity = MOL.getint("multiplicity", fallback=1)
    charge = MOL.getint("charge", fallback=0)
    num_electrons = MOL.getint("num_electrons", fallback=None)
    ns_orb = MOL.getint("num_spatial_orbitals", fallback=None)

    # (선택) num_particles "(a,b)" 형식 파싱
    num_particles = None
    if MOL.get("num_particles", fallback=""):
        try:
            num_particles = ast.literal_eval(MOL.get("num_particles"))
        except Exception:
            pass

    env = VQEnv(
        molecule_name=mol_name,
        mapper_name=mapper_name,
        basis=basis,
        conv_tol=conv_tol,
        max_circuit_depth=max_circuit_depth,
        max_steps_per_episode=max_steps,
        # B) Nature 생성 모드
        symbols=symbols,
        geometry=tuple(geometry),
        multiplicity=multiplicity,
        charge=charge,
        num_electrons=num_electrons,
        num_spatial_orbitals=ns_orb,
        num_particles=num_particles,
        make_hf=True,
    )
    return env, num_episodes, learning_rate, max_steps, seed, conv_tol, log_every


# ---------------------------
# PPOAgent 생성: 시그니처 자동 적응
# ---------------------------
def _make_agent(agent_cls, lr_value, state_dim, n_gates, n_qubits, train_cfg):
    """
    - 에이전트 생성 시 가능한 모든 시그니처를 시도
    - 필요하면 no-arg 생성자 경로로 만들고, 폴백 Actor/Critic 네트워크를 부착
    - 옵티마이저/하이퍼파라미터/메모리버퍼를 주입
    """
    import inspect

    # 1) 시그니처 검사 & 가능한 kwargs 구성
    init_kwargs = {}
    try:
        sig = inspect.signature(agent_cls.__init__)
        allowed = set(sig.parameters.keys()) - {"self"}
    except Exception:
        allowed = set()

    # state_dim 계열
    for k in ["state_dim", "input_dim", "obs_dim", "n_states", "obs_size"]:
        if k in allowed:
            init_kwargs[k] = int(state_dim)
            break
    # action_dim 계열(게이트 개수)
    for k in ["action_dim", "n_actions", "action_size", "num_gate_types", "gate_dim"]:
        if k in allowed:
            init_kwargs[k] = int(n_gates)
    # qubit 개수
    for k in ["num_qubits", "n_qubits", "action_qubits", "qubit_dim"]:
        if k in allowed:
            init_kwargs[k] = int(n_qubits)
    # 학습률
    for k in ["lr", "learning_rate", "alpha"]:
        if k in allowed:
            init_kwargs[k] = float(lr_value)
            break

    def _getfloat(name, default):
        try: return train_cfg.getfloat(name, fallback=default)
        except Exception: return default
    def _getint(name, default):
        try: return train_cfg.getint(name, fallback=default)
        except Exception: return default

    candidates = {
        "gamma":      _getfloat("gamma", 0.99),
        "gae_lambda": _getfloat("gae_lambda", 0.95),
        "num_epochs": _getint("num_epochs", 10),
        "epochs":     _getint("num_epochs", 10),
        "batch_size": _getint("batch_size", 64),
        "memory_size":_getint("memory_size", 4096),
        "buffer_size":_getint("memory_size", 4096),
        "max_size":   _getint("memory_size", 4096),
        "policy_clip":_getfloat("policy_clip", 0.2),
        "clip_coef":  _getfloat("policy_clip", 0.2),
        "clip_epsilon":_getfloat("policy_clip", 0.2),
        "device":     "cuda" if torch.cuda.is_available() else "cpu",
    }
    for k, v in candidates.items():
        if k in allowed:
            init_kwargs[k] = v

    # 2) 생성 시도
    try:
        agent = agent_cls(**init_kwargs)
        print(f"[AGENT] using kwargs: {{ " + ", ".join(f"{k}={init_kwargs[k]!r}" for k in sorted(init_kwargs.keys())) + " }}")
    except TypeError:
        # 축소/무인자 경로
        minimal = {}
        for k in ["state_dim", "input_dim", "obs_dim", "n_states", "obs_size"]:
            if k in init_kwargs:
                minimal[k] = init_kwargs[k]; break
        for k in ["action_dim", "n_actions", "action_size", "num_gate_types", "gate_dim"]:
            if k in init_kwargs:
                minimal[k] = init_kwargs[k]; break
        try:
            if minimal:
                agent = agent_cls(**minimal)
                print(f"[AGENT] using minimal kwargs: {minimal!r}")
            else:
                raise TypeError
        except TypeError:
            agent = agent_cls()
            print("[AGENT] constructor rejected kwargs (PPOAgent() takes no arguments); falling back to no-arg constructor.")
            print("[AGENT] using kwargs: {  } (no-arg constructor)")

    # 3) 폴백 네트워크 부착 (actor/critic가 없을 때)
    if not hasattr(agent, "actor") or not hasattr(agent, "critic"):
        def _safe_build_actor(ActorNetwork, state_dim, action_dim, n_qubits):
            import inspect
            sig = inspect.signature(ActorNetwork.__init__)
            params = set(sig.parameters.keys()) - {"self"}
            if {"state_dim", "action_dim", "num_qubits"} <= params:
                return ActorNetwork(state_dim=state_dim, action_dim=action_dim, num_qubits=n_qubits)
            if {"state_dim", "action_dim", "n_qubits"} <= params:
                return ActorNetwork(state_dim=state_dim, action_dim=action_dim, n_qubits=n_qubits)
            if {"input_dim", "num_actions", "num_qubits"} <= params:
                return ActorNetwork(input_dim=state_dim, num_actions=action_dim, num_qubits=n_qubits)
            if {"state_dim", "action_dim"} <= params:
                return ActorNetwork(state_dim=state_dim, action_dim=action_dim)
            if {"input_dim", "num_actions"} <= params:
                return ActorNetwork(input_dim=state_dim, num_actions=action_dim)
            try:
                return ActorNetwork(state_dim, action_dim, n_qubits)
            except TypeError:
                return ActorNetwork(state_dim, action_dim)

        def _safe_build_critic(CriticNetwork, state_dim, n_qubits):
            import inspect
            sig = inspect.signature(CriticNetwork.__init__)
            params = set(sig.parameters.keys()) - {"self"}
            if {"state_dim", "num_qubits"} <= params:
                return CriticNetwork(state_dim=state_dim, num_qubits=n_qubits)
            if {"input_dim", "num_qubits"} <= params:
                return CriticNetwork(input_dim=state_dim, num_qubits=n_qubits)
            if {"state_dim"} <= params:
                return CriticNetwork(state_dim=state_dim)
            if {"input_dim"} <= params:
                return CriticNetwork(input_dim=state_dim)
            try:
                return CriticNetwork(state_dim, n_qubits)
            except TypeError:
                return CriticNetwork(state_dim)

        try:
            from src.actor_critic_networks import ActorNetwork, CriticNetwork
            try:
                agent.actor  = _safe_build_actor(ActorNetwork, int(state_dim), int(n_gates), int(n_qubits))
                agent.critic = _safe_build_critic(CriticNetwork, int(state_dim), int(n_qubits))
                print("[AGENT] fallback networks attached (ActorNetwork/CriticNetwork via safe-builder).")
            except Exception as e_build:
                import torch.nn as nn
                class _FallbackActor(nn.Module):
                    def __init__(self, s, a):
                        super().__init__()
                        self.m = nn.Sequential(
                            nn.Linear(s,128), nn.ReLU(),
                            nn.Linear(128,128), nn.ReLU(),
                            nn.Linear(128,a)
                        )
                    def forward(self, x): return self.m(x)
                class _FallbackCritic(nn.Module):
                    def __init__(self, s):
                        super().__init__()
                        self.m = nn.Sequential(
                            nn.Linear(s,128), nn.ReLU(),
                            nn.Linear(128,128), nn.ReLU(),
                            nn.Linear(128,1)
                        )
                    def forward(self, x): return self.m(x)
                agent.actor  = _FallbackActor(int(state_dim), int(n_gates))
                agent.critic = _FallbackCritic(int(state_dim))
                print(f"[AGENT] fallback simple MLPs attached due to actor/critic build error: {e_build}")
        except Exception as e_import:
            import torch.nn as nn
            class _FallbackActor(nn.Module):
                def __init__(self, s, a):
                    super().__init__()
                    self.m = nn.Sequential(
                        nn.Linear(s,128), nn.ReLU(),
                        nn.Linear(128,128), nn.ReLU(),
                        nn.Linear(128,a)
                    )
                def forward(self, x): return self.m(x)
            class _FallbackCritic(nn.Module):
                def __init__(self, s):
                    super().__init__()
                    self.m = nn.Sequential(
                        nn.Linear(s,128), nn.ReLU(),
                        nn.Linear(128,128), nn.ReLU(),
                        nn.Linear(128,1)
                    )
                def forward(self, x): return self.m(x)
            agent.actor  = _FallbackActor(int(state_dim), int(n_gates))
            agent.critic = _FallbackCritic(int(state_dim))
            print(f"[AGENT] fallback simple MLPs attached (import error: {e_import})")

    # 4) Optimizer + 하이퍼파라미터 주입
    if not hasattr(agent, "device") or agent.device is None:
        agent.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _getfloat(name, default):
        try: return train_cfg.getfloat(name, fallback=default)
        except Exception: return default
    def _getint(name, default):
        try: return train_cfg.getint(name, fallback=default)
        except Exception: return default

    if not hasattr(agent, "gamma"):          agent.gamma = _getfloat("gamma", 0.99)
    if not hasattr(agent, "gae_lambda"):     agent.gae_lambda = _getfloat("gae_lambda", 0.95)
    if not hasattr(agent, "policy_clip"):    agent.policy_clip = _getfloat("policy_clip", 0.2)
    if not hasattr(agent, "clip_coef"):      agent.clip_coef = agent.policy_clip
    if not hasattr(agent, "clip_epsilon"):   agent.clip_epsilon = agent.policy_clip
    if not hasattr(agent, "num_epochs"):     agent.num_epochs = _getint("num_epochs", 10)
    if not hasattr(agent, "batch_size"):     agent.batch_size = _getint("batch_size", 64)

    if hasattr(agent, "actor") and not hasattr(agent, "actor_optimizer"):
        agent.actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=float(lr_value))
    if hasattr(agent, "critic") and not hasattr(agent, "critic_optimizer"):
        agent.critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=float(lr_value))

    try:
        agent.actor.to(agent.device); agent.critic.to(agent.device)
    except Exception:
        pass

    # 5) 메모리 버퍼 장착
    if not hasattr(agent, "memory_buffer") or agent.memory_buffer is None:
        bs  = _getint("batch_size", 64)
        cap = _getint("memory_size", 4096)
        agent.memory_buffer = _PatchedPPOMemory(batch_size=bs, max_size=cap)

    print("[AGENT] optimizers attached; gamma="
          f"{getattr(agent, 'gamma', None)} clip="
          f"{getattr(agent, 'policy_clip', getattr(agent, 'clip_coef', None))} "
          f"epochs={getattr(agent, 'num_epochs', None)} batch_size={getattr(agent, 'batch_size', None)}")

    return agent


# ---------------------------
# 학습 루프
# ---------------------------
def train(cfg_path: str):
    cfg = _load_cfg_or_die(cfg_path)
    env, num_episodes, lr, max_steps, seed, conv_tol, log_every = build_env_from_config(cfg)

    # === plotting buffers ===
    ep_returns, ep_final_Es, ep_best_Es = [], [], []

    # === 업데이트 주기(에피소드 단위) ===
    episodes_per_update = cfg["TRAIN"].getint("episodes_per_update", fallback=4)

    # 시드
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 초기 리셋 및 상태 차원 (시드 고정)
    obs, info = env.reset(seed=seed)
    state_dim = int(np.prod(np.array(obs).shape))
    print(f"[INFO] state_dim={state_dim}")

    # 액션 스펙
    action_spec = getattr(env, "action_space_spec", None)
    if action_spec is None:
        action_spec = {"gate_ids": [0, 1, 2, 3, 4], "num_qubits": getattr(env, "num_qubits", None)}
    n_gates = len(action_spec["gate_ids"])
    n_qubits = action_spec["num_qubits"]

    # 에이전트 생성
    agent = _make_agent(PPOAgent, lr, state_dim, n_gates, n_qubits, cfg["TRAIN"])

    global_best = float("inf")
    wall_start = time.time()

    for ep in range(1, num_episodes + 1):
        # 에피소드 시작 — 시드 고정 유지
        obs, info = env.reset(seed=seed)
        ep_ret, ep_len = 0.0, 0

        for t in range(max_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            action, logp, value = agent.sample_action(obs_t)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done_flag = float(terminated or truncated)

            # 메모리 저장 (구현별 명칭 차이 흡수)
            if hasattr(agent, "memory_buffer") and hasattr(agent.memory_buffer, "store_memory"):
                agent.memory_buffer.store_memory(obs, action, reward, logp, value, done_flag)
            elif hasattr(agent, "store"):
                agent.store(obs, action, reward, logp, value, done_flag)

            ep_ret += reward
            ep_len += 1
            obs = next_obs

            if terminated or truncated:
                break

        # === 업데이트 주기: 지정한 에피소드마다 learn() ===
        if (ep % episodes_per_update) == 0:
            if hasattr(agent, "learn"):
                agent.learn()
            elif hasattr(agent, "update"):
                agent.update()

        # 현재 에너지/최고 갱신
        curr_E = info["ep_energy"][-1] if "ep_energy" in info else float("nan")
        global_best = min(global_best, curr_E)

        # === per-episode 기록 (플롯용) ===
        if 'ep_reward' in env.info and len(env.info['ep_reward']) > 0:
            ep_ret_record = float(np.sum(env.info['ep_reward']))
        else:
            ep_ret_record = float(ep_ret)
        ep_returns.append(ep_ret_record)
        ep_final_Es.append(float(curr_E))
        if len(ep_best_Es) == 0:
            ep_best_Es.append(float(curr_E))
        else:
            ep_best_Es.append(min(ep_best_Es[-1], float(curr_E)))

        # 로그
        if ep % log_every == 0:
            print(f"[EP {ep:04d}] len={ep_len:02d}  return={ep_ret_record: .4f}  E={curr_E:.10f}  best={global_best:.10f}")

        # 목표 수렴 시 조기 종료
        if (global_best - env.fci_energy) <= conv_tol:
            print(f"[STOP] Reached target tolerance: |E - E_FCI| <= {conv_tol}")
            break

    # 루프가 episodes_per_update의 배수가 아니면 마지막으로 한 번 더 업데이트 (옵션)
    if (num_episodes % episodes_per_update) != 0:
        if hasattr(agent, "learn"):
            agent.learn()
        elif hasattr(agent, "update"):
            agent.update()

    wall_end = time.time()
    print(f"[DONE] total_time={wall_end - wall_start:.2f}s | best_E={global_best:.10f} | target={env.fci_energy:.10f}")

    # 결과 렌더
    env.render(mode=['energy', 'reward'], flag='train')

    # 플롯/CSV 저장
    out_dir = os.path.join("results", getattr(env, "mol_name", "Unknown"), "train", "plots")
    _save_training_curves(out_dir, ep_returns, ep_final_Es, ep_best_Es, fci_target=getattr(env, "fci_energy", None))
    print(f"[PLOT] saved curves & CSV to: {out_dir}")


# ---------------------------
# 엔트리포인트
# ---------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Train RL agent for variational quantum circuits.")
    ap.add_argument("config", type=str, help="Path to config file (e.g., src/config_lih.cfg)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not os.path.exists(args.config):
        print(f"Config not found: {args.config}")
        sys.exit(1)
    train(args.config)
