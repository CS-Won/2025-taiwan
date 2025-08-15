# src/env.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
from dataclasses import dataclass
import numbers
import warnings
import numpy as np
import gymnasium as gym

# Warnings off
warnings.filterwarnings("ignore")

# ---- Project helpers ----
from src.helper_functions.decoding import decode_actions_into_circuit
# 인코더는 래퍼로 감쌉니다 (아래에서 _RAW_ENCODE로 호출)
from src.helper_functions.encoding import encode_circuit_into_input_embedding as _RAW_ENCODE

# ---- Qiskit core ----
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info.operators.symplectic import SparsePauliOp

# ---- Nature stack (지연 사용; 주입 모드면 사실상 불필요) ----
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver
from qiskit_nature.second_q.mappers import JordanWignerMapper, BravyiKitaevMapper, ParityMapper


# =========================
# Encoder compatibility layer
# =========================
def _to_np_float32(x):
    """임의 출력(x)을 np.float32 ndarray로 강제 변환. 실패하면 None."""
    if x is None:
        return None
    try:
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "numpy"):
            x = x.numpy()
    except Exception:
        pass
    try:
        arr = np.asarray(x)
        if arr.size == 0:
            return None
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        return arr
    except Exception:
        return None


def _circuit_fallback_embedding(qc: QuantumCircuit, max_depth: int, energy_terms: Sequence[float]) -> np.ndarray:
    """
    인코더가 시그니처 불일치/None 반환 등으로 실패할 때,
    회로 정보로부터 고정 길이 임베딩(17차원)을 구성한다.
    """
    last_E_norm, best_E_norm, delta_E_norm = energy_terms if energy_terms is not None else (0.0, 0.0, 0.0)

    # depth
    depth = qc.depth() or 0
    depth_norm = depth / max(1, max_depth)

    # gate counts & ratios
    wanted = ["rx", "ry", "rz", "h", "cx", "cz", "x", "y", "z"]
    counts = {k: 0 for k in wanted}
    total = 0
    try:
        for item in getattr(qc, "data", []):
            op = item[0] if isinstance(item, (tuple, list)) and len(item) > 0 else getattr(item, "operation", None)
            name = getattr(op, "name", None)
            if isinstance(name, str):
                lname = name.lower()
                if lname in counts:
                    counts[lname] += 1
            total += 1
    except Exception:
        pass
    total = max(total, 1)
    ratios = [counts[k] / total for k in wanted]  # 9

    # parameter stats
    theta_vals = []
    try:
        for item in getattr(qc, "data", []):
            op = item[0] if isinstance(item, (tuple, list)) and len(item) > 0 else getattr(item, "operation", None)
            params = getattr(op, "params", []) if op is not None else []
            for p in params:
                if isinstance(p, numbers.Real):
                    theta_vals.append(float(p))
    except Exception:
        pass
    if theta_vals:
        theta_arr = np.asarray(theta_vals, dtype=np.float64)
        theta_mean = float(theta_arr.mean())
        theta_std = float(theta_arr.std())
        theta_sumn = float(np.abs(theta_arr).sum() / (np.pi * len(theta_arr)))
    else:
        theta_mean = 0.0
        theta_std = 0.0
        theta_sumn = 0.0

    total_norm = total / max(1, max_depth)

    features = [
        last_E_norm, best_E_norm, delta_E_norm,  # 3
        depth_norm,                              # 1
        *ratios,                                 # 9
        total_norm, theta_sumn, theta_mean, theta_std  # 4
    ]  # 17
    return np.asarray(features, dtype=np.float32)


def encode_circuit_into_input_embedding(qc: QuantumCircuit, *args, **kwargs) -> np.ndarray:
    """
    호환 래퍼:
      - 다양한 시그니처(키워드/위치 인자)를 시도
      - 배열 변환 실패 시 회로 기반 17차원 fallback 제공
      - 항상 np.float32 ndarray 반환
    """
    et = kwargs.pop("energy_terms", None)
    md = kwargs.pop("max_depth", None)

    try_order = []
    # 가장 단순 호출 먼저
    try_order.append(lambda: _RAW_ENCODE(qc))
    # 키워드/위치 조합 다양하게 시도
    if et is not None or md is not None:
        try_order.append(lambda: _RAW_ENCODE(qc, energy_terms=et, max_depth=md))
    if et is not None:
        try_order.append(lambda: _RAW_ENCODE(qc, energy_terms=et))
        try_order.append(lambda: _RAW_ENCODE(qc, et))
    if md is not None:
        try_order.append(lambda: _RAW_ENCODE(qc, max_depth=md))
    if md is not None and et is not None:
        try_order.append(lambda: _RAW_ENCODE(qc, md, et))

    last_err = None
    for call in try_order:
        try:
            out = call()
            if isinstance(out, (list, tuple)):
                for cand in out:
                    arr = _to_np_float32(cand)
                    if arr is not None:
                        return arr
            arr = _to_np_float32(out)
            if arr is not None:
                return arr
        except TypeError as e:
            last_err = e
            continue

    # 최후의 보루: 회로 기반 임베딩
    if et is None:
        et = (0.0, 0.0, 0.0)
    if md is None:
        md = 1
    return _circuit_fallback_embedding(qc, md, et)


# =========================
# Environment
# =========================
@dataclass
class RenderFlags:
    show_circuit: bool = True
    show_energy: bool = True
    show_reward: bool = True


class VQEnv(gym.Env):
    """
    - A) 연산자 주입 모드: qubit_operator(SparsePauliOp) + fci_energy 외부 전달
    - B) Nature 생성 모드: symbols/geometry 등으로 PySCF→ActiveSpace→Mapper 생성

    상태: 회로 기반 임베딩 + (last_E, best_E, delta_E) 정규화
    행동: [gate_id, target, control or -1, theta]
    보상: 에너지 개선 - 깊이 패널티 + 수렴 보너스
    """

    metadata = {"render_modes": ["circuit", "energy", "reward"], "render_fps": 60}

    def __init__(
        self,
        *,
        # 공통 HPs
        molecule_name: str = "Unknown",
        mapper_name: str = "Jordan-Wigner",
        basis: str = "sto3g",
        conv_tol: float = 1e-5,
        max_circuit_depth: int = 50,
        max_steps_per_episode: int = 20,

        # A) 주입 모드
        qubit_operator: Optional[SparsePauliOp] = None,
        num_qubits: Optional[int] = None,
        fci_energy: Optional[float] = None,
        num_spatial_orbitals: Optional[int] = None,  # HF 생성 시 필요할 수 있음
        num_particles: Optional[Tuple[int, int]] = None,  # HF 생성 시 필요할 수 있음

        # B) Nature 생성 모드
        symbols: Optional[List[str]] = None,
        geometry: Optional[Tuple[List[float], ...]] = None,
        multiplicity: int = 1,
        charge: int = 0,
        num_electrons: Optional[int] = None,
        # num_spatial_orbitals / num_particles 위와 공유
        make_hf: bool = True,
    ) -> None:
        super().__init__()

        # Hyperparameters
        self.molecule_name = molecule_name
        self.mol_name = molecule_name
        self.basis = basis
        self.conv_tol = float(conv_tol)
        self.max_circuit_depth = int(max_circuit_depth)
        self.max_steps_per_episode = int(max_steps_per_episode)

        # Mapper 선택
        if mapper_name == "Jordan-Wigner":
            mapper = JordanWignerMapper()
        elif mapper_name == "Bravyi-Kitaev":
            mapper = BravyiKitaevMapper()
        elif mapper_name == "Parity":
            mapper = ParityMapper(num_particles=num_particles)
        else:
            raise ValueError(f"Unknown mapper_name: {mapper_name}")

        # ----- A) 연산자 주입 모드 -----
        if qubit_operator is not None:
            if not isinstance(qubit_operator, SparsePauliOp):
                raise ValueError("qubit_operator must be a Qiskit SparsePauliOp.")
            if fci_energy is None:
                raise ValueError("fci_energy must be provided when injecting qubit_operator.")

            self.qubit_operator = qubit_operator
            self.num_qubits = int(num_qubits or qubit_operator.num_qubits)
            self.fci_energy = float(fci_energy)

            # HF는 num_spatial_orbitals & num_particles가 유효할 때만 생성
            if isinstance(num_spatial_orbitals, int) and isinstance(num_particles, tuple):
                try:
                    self.HF = HartreeFock(num_spatial_orbitals, num_particles, mapper)
                except Exception:
                    self.HF = None
            else:
                self.HF = None

        # ----- B) Nature 생성 모드 -----
        else:
            if not isinstance(symbols, list) or geometry is None:
                raise ValueError("Nature mode requires symbols(list) and geometry(tuple of [x,y,z]).")
            if num_electrons is None or num_spatial_orbitals is None:
                raise ValueError("Nature mode requires num_electrons and num_spatial_orbitals.")

            molecule_info = MoleculeInfo(
                symbols=symbols,
                coords=geometry,
                multiplicity=multiplicity,
                charge=charge,
            )
            drv = PySCFDriver.from_molecule(molecule_info, basis=self.basis)
            problem = drv.run()

            transformer = ActiveSpaceTransformer(
                num_electrons=num_electrons,
                num_spatial_orbitals=num_spatial_orbitals
            )
            problem = transformer.transform(problem)

            ham = problem.second_q_ops()[0]
            self.qubit_operator = mapper.map(ham)
            self.num_qubits = int(self.qubit_operator.num_qubits)

            # FCI 기준
            eig = NumPyMinimumEigensolver().compute_minimum_eigenvalue(self.qubit_operator)
            self.fci_energy = float(problem.interpret(eig).total_energies[0].real)

            # HF (옵션)
            if make_hf:
                try:
                    self.HF = HartreeFock(num_spatial_orbitals, num_particles, mapper)
                except Exception:
                    self.HF = None
            else:
                self.HF = None

        # 프리미티브
        self._estimator = StatevectorEstimator()

        # 러닝 중 변수들
        self.ansatz: QuantumCircuit = QuantumCircuit(self.num_qubits)
        self.current_energy: float = np.inf
        self.prev_energy: float = np.inf
        self.best_energy: float = np.inf
        self.depth: int = 0
        self.reward: float = 0.0
        self.state: Optional[np.ndarray] = None
        self.terminated: bool = False
        self.truncated: bool = False
        self.counter: int = 0
        self.info: Dict[str, Any] = {'ep_reward': [], 'ep_energy': []}
        # 정체 구간용 쿨다운 카운터
        self.no_improve_steps = 0        # 최근 에너지 개선이 없던 스텝 수
        self.fallback_cooldown = 5       # K: K스텝 이상 정체일 때만 "강한" 폴백 사용

        # action meta (정책 초기화용)
        self.action_spec = {"gate_ids": [0, 1, 2, 3, 4], "num_qubits": self.num_qubits}

        # Gym placeholders (reset에서 실제 shape로 갱신)
        self.action_space = 5  # 프로젝트 구현에서 별도 사용
        self.observation_space = gym.spaces.Box(
            low=np.array([-1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
            shape=(3,),
            dtype=np.float32,
        )

        print(f"\nNumber of spatial orbitals: {num_spatial_orbitals}")
        print(f"Number of particles: {num_particles}")
        print(f"Number of qubits: {self.num_qubits}")
        print(f"FCI Energy: {self.fci_energy}")

    # ====== 행동 디코더 (약한 각도 노이즈 주입) ======
    def _decode_action_safe(self, action) -> Optional[QuantumCircuit]:
        """
        에이전트가 내는 action 형식(torch.Tensor/np.ndarray/list/dict)을 모두 수용하고
        게이트/타겟/컨트롤/세타를 유효 범위로 정규화한 뒤 회로로 변환한다.
        실패하면 None을 반환한다.
        """
        try:
            a = action
            if hasattr(a, "detach"):
                a = a.detach().cpu().numpy()
            elif hasattr(a, "numpy"):
                a = a.numpy()
            a = np.asarray(a, dtype=float).ravel()
        except Exception:
            return None

        if a.size == 0:
            return None

        n_gates = len(self.action_spec["gate_ids"]) if "gate_ids" in self.action_spec else 5

        gate_id = int(np.clip(round(a[0]), 0, n_gates - 1))
        target = int(np.clip(round(a[1] if a.size > 1 else 0), 0, self.num_qubits - 1))
        control_raw = int(round(a[2])) if a.size > 2 else -1
        control = -1 if control_raw < 0 else int(np.clip(control_raw, 0, self.num_qubits - 1))
        if control == target:
            control = -1

        theta = float(a[3]) if a.size > 3 else 0.0
        # 각도 [-pi, pi] 래핑
        try:
            theta = ((theta + np.pi) % (2 * np.pi)) - np.pi
        except Exception:
            pass
        # 너무 작은 각도는 탐색 노이즈 (축소: ±0.10)
        if abs(theta) < 1e-3:
            theta = float(np.random.uniform(-0.10, 0.10))

        try:
            qc = decode_actions_into_circuit([gate_id, target, control, theta])
        except Exception:
            return None
        return qc

    # ====== 폴백 랜덤 게이트 (강/약 모드) ======
    def _fallback_random_step_qc(self, *, strong: bool = False) -> QuantumCircuit:
        """
        디코딩 실패 또는 무의미한 회로일 때 작은 변화를 주는 폴백 회로.
        - strong=False: 단일 회전 위주(90%), 각도 ±0.15
        - strong=True : 2큐빗 비율 증가(30%), 각도 ±0.35
        """
        qc = QuantumCircuit(self.num_qubits)
        q = int(np.random.randint(0, self.num_qubits))
        angle = 0.35 if strong else 0.15
        theta = float(np.random.uniform(-angle, angle))

        twoq_prob = 0.30 if strong else 0.10
        if (self.num_qubits > 1) and (np.random.rand() < twoq_prob):
            c = (q + 1) % self.num_qubits
            qc.h(q)
            qc.cx(c, q)
            qc.rz(theta, q)
        else:
            which = np.random.choice(["rx", "ry", "rz"])
            if which == "rx":
                qc.rx(theta, q)
            elif which == "ry":
                qc.ry(theta, q)
            else:
                qc.rz(theta, q)
        return qc

    # ---------- internals ----------
    def compute_expectation_value(self, ansatz: QuantumCircuit, hamiltonian: SparsePauliOp, params: Sequence) -> float:
        """<psi|H|psi> 기대값 계산."""
        pub = (ansatz, hamiltonian, params)
        try:
            res = self._estimator.run([pub]).result()[0]
            expectation_value = float(res.data.evs)
        except Exception as e:
            print(f"[env] Estimator error: {e}")
            expectation_value = float("inf")
        return expectation_value

    def compute_reward(self) -> float:
        """
        reward = wE * (E_prev - E_curr)/|E_FCI|
               - wD * (depth / max_depth)
               + 1.0 (if |E_curr - E_FCI| <= conv_tol)
               - 0.5 (if depth > max_depth and terminate)
        """
        wE, wD = 1.0, 0.01
        depth_term = self.depth / max(1, self.max_circuit_depth)
        energy_improve = (self.prev_energy - self.current_energy) / (abs(self.fci_energy) + 1e-12)

        r = wE * energy_improve - wD * depth_term
        if (self.current_energy - self.fci_energy) <= self.conv_tol:
            r += 1.0
        if self.depth > self.max_circuit_depth:
            r -= 0.5
            self.terminated = True
        return float(r)

    # ---------- Gym API ----------
    def reset(self, seed: int = 42, options: dict = {}) -> tuple:
        """
        환경 초기화. 상태 임베딩을 만들고 observation_space를 실제 길이에 맞게 갱신.
        """
        np.random.seed(seed)

        print('\nReseting the environment...')
        self.terminated = False
        self.truncated = False
        self.counter = 0
        self.no_improve_steps = 0  # 쿨다운 카운터 리셋

        # 초기 회로 (HF가 있으면 얹기)
        self.ansatz = QuantumCircuit(self.num_qubits)
        if getattr(self, "HF", None) is not None:
            try:
                self.ansatz = self.ansatz.compose(self.HF)
            except Exception:
                pass

        # 초기 에너지
        self.current_energy = float(self.compute_expectation_value(self.ansatz, self.qubit_operator, []))
        self.prev_energy = self.current_energy
        self.best_energy = self.current_energy
        self.depth = self.ansatz.depth() or 0

        # 상태 인코딩 (+ 에너지 terms)
        last_E_norm = (self.prev_energy - self.fci_energy) / (abs(self.fci_energy) + 1e-12)
        best_E_norm = (self.best_energy - self.fci_energy) / (abs(self.fci_energy) + 1e-12)
        delta_E_norm = 0.0

        self.state = encode_circuit_into_input_embedding(
            self.ansatz,
            energy_terms=[last_E_norm, best_E_norm, delta_E_norm],
        )

        # observation_space 갱신
        low = np.full(self.state.shape, -1.0, dtype=np.float32)
        high = np.full(self.state.shape, 1.0, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=low, high=high, shape=self.state.shape, dtype=np.float32
        )

        self.info = {'ep_reward': [], 'ep_energy': [self.current_energy]}
        return self.state, self.info

    def step(self, action: List) -> tuple:
        """
        Returns a single experience from the environment.
        action: [gate_id(int), target(int), control(int or -1), theta(float)]
        반환: (state, reward, terminated, truncated, info)
        """
        if self.terminated or self.truncated:
            raise RuntimeError("Episode finished. Call reset() before step().")

        self.counter += 1

        # 1) 행동 → 안전 디코딩
        step_qc = self._decode_action_safe(action)

        # 2) 디코딩 실패/무의미 회로면 폴백 (정체 K스텝 이상이면 '강한' 폴백)
        if (step_qc is None) or (hasattr(step_qc, "depth") and (step_qc.depth() or 0) == 0):
            use_strong = (self.no_improve_steps >= self.fallback_cooldown)
            step_qc = self._fallback_random_step_qc(strong=use_strong)

        # 3) 회로 compose (유효할 때만)
        if step_qc is not None:
            if step_qc.num_qubits == self.num_qubits:
                self.ansatz = self.ansatz.compose(step_qc)
            elif step_qc.num_qubits < self.num_qubits:
                self.ansatz = self.ansatz.compose(step_qc, qubits=range(step_qc.num_qubits))
            # > num_qubits 인 회로는 무시

        # 4) 에너지/깊이 갱신
        new_energy = float(self.compute_expectation_value(self.ansatz, self.qubit_operator, []))
        self.prev_energy = self.current_energy
        self.current_energy = new_energy
        self.best_energy = min(self.best_energy, self.current_energy)
        self.depth = self.ansatz.depth() or 0

        # 5) 에너지 개선 유무로 쿨다운 카운터 업데이트
        #    (작은 임계값: 1e-4 Ha)
        if (self.prev_energy - self.current_energy) > 1e-4:
            self.no_improve_steps = 0
        else:
            self.no_improve_steps += 1

        # 6) 보상
        self.reward = self.compute_reward()

        # 7) 상태 인코딩 (에너지 terms 포함)
        last_E_norm  = (self.prev_energy  - self.fci_energy) / (abs(self.fci_energy) + 1e-12)
        best_E_norm  = (self.best_energy  - self.fci_energy) / (abs(self.fci_energy) + 1e-12)
        delta_E_norm = (self.prev_energy  - self.current_energy) / (abs(self.fci_energy) + 1e-12)

        self.state = encode_circuit_into_input_embedding(
            self.ansatz,
            energy_terms=[last_E_norm, best_E_norm, delta_E_norm],
        )

        # 8) 종료/트렁케이션
        if (self.current_energy - self.fci_energy) <= self.conv_tol:
            self.terminated = True
        if self.counter >= self.max_steps_per_episode:
            self.truncated = True

        # 9) info 갱신
        self.info.setdefault('ep_energy', []).append(self.current_energy)
        self.info.setdefault('ep_reward', []).append(float(self.reward))
        self.info.setdefault('depth', []).append(int(self.depth))

        return self.state, float(self.reward), self.terminated, self.truncated, self.info

    # ---------- Render ----------
    def render(self, mode: Optional[List[str]] = None, flag: str = 'train'):
        flags = RenderFlags(
            show_circuit=("circuit" in (mode or [])),
            show_energy=("energy" in (mode or [])),
            show_reward=("reward" in (mode or [])),
        )
        print(f"\n[Render:{flag}] steps={self.counter} depth={self.depth}")
        if flags.show_circuit:
            try:
                print(self.ansatz.draw(fold=120))
            except Exception:
                print("[render] circuit draw failed.")
        if flags.show_energy and "ep_energy" in self.info:
            arr = np.asarray(self.info["ep_energy"], dtype=float)
            tail = arr[-5:] if arr.size else arr
            print(f"Energy trace (last5): {tail}")
            print(f"Current={self.current_energy:.10f}  Best={self.best_energy:.10f}  Target={self.fci_energy:.10f}")
        if flags.show_reward and "ep_reward" in self.info:
            rarr = np.asarray(self.info["ep_reward"], dtype=float)
            tail = rarr[-5:] if rarr.size else rarr
            print(f"Reward trace (last5): {tail}  Sum={rarr.sum():.4f}")

    # ---------- convenience ----------
    @property
    def observation_space_shape(self) -> Tuple[int]:
        return tuple(self.observation_space.shape) if self.observation_space is not None else (0,)

    @property
    def action_space_spec(self) -> Dict[str, Any]:
        return self.action_spec
