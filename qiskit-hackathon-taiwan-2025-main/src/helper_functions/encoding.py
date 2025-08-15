# src/helper_functions/encoding.py
from typing import List
from qiskit.circuit import QuantumCircuit
import torch
import numpy as np

def _circuit_stats(qc):
    """
    Qiskit 0.x/1.x 모두 호환되게 회로 통계 추출.
    반환: depth, oneq_ratio, twoq_ratio, rot, cnot, per_q_depth(list), n_qubits
    """
    # 안전하게 큐빗 수
    n = getattr(qc, "num_qubits", len(getattr(qc, "qubits", []))) or 0
    depth = qc.depth() or 0

    total = 0
    oneq = 0
    twoq = 0
    rot = 0
    cnot = 0
    per_q_counts = [0] * n

    # q 인덱스를 안전하게 얻는 헬퍼
    def _q_idx(q):
        # Terra 1.x
        try:
            return qc.find_bit(q).index
        except Exception:
            pass
        # 예전/비공개 속성
        try:
            return q._index
        except Exception:
            pass
        # 최후: 리스트 검색
        try:
            return qc.qubits.index(q)
        except Exception:
            return None

    for item in getattr(qc, "data", []):
        # Terra 0.x: (op, qargs, cargs)
        # Terra 1.x: CircuitInstruction with .operation/.qubits/.clbits
        try:
            op, qargs, cargs = item
        except Exception:
            try:
                op = item.operation
                qargs = item.qubits
                cargs = item.clbits
            except Exception:
                continue

        total += 1
        qargs = qargs or []
        qcount = len(qargs)

        if qcount == 1:
            oneq += 1
        elif qcount == 2:
            twoq += 1

        name = str(getattr(op, "name", "")).lower()
        if name in ("rx", "ry", "rz"):
            rot += 1
        if name in ("cx", "cnot"):
            cnot += 1

        for q in qargs:
            idx = _q_idx(q)
            if idx is not None and 0 <= idx < n:
                per_q_counts[idx] += 1

    oneq_ratio = oneq / total if total else 0.0
    twoq_ratio = twoq / total if total else 0.0

    return depth, oneq_ratio, twoq_ratio, rot, cnot, per_q_counts, n

def encode_circuit_into_input_embedding(qc: QuantumCircuit,
                                        max_depth: int = 50,
                                        energy_terms: List[float] | None = None) -> torch.Tensor:
    """
    회로를 고정 길이 텐서로 인코딩.
    - per_q_depth(list) → numpy array로 변환 후 정규화
    - rot, cnot(스칼라)는 per-qubit로 브로드캐스트하여 3*n 형태 [rot_arr, cnot_arr, depth_arr] 구성
    - global_feats: [depth_norm, oneq_ratio, twoq_ratio]
    - energy_terms가 주어지면 뒤에 이어붙임
    """
    depth, oneq_ratio, twoq_ratio, rot, cnot, per_q_depth, n = _circuit_stats(qc)

    # numpy 배열로 안전 변환
    per_q_depth = np.asarray(per_q_depth, dtype=np.float32) if n > 0 else np.zeros(0, dtype=np.float32)

    # 정규화
    depth_norm = float(min(depth / max(1, max_depth), 1.0))
    # per-qubit depth 정규화 (최대값 기준)
    if per_q_depth.size > 0:
        per_q_depth_norm = per_q_depth / max(1.0, float(per_q_depth.max()))
    else:
        per_q_depth_norm = per_q_depth

    # rot, cnot은 스칼라 카운트 → per-qubit로 브로드캐스트
    rot_arr  = np.full(n, float(rot),  dtype=np.float32)
    cnot_arr = np.full(n, float(cnot), dtype=np.float32)
    # 대략적인 정규화를 위해 per_q_depth 합을 분모로 사용
    # (2큐빗 게이트는 두 번 카운트되어 과대추정 가능하지만 일관된 스케일링 목적)
    denom = float(per_q_depth.sum()) if per_q_depth.size > 0 else 0.0
    if denom > 0.0:
        rot_arr  = rot_arr  / denom
        cnot_arr = cnot_arr / denom

    # 전역 피처(3)
    global_feats = np.array([depth_norm, float(oneq_ratio), float(twoq_ratio)], dtype=np.float32)

    # per-qubit 피처(3*n) = [rot_arr, cnot_arr, per_q_depth_norm]
    per_qubit_feats = np.stack([rot_arr, cnot_arr, per_q_depth_norm], axis=1).reshape(-1).astype(np.float32)

    # 합치기
    feats = np.concatenate([global_feats, per_qubit_feats], axis=0)

    # 에너지 항 붙이기(선택)
    if energy_terms is not None:
        feats = np.concatenate([feats, np.asarray(energy_terms, dtype=np.float32)], axis=0)

    return torch.tensor(feats, dtype=torch.float32)
