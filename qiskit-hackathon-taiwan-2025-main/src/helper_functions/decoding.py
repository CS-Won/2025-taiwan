# src/helper_functions/decoding.py
from typing import List
from qiskit.circuit import QuantumCircuit
import math

GATE_RX, GATE_RY, GATE_RZ, GATE_H, GATE_CNOT = 0, 1, 2, 3, 4

def _apply_one(qc: QuantumCircuit, gate_id: int, tgt: int, ctrl: int, theta: float):
    if gate_id == GATE_RX:
        qc.rx(theta, tgt)
    elif gate_id == GATE_RY:
        qc.ry(theta, tgt)
    elif gate_id == GATE_RZ:
        qc.rz(theta, tgt)
    elif gate_id == GATE_H:
        qc.h(tgt)
    elif gate_id == GATE_CNOT:
        if ctrl == tgt:
            return  # 무시: 잘못된 쌍
        qc.cx(ctrl, tgt)

def decode_actions_into_circuit(actions: List) -> QuantumCircuit:
    """
    actions 형식(단일 스텝):
      [gate_id(int), target(int), control(int or -1), theta(float)]
    또는 여러 액션의 리스트 [[...], [...], ...] 지원.
    """
    # actions가 1개인지 시퀀스인지 판별
    seq = actions if (len(actions) > 0 and isinstance(actions[0], (list, tuple))) else [actions]

    # 필요한 qubit 수 추정
    mx = 0
    for g, t, c, _ in seq:
        mx = max(mx, t, (c if c is not None and c >= 0 else 0))
    nqubits = mx + 1

    qc = QuantumCircuit(nqubits)
    for g, t, c, th in seq:
        _apply_one(qc, int(g), int(t), int(c) if c is not None else -1, float(th))
    return qc
