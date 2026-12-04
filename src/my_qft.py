import numpy as np
from qiskit import QuantumCircuit

def my_qft(n: int) -> QuantumCircuit:
    qft_circuit = QuantumCircuit(n)

    for k in range(n-1, -1, -1):
        qft_circuit.h(k)
        theta = np.pi/2
        for p in range(k-1, -1, -1):
            qft_circuit.cp(theta, 
                           control_qubit=k, 
                           target_qubit=p)
            theta /= 2
    for s in range(n // 2):
        qft_circuit.swap(s, n-1-s)

    return qft_circuit