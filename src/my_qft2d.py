import numpy as np
from qiskit import QuantumCircuit
import quantum_fourier_transform.src.my_qft as my_qft, helpers.amplitude_encode

# image shape after padding is transmitted
def my_qft2d(height: int, width: int) -> QuantumCircuit:
    x_size, y_size = int(np.log2(width)), int(np.log2(height))
    qc = QuantumCircuit(x_size + y_size)
    qc.compose(
        my_qft.my_qft(y_size),
        qubits=range(y_size),
        inplace=True
    )
    qc.compose(
        my_qft.my_qft(x_size),
        qubits=range(y_size, y_size + x_size),
        inplace=True
    )
    return qc
