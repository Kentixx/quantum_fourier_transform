import numpy as np
from qiskit.quantum_info import Statevector
from amplitude_encode import amplitude_encode
from image_padding import pad_image

def amplitude_decode(
        state: Statevector,
        original_shape: tuple[int, int],
        padded_shape: tuple[int, int],
        image_norm: float
) -> np.ndarray:
    decoded = state.data.reshape(padded_shape).copy()
    decoded *= image_norm

    decoded = decoded[:original_shape[0], :original_shape[1]]
    return decoded