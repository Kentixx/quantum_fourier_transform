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

# test_image = np.array([
#     [1, 6, 0, 7], 
#     [3, 6, 7, 1], 
#     [0, 5, 1, 0],
#     [8, 0, 1, 1], 
#     [1, 3, 2, 2],
# ])

# padded_test = pad_image(test_image)
# state, norm = amplitude_encode(padded_test)
# decoded_image = amplitude_decode(state, (5,4), (8,4), norm)
# print(decoded_image)