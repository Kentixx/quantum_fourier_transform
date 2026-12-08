import numpy as np
from qiskit.quantum_info import Statevector

# Returns quantum state vector and image norm to store
def amplitude_encode(image: np.ndarray) -> tuple[Statevector, float]:
    image = image.astype(np.float64).flatten()
    image_norm = np.linalg.norm(image)

    quantum_state = None
    if image_norm == 0:
        raise ValueError("Image is a zero vector")

    normalized = image / image_norm
    quantum_state = Statevector(normalized)

    return (quantum_state, image_norm)

# test_image = np.array([
#     [1, 6, 0, 7], 
#     [3, 6, 7, 1], 
#     [8, 0, 1, 1], 
#     [1, 3, 2, 2]
# ])

# state, norm = amplitude_encode(test_image)
# print(f"Test image state: {state.data}")
# print(f"Qubits: {state.num_qubits}")