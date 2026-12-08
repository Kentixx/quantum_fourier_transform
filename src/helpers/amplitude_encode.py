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