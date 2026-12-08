import numpy as np
import math

def pad_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape
    nearest_powers_two = [
        2 ** math.ceil(math.log2(height)),
        2 ** math.ceil(math.log2(width))
    ]
    pad_height, pad_width = (
        nearest_powers_two[0] - height,
        nearest_powers_two[1] - width
    )
    padded = np.pad(
        image,
        pad_width=((0, pad_height), (0, pad_width))
    )
    return padded