import numpy as np
import math

def pad_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape
    nearest_powers_two = [
        2 ** math.ceil(math.log2(height)),
        2 ** math.ceil(math.log2(width))
    ]

    padded = np.pad(
        image,
        pad_width=((0, nearest_powers_two[0]), (0, nearest_powers_two[1]))
    )
    return padded