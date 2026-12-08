from dataclasses import dataclass
from pathlib import Path
import numpy as np  
from PIL import Image

@dataclass
class Case:
    name: str
    group: str
    image: np.ndarray
    purpose: str


def pixel_art(rows, palette):
    return np.array([[palette[c] for c in row] for row in rows], dtype=float)


def photo(name, shape):
    # Bundled copies of scikit-image sample photos; no network needed.
    path = Path(__file__).parent / 'assets' / f'{name}.png'
    with Image.open(path) as im:
        return np.asarray(
            im.convert('L').resize((shape[1], shape[0]), Image.Resampling.LANCZOS), dtype=float
        )


def make_cases(include_large=False):
    cases = []
    def add(name, group, image, purpose):
        cases.append(Case(name, group, np.asarray(image, dtype=float), purpose))

    y, x = np.indices((4, 4))
    add('black', '4x4', np.zeros((4, 4)), 'Zero norm: encoding edge case')
    add('constant', '4x4', np.full((4, 4), 160), 'DC component only')
    add('impulse', '4x4', 255 * ((y == 1) & (x == 2)), 'Flat magnitude, nontrivial phase')
    add('vertical_stripes', '4x4', 255 * (x % 2), 'Horizontal frequency axis')
    add('horizontal_stripes', '4x4', 255 * (y % 2), 'Vertical frequency axis')

    y, x = np.indices((8, 8))
    add('gradient', '8x8', 255 * (2*x + y) / 21, 'Directional gradient and low frequencies')
    add('checkerboard', '8x8', 255 * ((x+y) % 2), 'High frequencies along both axes')
    shapes = np.zeros((8, 8))
    shapes[1:4, 1:4] = 90
    shapes[4:7, 4:7] = 230
    shapes[2:6, 5] = 150
    add('multilevel_shapes', '8x8', shapes, 'Asymmetry and multiple intensities')
    alien = pixel_art([
        '..#..#..', '...##...', '..####..', '.#.##.#.',
        '########', '#.####.#', '#.#..#.#', '..#..#..',
    ], {'.': 0, '#': 230})
    add('pixel_alien', '8x8', alien, 'Pixel-art silhouette, symmetry and edges')

    y, x = np.indices((8, 16))
    add('rectangular_bars', 'rectangular', 40 + 180 * ((x//2) % 2) + 35 * (y >= 4), 'Different coordinate register sizes')
    y, x = np.indices((5, 9))
    add('rectangular_padding', 'rectangular', 15 + 13*x + 20*y, 'Padding 5x9 -> 8x16 on both axes')

    y, x = np.indices((32, 32))
    add('square', '32x32', 220 * ((x >= 8) & (x < 24) & (y >= 8) & (y < 24)), 'Axis-aligned edges and sinc-like spectrum')
    add('disk', '32x32', 220 * ((x-15.5)**2 + (y-15.5)**2 <= 9**2), 'Approximately radial spectrum')
    add('camera_photo', '32x32', photo('camera', (32, 32)), 'Real grayscale scene with edges and textures')

    add('coins_photo', '64x64', photo('coins', (64, 64)), 'Real objects, repeated circular contours')
    if include_large:
        add('astronaut_photo', '128x128', photo('astronaut', (128, 128)), 'Optional higher-dimensional grayscale scene')
    return cases
