"""Run from the root of your coursework project. See README.md."""
import argparse
import csv
import importlib
from pathlib import Path
import sys
from time import perf_counter_ns
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from image_generation import make_cases
from qiskit.quantum_info import Statevector

def load_modules(root):
    # Support either flat modules or the existing helpers directory.
    sys.path.insert(0, str(root))
    sys.path.insert(1, str(root / 'helpers'))
    def get(module, function):
        for name in (module, f'helpers.{module}'):
            try:
                return getattr(importlib.import_module(name), function)
            except ModuleNotFoundError as e:
                if e.name not in (name, 'helpers'):
                    raise
        raise ImportError(f'Cannot locate {module}.{function}')
    return (get('image_padding', 'pad_image'),
            get('amplitude_encode', 'amplitude_encode'),
            get('my_qft2d', 'build_qft2d'),
            get('amplitude_decode', 'amplitude_decode'))


def benchmark(fn, repeats):
    result = fn()
    durations = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn()
        durations.append((perf_counter_ns() - start) / 1e6)
    return result, median(durations)

def max_error(a, b):
    return float(np.max(np.abs(a-b)))

def rmse(a, b):
    return float(np.sqrt(np.mean(np.abs(a-b)**2)))

def spectrum_view(spectrum):
    return np.log1p(np.abs(np.fft.fftshift(spectrum)))

# Demonstration of comparing spectrums

def save_comparison(case, recovered, reference, actual, output):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout='constrained')
    a, b = spectrum_view(reference), spectrum_view(actual)
    limit = max(float(a.max()), float(b.max()), 1e-15)
    panels = [(case.image, 'Original', 'gray', 255),
              (recovered.real, 'QFT → IQFT', 'gray', 255),
              (np.abs(recovered-case.image), 'Absolute reconstruction error', 'magma', None),
              (a, 'NumPy ifft2 (ortho)', 'magma', limit),
              (b, '2D QFT (simulated)', 'magma', limit),
              (np.fft.fftshift(np.abs(actual-reference)), 'Complex spectrum error', 'magma', None)]
    for ax, (arr, title, cmap, vmax) in zip(axes.flat, panels):
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=.72)
    fig.suptitle(f'{case.name}: {case.image.shape[0]} × {case.image.shape[1]}')
    fig.savefig(output / f'{case.group}_{case.name}.png', dpi=160)
    plt.close(fig)


def save_reference_atlas(cases, output):
    """Classical baseline only. Can run without Qiskit."""
    for group in dict.fromkeys(c.group for c in cases):
        subset = [c for c in cases if c.group == group]
        fig, axes = plt.subplots(2, len(subset), figsize=(3*len(subset), 6),
                                 squeeze=False, layout='constrained')
        for j, c in enumerate(subset):
            h, w = c.image.shape
            hp, wp = 1 << (h-1).bit_length(), 1 << (w-1).bit_length()
            padded = np.pad(c.image, ((0,hp-h),(0,wp-w)))
            norm = np.linalg.norm(padded)
            axes[0,j].imshow(c.image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            axes[0,j].set_title(f'{c.name}\n{h}×{w}', fontsize=10)
            if norm:
                s = np.fft.ifft2(padded/norm, norm='ortho')
                axes[1,j].imshow(spectrum_view(s), cmap='magma', vmin=0,
                                 vmax=np.log(2), interpolation='nearest')
                axes[1,j].set_title(f'log(1+|F|), {hp}×{wp}', fontsize=9)
            else:
                axes[1,j].text(.5,.5,'Zero norm\n(no amplitude state)', ha='center', va='center', transform=axes[1,j].transAxes)
            for ax in axes[:,j]:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'{group}: classical reference only — not QFT results')
        fig.savefig(output / f'reference_{group}.png', dpi=150)
        plt.close(fig)


def run_case(case, modules, repeats, output, row):
    pad, encode, build, decode = modules
    image = case.image.copy()
    h, w = image.shape
    hp, wp = 1 << (h-1).bit_length(), 1 << (w-1).bit_length()
    shape = (hp, wp)
    row.update(padded_h=hp, padded_w=wp, qubits=(hp*wp).bit_length()-1)
    padded, row['padding_ms'] = benchmark(lambda: pad(image.copy()), repeats)
    np.testing.assert_array_equal(padded, np.pad(image, ((0,hp-h),(0,wp-w))))
    expected_norm = np.linalg.norm(padded)
    if expected_norm == 0:
        try:
            state, norm = encode(padded.copy())
        except ValueError as exc:
            row.update(status='ZERO_REJECTED', note=str(exc))
            return
        # An alternative explicit convention can represent zero via metadata.
        if norm == 0 and state.is_valid():
            reconstructed = decode(state, image.shape, shape, norm)
            np.testing.assert_allclose(reconstructed, image, atol=1e-9)
            row.update(status='ZERO_METADATA', note='Valid placeholder state with zero scale; no normalized spectrum')
            return
        raise ValueError('Zero image must be rejected or handled with explicit zero-scale metadata')

    (state, norm), row['encode_ms'] = benchmark(lambda: encode(padded.copy()), repeats)
    np.testing.assert_allclose(norm, expected_norm, rtol=1e-12, atol=1e-12)
    assert state.is_valid(), 'Encoder returned an invalid state'
    np.testing.assert_allclose(state.data, padded.ravel()/norm, atol=1e-10, rtol=0)

    before = state.data.copy()
    direct = decode(state, image.shape, shape, norm)
    row['encode_decode_max_error'] = max_error(direct, image)
    row['decode_mutated_state'] = not np.array_equal(before, state.data)

    # Preserve valid original state even if the decoder has a bug.
    state = Statevector(before.copy())

    circuit, row['build_ms'] = benchmark(lambda: build(hp, wp), repeats)
    row['circuit_size'] = circuit.size()
    row['circuit_depth'] = circuit.depth()
    qstate, row['qft_sim_ms'] = benchmark(lambda: state.evolve(circuit), repeats)
    actual = qstate.data.reshape(shape).copy()
    normalized = padded/norm
    reference, row['ifft2_ms'] = benchmark(lambda: np.fft.ifft2(normalized, norm='ortho'), repeats)
    fft, row['fft2_ms'] = benchmark(lambda: np.fft.fft2(normalized, norm='ortho'), repeats)
    row['spectrum_max_error'] = max_error(actual, reference)
    row['spectrum_rmse'] = rmse(actual, reference)
    row['spectrum_magnitude_max_error'] = max_error(np.abs(actual), np.abs(reference))
    row['fft_conjugate_max_error'] = max_error(actual, fft.conj())  # real-valued input
    row['spectrum_norm_error'] = abs(float(np.linalg.norm(actual))-1)

    inverse = circuit.inverse()
    restored, row['iqft_sim_ms'] = benchmark(lambda: qstate.evolve(inverse), repeats)
    row['roundtrip_state_max_error'] = max_error(restored.data, before)
    # Fresh state per call, so a defective in-place decoder cannot corrupt repeats.
    restored_data = restored.data.copy()
    recovered, row['decode_ms_with_copy'] = benchmark(
        lambda: decode(Statevector(restored_data.copy()), image.shape, shape, norm), repeats)
    row['reconstruction_max_error'] = max_error(recovered, image)
    row['reconstruction_rmse'] = rmse(recovered, image)
    row['imaginary_max'] = float(np.max(np.abs(recovered.imag)))
    row['spectrum_pass'] = row['spectrum_max_error'] <= 1e-10
    row['reconstruction_pass'] = row['reconstruction_max_error'] <= 1e-8
    row['status'] = 'PASS' if (row['spectrum_pass'] and row['reconstruction_pass']
                              and row['encode_decode_max_error'] <= 1e-8
                              and not row['decode_mutated_state']) else 'FAIL'
    save_comparison(case, recovered, reference, actual, output)
    np.savez_compressed(output / f'{case.group}_{case.name}.npz', original=image,
                        padded=padded, reconstructed=recovered, qft=actual, reference=reference)


def write_csv(rows, output):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output/'metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def save_timing(rows, output):
    rows = [r for r in rows if 'qft_sim_ms' in r and 'ifft2_ms' in r]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(max(8, len(rows)*.8), 5), layout='constrained')
    x = np.arange(len(rows))
    ax.bar(x-.2, [r['ifft2_ms'] for r in rows], .4, label='NumPy ifft2')
    ax.bar(x+.2, [r['qft_sim_ms'] for r in rows], .4, label='QFT Statevector simulation')
    ax.set_yscale('log'); ax.set_ylabel('Median time, ms (log scale)')
    ax.set_xticks(x, [f"{r['name']}\n{r['padded_h']}×{r['padded_w']}" for r in rows], rotation=60, ha='right')
    ax.legend(); ax.set_title('Transform only; not quantum hardware speedup')
    fig.savefig(output/'timings.png', dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('experiment_results'))
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--include-large', action='store_true')
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--group', choices=['4x4','8x8','rectangular','32x32','64x64','128x128'])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    cases = make_cases(args.include_large or args.group == '128x128')
    if args.group:
        cases = [c for c in cases if c.group == args.group]
    save_reference_atlas(cases, args.output)
    if args.reference_only:
        return
    modules = load_modules(args.project_root.resolve())
    import platform
    import qiskit
    (args.output/'environment.txt').write_text(
        f'Python {sys.version}\nPlatform {platform.platform()}\nNumPy {np.__version__}\n'
        f'Qiskit {qiskit.__version__}\nRepeats {args.repeats}\n', encoding='utf-8')
    rows = []
    for case in cases:
        row = dict(name=case.name, group=case.group, original_h=case.image.shape[0],
                   original_w=case.image.shape[1], purpose=case.purpose)
        try:
            run_case(case, modules, args.repeats, args.output, row)
        except Exception as exc:
            row.update(status='ERROR', note=f'{type(exc).__name__}: {exc}')
        rows.append(row)
        print(f"{case.name:24} {row['status']:14} {row.get('note','')}")
        write_csv(rows, args.output)
    save_timing(rows, args.output)
    if any(r['status'] in ('FAIL','ERROR') for r in rows):
        sys.exit(1)


if __name__ == '__main__':
    main()
