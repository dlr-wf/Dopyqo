from __future__ import annotations

import logging
from math import prod

import numpy as np


def get_c_ip_array(
    c_ip: np.ndarray,
    mill: np.ndarray,
    fft_grid: np.ndarray,
) -> np.ndarray:
    """Place plane-wave coefficients onto a centered 3D FFT grid.

    Miller index ``(x, y, z)`` lands at indices ``(x + nx//2, y + ny//2, z + nz//2)``
    so that ``G = 0`` is at the center of the grid.

    Args:
        c_ip: shape ``(#bands, #waves)``.
        mill: Miller indices, shape ``(#waves, 3)``.
        fft_grid: Edge lengths of the use FFT grid, shape ``(3,)``.

    Returns:
        Array of shape ``(nbands, nx, ny, nz)``.
    """
    nbands = c_ip.shape[0]
    nx, ny, nz = fft_grid
    c_ip_array = np.zeros((nbands, nx, ny, nz), dtype=c_ip.dtype)

    for idx, mill_idx in enumerate(mill):
        x, y, z = mill_idx
        i, j, k = (
            x + nx // 2,
            y + ny // 2,
            z + nz // 2,
        )
        c_ip_array[:, i, j, k] = c_ip[:, idx]
    return c_ip_array


def density_from_orbitals(
    c_ip: np.ndarray,
    occupations: np.ndarray,
    mill: np.ndarray,
    fft_grid: np.ndarray,
    cell_volume: float,
) -> np.ndarray:
    r"""Build :math:`\rho(r)` on the FFT grid from plane-wave coefficients.

    .. math::

        \rho(r) = \sum_i 2 f_i \, |\psi_i(r)|^2,

    with
    .. math::

        \psi_i(r) = \text{ifftn}(\text{ifftshift}(c_i)) \cdot \frac{N_\text{grid}}{\sqrt{V}}.

    Args:
        c_ip (np.ndarray): Array of coefficients describing the Kohn-Sham orbitals in the plane wave basis, shape (#bands, #waves)
        occupations (np.ndarray): Occupations of the Kohn-Sham orbitals, shape ``(nbands,)``.
        mill (np.ndarray): Array of Miller indices, shape ``(nwaves, 3)``.
        fft_grid (np.ndarray): Edge lengths of the used FFT grid, shape ``(3,)``.
        cell_volume (float): Cell volume in bohr^3.

    Returns:
        Real-valued density on the FFT grid, shape ``(nx, ny, nz)``,
        normalized so that ``np.sum(rho) * cell_volume / rho.size`` equals :math:`\sum_i 2 occupations_i`
    """
    if c_ip.ndim != 2:
        raise ValueError(f"c_ip must have shape (nbands, nwaves) but got shape {c_ip.shape}.")
    if occupations.shape != (c_ip.shape[0],):
        raise ValueError(f"occupations shape {occupations.shape} does not match c_ip nbands {c_ip.shape[0]}.")

    n_grid = int(prod(fft_grid))
    norm = (n_grid * n_grid) / cell_volume

    c_ip_array = get_c_ip_array(c_ip, mill, fft_grid)
    rho = np.zeros(tuple(fft_grid), dtype=np.float64)
    for i in range(c_ip.shape[0]):
        if occupations[i] <= 0.0:
            continue
        psi_r = np.fft.ifftn(np.fft.ifftshift(c_ip_array[i]))
        rho += 2.0 * float(occupations[i]) * (psi_r.real**2 + psi_r.imag**2)

    rho *= norm

    n_electrons_from_rho = float(rho.sum()) * cell_volume / n_grid
    n_electrons_expected = 2.0 * float(np.sum(occupations))
    if not np.isclose(n_electrons_from_rho, n_electrons_expected, rtol=1e-6, atol=1e-6):
        logging.warning(
            "density_from_orbitals: integrated density %.6f does not match expected %.6f (diff %.2e). Likely normalization or grid mismatch.",
            n_electrons_from_rho,
            n_electrons_expected,
            n_electrons_from_rho - n_electrons_expected,
        )

    return rho
