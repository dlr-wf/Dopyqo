from __future__ import annotations

import numpy as np


def make_p_norm_array_unshifted(fft_grid: np.ndarray, lattice_vectors_reciprocal: np.ndarray) -> np.ndarray:
    r""":math:`|G|^2` on every FFT grid point in numpy's unshifted layout.

    :math:`G(i,j,k) = k_x b_1 + k_y b_2 + k_z b_3` with
    :math:`(k_x, k_y, k_z) = (fftfreq(nx)[i]*nx, fftfreq(ny)[j]*ny, fftfreq(nz)[k]*nz)`.
    where nx,ny,nz is the shape of ``fft_grid``.

    Args:
        fft_grid: Edge lengths of the FFT grid (nx, ny, nz), shape ``(3,)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape (3, 3)

    Returns:
        |G|^2 array of shape ``(nx, ny, nz)``.
    """
    nx, ny, nz = fft_grid
    fx = np.fft.fftfreq(nx) * nx
    fy = np.fft.fftfreq(ny) * ny
    fz = np.fft.fftfreq(nz) * nz
    Fx, Fy, Fz = np.meshgrid(fx, fy, fz, indexing="ij")
    G = (
        Fx[..., None] * lattice_vectors_reciprocal[0][None, None, None, :]
        + Fy[..., None] * lattice_vectors_reciprocal[1][None, None, None, :]
        + Fz[..., None] * lattice_vectors_reciprocal[2][None, None, None, :]
    )
    return np.sum(G * G, axis=-1)


def hartree_potential(rho_r: np.ndarray, lattice_vectors_reciprocal: np.ndarray) -> np.ndarray:
    r"""Compute Hartree potential :math:`v_H(r)` on the FFT grid.

    .. math::

        v_H(r) = ifft(\frac{4\pi}{|G|^2} n(G))

    Args:
        rho_r (np.ndarray): real-space density on the FFT grid, shape ``(nx, ny, nz)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape ``(3, 3)``.

    Returns:
        Hartree potential :math:`v_H(r)`, shape ``(nx, ny, nz)``.
    """
    fft_grid = np.array(rho_r.shape)
    g2 = make_p_norm_array_unshifted(fft_grid, lattice_vectors_reciprocal)

    rho_g = np.fft.fftn(rho_r)

    one_over_g_squared = np.zeros_like(g2)
    # G=0 component is set to 0 because of neutralizing background.
    nonzero = g2 > 1e-12
    one_over_g_squared[nonzero] = 1.0 / g2[nonzero]  # 1/|G|^2

    v_h = 4.0 * np.pi * np.real(np.fft.ifftn(rho_g * one_over_g_squared))
    return v_h


def hartree_energy(rho_r: np.ndarray, lattice_vectors_reciprocal: np.ndarray, cell_volume: float) -> float:
    r"""Calculated Harteer energy :math:`E_H[\rho] = \frac{1}{2} \int \rho(r) v_H(r) dr`.

    Args:
        rho_r (np.ndarray): real-space density on the FFT grid, shape ``(nx, ny, nz)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape ``(3, 3)``.
        cell_volume (float): Cell volume of the computationen real space cell.

    Returns:
        float: Hartree energy
    """
    v_h = hartree_potential(rho_r, lattice_vectors_reciprocal)
    n_grid = rho_r.size
    volume_normed = cell_volume / n_grid
    return 0.5 * volume_normed * float(np.sum(rho_r * v_h))


def hartree_potential_and_energy(rho_r: np.ndarray, lattice_vectors_reciprocal: np.ndarray, cell_volume: float) -> tuple[np.ndarray, float]:
    """Calculate Hartree potential and energy together.
    See hartree_potential and hartree_eneryg for calculating the individual objects.

    Args:
        rho_r (np.ndarray): real-space density on the FFT grid, shape ``(nx, ny, nz)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape ``(3, 3)``.
        cell_volume (float): Cell volume of the computationen real space cell.

    Returns:
        tuple[np.ndarray, float]: Hartee potential and Hartree energy: (v_H, E_H)
    """
    fft_grid = np.array(rho_r.shape)
    g2 = make_p_norm_array_unshifted(fft_grid, lattice_vectors_reciprocal)
    rho_g = np.fft.fftn(rho_r)
    inv_g2 = np.zeros_like(g2)
    nonzero = g2 > 1e-12
    inv_g2[nonzero] = 1.0 / g2[nonzero]

    v_h = 4.0 * np.pi * np.real(np.fft.ifftn(rho_g * inv_g2))

    n_grid = rho_r.size
    dvol = cell_volume / n_grid
    e_h = 0.5 * dvol * float(np.sum(rho_r * v_h))
    return v_h, e_h
