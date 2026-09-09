r"""Sketch of the derivation of the WF-in-DFT embedding potential and energy.

We use the DFT energy functional E_DFT[\rho] = E_kin[\rho] + E_hartree[\rho] + E_xc[\rho] + E_ext[\rho]

We devide the whole density \rho_total into an active-space part \rho_A and an environment part \rho_B

Given DFT energy E_DFT[\rho_A + \rho_B] = E_DFT[\rho_A] - E_DFT[\rho_A] + E_DFT[\rho_A + \rho_B]
we want to change \rho_A into \tilde\rho_A, where \rho_A is the density from DFT and \tilde\rho_A comes from e.g. a many-body solver.

This yields E_DFT[\tilde\rho_A + \rho_B] = E_DFT[\tilde\rho_A] - E_DFT[\rho_A] + E_DFT[\rho_A + \rho_B] + C
where C is the correction term for changing \rho_A to \tilde\rho_A but keeping E_DFT[\rho_A] and E_DFT[\rho_A + \rho_B].

The exact correction term is
C_exact = E_DFT[\tilde\rho_A + \rho_B] - E_DFT[\tilde\rho_A] - ( E_DFT[\rho_A + \rho_B] + E_DFT[\rho_A] )
        = R[\tilde\rho_A] - R[\rho_A]
with R[\rho] = E_DFT[\rho + \rho_B] - E_DFT[\rho]

Writing \tilde\rho_A = \rho_A + \delta\rho_A and using a first-order Taylor approximation of R[\rho] yields
R[\tilde\rho_A] ≈ R[\rho_A] + \int d³r \delta\rho_A(r) \frac{\delta R}{\delta \rho_A}(r)

We now calculate \frac{\delta R}{\delta \rho_A}(r) as
\frac{\delta R}{\delta \rho_A}(r) = v_emb(r) = v_Hxc[\rho_A + \rho_B](r) - v_Hxc[\rho_A](r)

where v_Hxc[\rho] = v_H[\rho] + v_xc[\rho]

Pluging this result into the DFT eneryg functional above we find
E_DFT[\tilde\rho_A + \rho_B] = E_DFT[\tilde\rho_A] - E_DFT[\rho_A] + E_DFT[\rho_A + \rho_B] + \int ( \tilde\rho_A(r) - \rho_A(r) ) v_emb(r) dr

in the code we compute \int \rho_A(r) v_emb(r) dr in :func:`dft_reference_embedding_energy` and absorb \int \tilde\rho_A(r) v_emb(r) dr into the
active-space Hamiltonian (see :func:`wf_in_dft_embedding_potential` and :func:`matrix_element_local_potential`).
"""

from __future__ import annotations

from math import prod

import numpy as np

from dopyqo.embedding.density import get_c_ip_array
from dopyqo.embedding.hartree import hartree_potential
from dopyqo.embedding.xc import xc_potential


def wf_in_dft_embedding_potential(
    rho_total: np.ndarray,
    rho_a: np.ndarray,
    lattice_vectors_reciprocal: np.ndarray,
    cell_volume: float,
    xc_id: str,
) -> np.ndarray:
    r"""Calculate :math:`v_{\mathrm{emb}}(r) = v_{\mathrm{Hxc}}[\rho_{\mathrm{total}}] - v_{\mathrm{Hxc}}[\rho_A]` on the FFT grid.

    Args:
        rho_total (np.ndarray): Reference DFT density of the full system, shape ``(nx, ny, nz)``.
        rho_a (np.ndarray): Reference DFT density of subsystem A, shape ``(nx, ny, nz)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape (3, 3)
        cell_volume (float): Cell volume of the computationen real space cell.
        xc_id (str): libxc functional.

    Raises:
        ValueError: If shape of ``rho_total`` does not match shape of ``rho_a``

    Returns:
        np.ndarray: ``v_{\mathrm{emb}}(r)`` in real-space, shape ``(nx, ny, nz)``.
    """
    if rho_total.shape != rho_a.shape:
        raise ValueError(f"Shapes of rho_total {rho_total.shape} and rho_a {rho_a.shape} must match but don't.")

    v_h_total = hartree_potential(rho_total, lattice_vectors_reciprocal)
    v_h_a = hartree_potential(rho_a, lattice_vectors_reciprocal)
    v_xc_total, _, _ = xc_potential(rho_total, lattice_vectors_reciprocal, cell_volume, xc_id)
    v_xc_a, _, _ = xc_potential(rho_a, lattice_vectors_reciprocal, cell_volume, xc_id)

    # v_emb = v_xc(rho_total) + v_xc[rho_a], with v_xc[rho] = v_h[rho] + v_xc[rho]
    return (v_h_total + v_xc_total) - (v_h_a + v_xc_a)


def matrix_element_local_potential(
    c_ip: np.ndarray,
    v_r: np.ndarray,
    mill: np.ndarray,
    fft_grid: np.ndarray,
) -> np.ndarray:
    r"""Active-basis matrix elements of a local real-space potential.

    Computes :math:`M_{pq} = \int \psi_p^*(r) v(r) \psi_q(r) \, dr`
    for Kohn-Sham orbitals given their plane wave coefficients.

    Args:
        c_ip (np.ndarray): Plane wave coefficients of the Kohn-Sham orbitals \psi_p in the active-space, shape ``(n_active, n_waves)``.
        v_r (np.ndarray): Real-valued potential on the FFT grid, shape ``(nx, ny, nz)``.
        mill (np.ndarray): Miller indices of the PW basis, shape ``(n_waves, 3)``.
        fft_grid (np.ndarray): FFT edge lengths, shape ``(3,)``.

    Raises:
        ValueError: If ``c_ip`` does not have 2D shape or shape of ``v_r`` does not match ``fft_grid``.

    Returns:
        np.ndarray: Calculated matrix of shape ``(n_active, n_active)``.
    """
    if c_ip.ndim != 2:
        raise ValueError(f"c_ip must be 2D; got shape {c_ip.shape}.")
    if v_r.shape != tuple(fft_grid):
        raise ValueError(f"v_r shape {v_r.shape} does not match fft_grid {tuple(fft_grid)}.")

    n_active = c_ip.shape[0]
    n_grid = int(prod(fft_grid))

    grid = get_c_ip_array(c_ip, mill, fft_grid)
    psi_r = np.empty((n_active, *fft_grid), dtype=np.complex128)
    for i in range(n_active):
        psi_r[i] = np.fft.ifftn(np.fft.ifftshift(grid[i]))

    # M_{pq} = N * sum_r psi*_p(r) v(r) psi_q(r)
    # Compute as N * (psi.conj() flat) @ ((v[:,None]*psi flat)) using einsum
    psi_r_flat = psi_r.reshape(n_active, n_grid)
    v_r_flat = v_r.reshape(n_grid)
    # weighted = v * psi for each q
    weighted = psi_r_flat * v_r_flat[None, :]  # v*psi_q with shape (n_active, N)
    M = float(n_grid) * (psi_r_flat.conj() @ weighted.T)
    # Make result hermitian since FFT can introduce asymmetry that destroys hermiticity
    M = 0.5 * (M + M.conj().T)
    return M


def dft_reference_embedding_energy(rho_a: np.ndarray, v_emb: np.ndarray, cell_volume: float) -> float:
    r"""Compute embedding energy of DFT density with respect to the embedding potential: :math:`\int \rho_A^{\mathrm{DFT}}(r) v_{\mathrm{emb}}(r) dr`.

    Args:
        rho_a (np.ndarray): Reference DFT density of subsystem A, shape ``(nx, ny, nz)``.
        v_emb (np.ndarray): ``v_{\mathrm{emb}}(r)`` See :func:`wf_in_dft_embedding_potential` to calculate ``v_{\mathrm{emb}}(r)``.
        cell_volume (float): Cell volume of the computationen real space cell.

    Raises:
        ValueError: If shape of ``rho_a`` does not match shape of ``v_emb``

    Returns:
        float: Calculated energy
    """
    if rho_a.shape != v_emb.shape:
        raise ValueError(f"Shapes of rho_a {rho_a.shape} and v_emb {v_emb.shape} must match but don't.")
    n_grid = rho_a.size
    cell_volume_normed = cell_volume / n_grid
    return cell_volume_normed * float(np.sum(rho_a * v_emb))
