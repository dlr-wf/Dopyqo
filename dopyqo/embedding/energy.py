from __future__ import annotations

import numpy as np

from dopyqo.embedding.hartree import hartree_potential_and_energy
from dopyqo.embedding.xc import xc_potential


def dft_total_energy(
    rho_r: np.ndarray,
    kin_diag: np.ndarray,
    ext_diag: np.ndarray,
    occupations: np.ndarray,
    lattice_vectors_reciprocal: np.ndarray,
    cell_volume: float,
    xc_id: str,
    ewald_energy: float,
) -> float:
    r"""Compute total DFT energy :math:`E_{\mathrm{DFT}}[\rho] = E_{\mathrm{kin}} + E_{\mathrm{ext}} + E_{\mathrm{Hartree}} + E_{\mathrm{XC}} + E_{\mathrm{Ewald}}`.

    Args:
        rho_r (np.ndarray): Real-space density on the FFT grid, shape ``(nx, ny, nz)``.
        kin_diag (np.ndarray): Per-orbital kinetic expectation values :math:`\langle \psi_i | \hat T | \psi_i \rangle`, shape ``(nbands,)``.
        ext_diag (np.ndarray): Per-orbital pseudopotential expectation values :math:`\langle \psi_i | \hat V_{\mathrm{PP}} | \psi_i \rangle`,
            shape ``(nbands,)``.
        occupations (np.ndarray): Per-spin occupations in [0, 1], shape ``(nbands,)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape ``(3, 3)``.
        cell_volume (float): Cell volume of the computationen real space cell.
        xc_id (str): libxc functional.
        ewald_energy (float): Nuclear repulsion Ewald energy in Hartree.

    Raises:
        ValueError: If shape of kin_diag or ext_diag do not match shape of occupations.

    Returns:
        float: Total energy
    """

    if kin_diag.shape != occupations.shape:
        raise ValueError(f"kin_diag shape {kin_diag.shape} does not match occupations shape {occupations.shape}.")
    if ext_diag.shape != occupations.shape:
        raise ValueError(f"ext_diag shape {ext_diag.shape} does not match occupations shape {occupations.shape}.")

    t_s = 2.0 * float(np.sum(occupations * kin_diag.real))
    e_ext = 2.0 * float(np.sum(occupations * ext_diag.real))
    _v_h, e_h = hartree_potential_and_energy(rho_r, lattice_vectors_reciprocal, cell_volume)
    _v_xc, _eps_xc, e_xc = xc_potential(rho_r, lattice_vectors_reciprocal, cell_volume, xc_id)
    return t_s + e_ext + e_h + e_xc + float(ewald_energy)
