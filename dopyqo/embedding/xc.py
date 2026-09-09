from __future__ import annotations

import logging

import numpy as np
from pyscf.dft import libxc

QE_XC_TO_LIBXC: dict[str, str] = {
    # LDA XCs
    "LDA": "LDA,VWN",
    "PZ": "LDA,PZ",
    "PW-LDA": "LDA,PW",
    "VWN": "LDA,VWN",
    # GGA XCs
    "PBE": "PBE",
    "PBESOL": "PBESOL",
    "BLYP": "BLYP",
    "BP": "B88,P86",
    "PW91": "PW91",
    "REVPBE": "REVPBE",
    "RPBE": "RPBE",
    # Unsupported Hybrids
    # "PBE0": "PBE0",
    # "B3LYP": "B3LYP",
}


def get_libxc_id(qe_functional: str, override: str | None = None) -> str:
    """Resolve the libxc identifier for the XC functional used by QE.

    Args:
        qe_functional (str): The QE XC. Either one word, e.g. ``"PBE"`` or a four-word string, e.g. ``"SLA PW PBX PBC"``.
                             See :attr:`dopyqo.wfc.Wfc.xc_functional`.
        override (str): If given, use this XC unless it is an unsupported hybrid XC.

    Returns:
        str: XC-string for :func:`pyscf.dft.libxc.eval_xc`.

    Raises:
        NotImplementedError: If the functional resolves to a hybrid.
        ValueError: If the keyword is unknown and cannot be inferred.
    """
    if override is not None:
        if libxc.is_hybrid_xc(override):
            raise NotImplementedError(f"Hybrid functional {override=} not supported")
        return override

    qe_functional = str(qe_functional).strip().upper()

    # QE encodes its functional in different ways. ``functional`` in the
    # XML is either one word (e.g. ``"PBE"``) or a four words string e.g.
    # ``"sla pw pbx pbc"`` in format (LDA exchange, LDA correlation, GGA exchange, GGA correlation).
    # We handle the one-word form here and the four-word-strings later
    if qe_functional in QE_XC_TO_LIBXC:
        xc_id = QE_XC_TO_LIBXC[qe_functional]
        if libxc.is_hybrid_xc(xc_id):
            raise NotImplementedError(f"Hybrid functional {xc_id} not supported")
        return xc_id

    # Handling four-word-strings
    four_word_string = qe_functional.split()
    if len(four_word_string) == 4:
        word_set = set(four_word_string)
        # setA <= setB is true if every element in setA is also in setB
        if {"PBX", "PBC"} <= word_set:
            return "PBE"
        if {"B88", "LYP"} <= word_set or {"BLYP"} <= word_set:
            return "BLYP"
        if word_set == {"SLA", "PW", "NOGX", "NOGC"}:
            return "LDA,PW"
        if word_set == {"SLA", "PZ", "NOGX", "NOGC"}:
            return "LDA,PZ"

    raise ValueError(
        f"QE functional keyword {qe_functional} is not in the libxc mapping "
        f"and could not be inferred. Pass xc_functional explicitly in "
        f"DopyqoConfig (e.g. 'PBE', 'LDA,VWN')."
    )


def make_p_array_shifted(fft_grid: np.ndarray, lattice_vectors_reciprocal: np.ndarray) -> np.ndarray:
    """G-vectors at every FFT grid point, centered (G=0 at the center of the grid).

    Index ``(i, j, k)`` corresponds to G = (i - nx//2) b1 + (j - ny//2) b2 + (k - nz//2) b3.

    Args:
        fft_grid (np.ndarray): Edge lengths of the FFT grid (nx, ny, nz), shape ``(3,)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape (3, 3)

    Returns:
        np.ndarray: G-vectors on the FFT grid. Shape ``(nx, ny, nz, 3)``.
    """
    nx, ny, nz = fft_grid
    ix = np.arange(nx) - nx // 2
    iy = np.arange(ny) - ny // 2
    iz = np.arange(nz) - nz // 2
    Ix, Iy, Iz = np.meshgrid(ix, iy, iz, indexing="ij")
    G = (
        Ix[..., None] * lattice_vectors_reciprocal[0][None, None, None, :]
        + Iy[..., None] * lattice_vectors_reciprocal[1][None, None, None, :]
        + Iz[..., None] * lattice_vectors_reciprocal[2][None, None, None, :]
    )
    return G


def density_gradient(rho_r: np.ndarray, lattice_vectors_reciprocal: np.ndarray) -> np.ndarray:
    r"""Compute derivative of density :math:`\nabla \rho(r)` on real-space grid.

    For a periodic, real-valued density on a uniform grid,
    :math:`(\nabla \rho)(r) = \mathcal{F}^{-1}\{\, i G \cdot \mathcal{F}\{\rho\}\,\}`.

    where \mathcal{F} and \mathcal{F}^{-1} is the FFT and iFFT, respectively.

    Args:
        rho_r (np.ndarray): Real-space density, shape ``(nx, ny, nz)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape (3, 3)

    Returns:
        Derivative of density as ``np.ndarray`` with shape ``(3, nx, ny, nz)``:
    """
    fft_grid = np.array(rho_r.shape)
    # Forward FFT, shift to put G=0 in the middle of the grid.
    rho_g_centered = np.fft.fftshift(np.fft.fftn(rho_r))
    G = make_p_array_shifted(fft_grid, lattice_vectors_reciprocal)  # (nx, ny, nz, 3)

    grad = np.empty((3, *fft_grid), dtype=np.float64)
    for axis in range(3):
        deriv_g = 1j * G[..., axis] * rho_g_centered
        grad[axis] = np.real(np.fft.ifftn(np.fft.ifftshift(deriv_g)))
    return grad


def field_gradient(field_r: np.ndarray, lattice_vectors_reciprocal: np.ndarray) -> np.ndarray:
    r"""Compute derivative of field ``field_r``, :math:`\nabla \cdot F(r)` on real-space grid.

    Args:
        field_r (np.ndarray): Real vector field, shape ``(3, nx, ny, nz)``.
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape (3, 3)

    Returns:
        Real derivative of field as ``np.ndarray`` of shape ``(nx, ny, nz)``.
    """
    fft_grid = np.array(field_r.shape[1:])
    G = make_p_array_shifted(fft_grid, lattice_vectors_reciprocal)
    div = np.zeros(fft_grid, dtype=np.float64)
    for axis in range(3):
        f_g_centered = np.fft.fftshift(np.fft.fftn(field_r[axis]))
        deriv_g = 1j * G[..., axis] * f_g_centered
        div += np.real(np.fft.ifftn(np.fft.ifftshift(deriv_g)))
    return div


def xc_potential(
    rho_r: np.ndarray,
    lattice_vectors_reciprocal: np.ndarray,
    cell_volume: float,
    xc_id: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    r"""Evaluate XC potential, energy density and integrated energy.

    Args:
        rho_r (np.ndarray): Real-space density on the FFT grid, shape ``(nx, ny, nz)``,
            spin-summed (so :math:`\int \rho \,dr = N_e`).
        lattice_vectors_reciprocal (np.ndarray): 2D array of reciprocal lattice vectors. Each row is one reciprocal lattice vector. Shape (3, 3)
        cell_volume (float): Cell volume in bohr\ :sup:`3`.
        xc_id (str): libxc functional (see :func:`get_libxc_id`).

    Raises:
        ValueError: If rho_r has wrong shape or XC-functional is not supported.
        NotImplementedError: For hybrid and meta-GGA functionals.

    Returns:
        tuple[np.ndarray, np.ndarray, float]: XC potential, energy density, XC energy as tuple ``(v_xc, eps_xc, E_xc)`` where ``v_xc`` and ``eps_xc`` have the
        same shape as ``rho_r`` and ``E_xc`` is a scalar in Hartree.

        ``v_xc(r)`` is the multiplicative XC potential entering the
        one-body Hamiltonian: ``vrho - 2 div(vsigma * grad rho)`` for GGA,
        ``vrho`` for LDA.

        ``eps_xc(r)`` is the energy per particle. The integrated energy
        is ``E_xc = (V/N_grid) * sum(eps_xc * rho)``.
    """
    if rho_r.ndim != 3:
        raise ValueError(f"rho_r must be 3D (nx, ny, nz); got shape {rho_r.shape}.")
    if not np.isrealobj(rho_r):
        rho_r = np.real(rho_r)

    if libxc.is_hybrid_xc(xc_id):
        raise NotImplementedError(f"Hybrid functional {xc_id} not supported")

    n_grid = rho_r.size
    cell_volume_normed = cell_volume / n_grid

    # PySCF expects rho>=0
    rho_clipped = np.clip(rho_r, a_min=0.0, a_max=None)

    xctype = libxc.xc_type(xc_id).upper()
    rho_flat = rho_clipped.reshape(-1)

    if xctype == "LDA":
        rho_input = rho_flat
        exc, vxc, _, _ = libxc.eval_xc(xc_id, rho_input, spin=0, deriv=1)
        vrho = vxc[0]
        v_xc = vrho.reshape(rho_r.shape)
        eps_xc = exc.reshape(rho_r.shape)

    elif xctype == "GGA":
        grad_rho = density_gradient(rho_clipped, lattice_vectors_reciprocal)  # (3, nx, ny, nz)
        # libxc GGA layout: rho is (4, N) = [rho, drho/dx, drho/dy, drho/dz]
        rho_input = np.empty((4, n_grid), dtype=np.float64)
        rho_input[0] = rho_flat
        rho_input[1] = grad_rho[0].reshape(-1)
        rho_input[2] = grad_rho[1].reshape(-1)
        rho_input[3] = grad_rho[2].reshape(-1)
        exc, vxc, _, _ = libxc.eval_xc(xc_id, rho_input, spin=0, deriv=1)
        vrho = vxc[0].reshape(rho_r.shape)
        vsigma = vxc[1].reshape(rho_r.shape)
        # GGA potential: v_xc = vrho - 2 div(vsigma * grad rho)
        # The factor 2 is because sigma = |grad rho|^2 = grad_rho . grad_rho,
        # so dE/dgrad_rho = 2 vsigma * grad_rho.
        flux = 2.0 * vsigma[None, :, :, :] * grad_rho  # (3, nx, ny, nz)
        v_xc = vrho - field_gradient(flux, lattice_vectors_reciprocal)
        eps_xc = exc.reshape(rho_r.shape)

    elif xctype in ("MGGA", "HF"):
        raise NotImplementedError(f"XC type {xctype} (functional {xc_id}) is not yet supported. Only LDA and GGA are supported.")
    else:
        raise ValueError(f"Unknown libxc type {xctype} for functional {xc_id}.")

    e_xc = cell_volume_normed * float(np.sum(eps_xc * rho_clipped))

    logging.debug(
        "evaluate_xc: xc_id=%s xctype=%s sum(rho)*dvol=%.6f E_xc=%.6f Ha",
        xc_id,
        xctype,
        cell_volume_normed * float(np.sum(rho_clipped)),
        e_xc,
    )

    return v_xc, eps_xc, e_xc
