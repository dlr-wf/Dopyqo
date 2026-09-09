import os

import dopyqo

if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), "qe_files", "Be")

    print("=" * 60)
    print("WF-in-DFT")
    print("=" * 60)
    config_wfindft = dopyqo.DopyqoConfig(
        base_folder=base,
        prefix="Be",
        active_electrons=4,
        active_orbitals=4,
        embedding=dopyqo.Embedding.WF_IN_DFT,
        run_fci=True,
    )
    e_wfindft, _wfc_wfindft, _ham_wfindft, _mats_wfindft = dopyqo.run(config_wfindft)
    print(f"{_wfc_wfindft.occupations_xml=}")
    print(f"{_wfc_wfindft.occupations=}")

    print()
    print("=" * 60)
    print("Frozen-core HF baseline (same active space)")
    print("=" * 60)
    config_frozencore = dopyqo.DopyqoConfig(
        base_folder=base,
        prefix="Be",
        active_electrons=4,
        active_orbitals=4,
        embedding=dopyqo.Embedding.FROZEN_CORE_APPROX,
        run_fci=True,
    )
    e_frozencore, _wfc_frozencore, _ham_frozencore, _mats_frozencore = dopyqo.run(config_frozencore)

    print()
    print("=" * 60)
    print("Comparison")
    print("=" * 60)
    print(f"{'energy':>20s}  {'frozen_core_approx':>16s}  {'wf_in_dft':>16s}  {'Δ (Ha)':>12s}")
    for k in ("dft_energy", "hf_energy", "fci_energy"):
        a = e_frozencore.get(k, 0.0)
        b = e_wfindft.get(k, 0.0)
        print(f"{k:>20s}  {a:>16.6f}  {b:>16.6f}  {(b - a):>+12.3f}")
