from __future__ import annotations

"""Semantic interface-energy residual builder for paper_v1.

This module consumes the unique InterfaceFacePackage and translates its already
constructed interface energy quantities into a residual package. It must not
recompute interface heat fluxes, total energy fluxes, diffusive fluxes,
equilibrium states, or any material properties.

Forbidden here:
- recomputing q_l_s / q_g_s
- recomputing E_l_s / E_g_s
- calling physics.energy_flux again
- calling properties.equilibrium again
- adding any second mpp-related equation
- assembling directly into a global residual vector
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from physics.interface_face import InterfaceFacePackage


class InterfaceEnergyError(ValueError):
    """Raised when interface-energy residual inputs are inconsistent."""


@dataclass(frozen=True)
class InterfaceEnergyResidualPackage:
    energy_residual: float

    q_l_s: float
    q_g_s: float
    E_l_s: float
    E_g_s: float

    q_l_cond: float
    q_g_cond: float
    q_l_species_diff: float
    q_g_species_diff: float

    diagnostics: dict[str, Any]


def _validate_finite_scalar(name: str, value: float) -> float:
    scalar = float(value)
    if not np.isfinite(scalar):
        raise InterfaceEnergyError(f"{name} must be finite")
    return scalar


def _validate_interface_energy_inputs(iface_pkg: InterfaceFacePackage) -> None:
    _validate_finite_scalar("iface_pkg.E_l_s", iface_pkg.E_l_s)
    _validate_finite_scalar("iface_pkg.E_g_s", iface_pkg.E_g_s)
    _validate_finite_scalar("iface_pkg.q_l_s", iface_pkg.q_l_s)
    _validate_finite_scalar("iface_pkg.q_g_s", iface_pkg.q_g_s)
    _validate_finite_scalar("iface_pkg.h_s_l", iface_pkg.h_s_l)
    _validate_finite_scalar("iface_pkg.h_s_g", iface_pkg.h_s_g)
    _validate_finite_scalar("iface_pkg.mpp", iface_pkg.mpp)
    _validate_finite_scalar("iface_pkg.q_l_cond", iface_pkg.q_l_cond)
    _validate_finite_scalar("iface_pkg.q_g_cond", iface_pkg.q_g_cond)
    _validate_finite_scalar("iface_pkg.q_l_species_diff", iface_pkg.q_l_species_diff)
    _validate_finite_scalar("iface_pkg.q_g_species_diff", iface_pkg.q_g_species_diff)


def _build_energy_residual(iface_pkg: InterfaceFacePackage) -> float:
    return float(iface_pkg.E_g_s - iface_pkg.E_l_s)


def _build_energy_diagnostics(
    iface_pkg: InterfaceFacePackage,
    energy_residual: float,
) -> dict[str, Any]:
    return {
        "energy_residual": float(energy_residual),
        "q_l_s": float(iface_pkg.q_l_s),
        "q_g_s": float(iface_pkg.q_g_s),
        "E_l_s": float(iface_pkg.E_l_s),
        "E_g_s": float(iface_pkg.E_g_s),
        "h_s_l": float(iface_pkg.h_s_l),
        "h_s_g": float(iface_pkg.h_s_g),
        "mpp": float(iface_pkg.mpp),
        "q_l_cond": float(iface_pkg.q_l_cond),
        "q_g_cond": float(iface_pkg.q_g_cond),
        "q_l_species_diff": float(iface_pkg.q_l_species_diff),
        "q_g_species_diff": float(iface_pkg.q_g_species_diff),
        "q_jump": float(iface_pkg.q_g_s - iface_pkg.q_l_s),
        "energy_jump": float(iface_pkg.E_g_s - iface_pkg.E_l_s),
    }


def _validate_interface_energy_result(
    result: InterfaceEnergyResidualPackage,
    iface_pkg: InterfaceFacePackage,
) -> None:
    energy_residual = _validate_finite_scalar("result.energy_residual", result.energy_residual)
    q_l_s = _validate_finite_scalar("result.q_l_s", result.q_l_s)
    q_g_s = _validate_finite_scalar("result.q_g_s", result.q_g_s)
    E_l_s = _validate_finite_scalar("result.E_l_s", result.E_l_s)
    E_g_s = _validate_finite_scalar("result.E_g_s", result.E_g_s)
    q_l_cond = _validate_finite_scalar("result.q_l_cond", result.q_l_cond)
    q_g_cond = _validate_finite_scalar("result.q_g_cond", result.q_g_cond)
    q_l_species_diff = _validate_finite_scalar("result.q_l_species_diff", result.q_l_species_diff)
    q_g_species_diff = _validate_finite_scalar("result.q_g_species_diff", result.q_g_species_diff)

    if not np.isclose(q_l_s, q_l_cond + q_l_species_diff, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("q_l_s must equal q_l_cond + q_l_species_diff")
    if not np.isclose(q_g_s, q_g_cond + q_g_species_diff, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("q_g_s must equal q_g_cond + q_g_species_diff")
    if not np.isclose(E_l_s, -iface_pkg.mpp * iface_pkg.h_s_l + q_l_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("E_l_s must equal -mpp * h_s_l + q_l_s")
    if not np.isclose(E_g_s, -iface_pkg.mpp * iface_pkg.h_s_g + q_g_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("E_g_s must equal -mpp * h_s_g + q_g_s")
    if not np.isclose(energy_residual, E_g_s - E_l_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("energy_residual must equal E_g_s - E_l_s")

    if not np.isclose(q_l_s, iface_pkg.q_l_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("result.q_l_s must match iface_pkg.q_l_s")
    if not np.isclose(q_g_s, iface_pkg.q_g_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("result.q_g_s must match iface_pkg.q_g_s")
    if not np.isclose(E_l_s, iface_pkg.E_l_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("result.E_l_s must match iface_pkg.E_l_s")
    if not np.isclose(E_g_s, iface_pkg.E_g_s, rtol=0.0, atol=1.0e-12):
        raise InterfaceEnergyError("result.E_g_s must match iface_pkg.E_g_s")

    diagnostics = dict(result.diagnostics)
    for key in (
        "energy_residual",
        "E_l_s",
        "E_g_s",
        "q_l_s",
        "q_g_s",
        "h_s_l",
        "h_s_g",
        "mpp",
    ):
        if key in diagnostics:
            _validate_finite_scalar(f"diagnostics[{key!r}]", diagnostics[key])
    if "energy_residual" in diagnostics and not np.isclose(
        float(diagnostics["energy_residual"]),
        energy_residual,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise InterfaceEnergyError("diagnostics['energy_residual'] must match result.energy_residual")
    if "q_jump" in diagnostics and not np.isclose(
        float(diagnostics["q_jump"]),
        q_g_s - q_l_s,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise InterfaceEnergyError("diagnostics['q_jump'] must equal q_g_s - q_l_s")
    if "energy_jump" in diagnostics and not np.isclose(
        float(diagnostics["energy_jump"]),
        E_g_s - E_l_s,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise InterfaceEnergyError("diagnostics['energy_jump'] must equal E_g_s - E_l_s")


def build_interface_energy_residual_package(
    iface_pkg: InterfaceFacePackage,
) -> InterfaceEnergyResidualPackage:
    """Translate InterfaceFacePackage energy data into a semantic residual package."""

    _validate_interface_energy_inputs(iface_pkg)
    energy_residual = _build_energy_residual(iface_pkg)
    diagnostics = _build_energy_diagnostics(iface_pkg, energy_residual)

    result = InterfaceEnergyResidualPackage(
        energy_residual=float(energy_residual),
        q_l_s=float(iface_pkg.q_l_s),
        q_g_s=float(iface_pkg.q_g_s),
        E_l_s=float(iface_pkg.E_l_s),
        E_g_s=float(iface_pkg.E_g_s),
        q_l_cond=float(iface_pkg.q_l_cond),
        q_g_cond=float(iface_pkg.q_g_cond),
        q_l_species_diff=float(iface_pkg.q_l_species_diff),
        q_g_species_diff=float(iface_pkg.q_g_species_diff),
        diagnostics=diagnostics,
    )
    _validate_interface_energy_result(result, iface_pkg)
    return result
