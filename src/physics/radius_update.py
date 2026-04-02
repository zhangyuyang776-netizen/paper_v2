from __future__ import annotations

"""Outer-level physical interface-speed extraction for paper_v1.

This module is not part of inner residual assembly. It only extracts the
physical interface radial speed from the converged inner interface truth for
use by the outer corrector.

Forbidden here:
- updating a or dot_a_frozen
- applying correctors or under-relaxation
- timestep accept/reject logic
- recomputing u_l_if_abs
- recomputing rho_s_l or mpp
- reviving the old radius_eq.py inner-implicit radius-equation route
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from physics.interface_face import InterfaceFacePackage
from physics.velocity_recovery import VelocityRecoveryPackage


class RadiusUpdateError(ValueError):
    """Raised when radius-update inputs are inconsistent."""


@dataclass(frozen=True)
class RadiusUpdatePackage:
    dot_a_phys: float
    dot_a_frozen: float
    eps_dot_a: float

    u_l_if_abs: float
    mpp: float
    rho_s_l: float

    diagnostics: dict[str, Any]


def _validate_finite_scalar(name: str, value: float) -> float:
    scalar = float(value)
    if not np.isfinite(scalar):
        raise RadiusUpdateError(f"{name} must be finite")
    return scalar


def _validate_positive_scalar(name: str, value: float) -> float:
    scalar = _validate_finite_scalar(name, value)
    if scalar <= 0.0:
        raise RadiusUpdateError(f"{name} must be > 0")
    return scalar


def _compute_dot_a_phys(
    u_l_if_abs: float,
    mpp: float,
    rho_s_l: float,
) -> float:
    return float(u_l_if_abs + mpp / rho_s_l)


def _compute_outer_velocity_mismatch(
    dot_a_phys: float,
    dot_a_frozen: float,
    eps_dot_a_floor: float,
) -> float:
    denom = max(abs(dot_a_phys), float(eps_dot_a_floor))
    return float(abs(dot_a_phys - dot_a_frozen) / denom)


def _validate_radius_update_inputs(
    *,
    u_l_if_abs: float,
    mpp: float,
    rho_s_l: float,
    dot_a_frozen: float,
    eps_dot_a_floor: float,
) -> None:
    _validate_finite_scalar("u_l_if_abs", u_l_if_abs)
    _validate_finite_scalar("mpp", mpp)
    _validate_positive_scalar("rho_s_l", rho_s_l)
    _validate_finite_scalar("dot_a_frozen", dot_a_frozen)
    _validate_positive_scalar("eps_dot_a_floor", eps_dot_a_floor)


def _build_radius_update_diagnostics(
    *,
    dot_a_phys: float,
    dot_a_frozen: float,
    eps_dot_a: float,
    u_l_if_abs: float,
    mpp: float,
    rho_s_l: float,
) -> dict[str, Any]:
    evap_term = float(mpp / rho_s_l)
    return {
        "dot_a_phys": float(dot_a_phys),
        "dot_a_frozen": float(dot_a_frozen),
        "eps_dot_a": float(eps_dot_a),
        "u_l_if_abs": float(u_l_if_abs),
        "kinematic_term": float(u_l_if_abs),
        "mpp": float(mpp),
        "rho_s_l": float(rho_s_l),
        "mpp_over_rho_s_l": evap_term,
        "evap_term": evap_term,
    }


def _validate_radius_update_result(
    result: RadiusUpdatePackage,
    *,
    u_l_if_abs: float,
    mpp: float,
    rho_s_l: float,
    dot_a_frozen: float,
    eps_dot_a_floor: float,
) -> None:
    _validate_radius_update_inputs(
        u_l_if_abs=u_l_if_abs,
        mpp=mpp,
        rho_s_l=rho_s_l,
        dot_a_frozen=dot_a_frozen,
        eps_dot_a_floor=eps_dot_a_floor,
    )
    _validate_finite_scalar("result.dot_a_phys", result.dot_a_phys)
    _validate_finite_scalar("result.dot_a_frozen", result.dot_a_frozen)
    _validate_finite_scalar("result.eps_dot_a", result.eps_dot_a)
    _validate_finite_scalar("result.u_l_if_abs", result.u_l_if_abs)
    _validate_finite_scalar("result.mpp", result.mpp)
    _validate_positive_scalar("result.rho_s_l", result.rho_s_l)

    expected_dot_a_phys = float(u_l_if_abs + mpp / rho_s_l)
    if not np.isclose(result.dot_a_phys, expected_dot_a_phys, rtol=0.0, atol=1.0e-12):
        raise RadiusUpdateError("dot_a_phys must equal u_l_if_abs + mpp / rho_s_l")
    if not np.isclose(result.dot_a_frozen, dot_a_frozen, rtol=0.0, atol=1.0e-12):
        raise RadiusUpdateError("dot_a_frozen must match iface_pkg.dot_a_frozen")
    if not np.isclose(result.u_l_if_abs, u_l_if_abs, rtol=0.0, atol=1.0e-12):
        raise RadiusUpdateError("u_l_if_abs must match vel_pkg.u_l_if_abs")
    if not np.isclose(result.mpp, mpp, rtol=0.0, atol=1.0e-12):
        raise RadiusUpdateError("mpp must match iface_pkg.mpp")
    if not np.isclose(result.rho_s_l, rho_s_l, rtol=0.0, atol=1.0e-12):
        raise RadiusUpdateError("rho_s_l must match iface_pkg.rho_s_l")

    expected_eps_dot_a = _compute_outer_velocity_mismatch(
        expected_dot_a_phys,
        dot_a_frozen,
        eps_dot_a_floor,
    )
    if not np.isclose(result.eps_dot_a, expected_eps_dot_a, rtol=0.0, atol=1.0e-12):
        raise RadiusUpdateError("eps_dot_a must match the outer velocity mismatch definition")

    diagnostics = dict(result.diagnostics)
    for key in (
        "dot_a_phys",
        "dot_a_frozen",
        "eps_dot_a",
        "u_l_if_abs",
        "kinematic_term",
        "mpp",
        "rho_s_l",
        "mpp_over_rho_s_l",
        "evap_term",
    ):
        if key in diagnostics:
            _validate_finite_scalar(f"diagnostics[{key!r}]", diagnostics[key])

    expected_pairs = {
        "dot_a_phys": expected_dot_a_phys,
        "dot_a_frozen": dot_a_frozen,
        "eps_dot_a": expected_eps_dot_a,
        "u_l_if_abs": u_l_if_abs,
        "kinematic_term": u_l_if_abs,
        "mpp": mpp,
        "rho_s_l": rho_s_l,
        "mpp_over_rho_s_l": mpp / rho_s_l,
        "evap_term": mpp / rho_s_l,
    }
    for key, expected in expected_pairs.items():
        if key in diagnostics and not np.isclose(float(diagnostics[key]), float(expected), rtol=0.0, atol=1.0e-12):
            raise RadiusUpdateError(f"diagnostics[{key!r}] must match the radius-update result")


def build_radius_update_package(
    iface_pkg: InterfaceFacePackage,
    vel_pkg: VelocityRecoveryPackage,
    *,
    eps_dot_a_floor: float = 1.0e-12,
) -> RadiusUpdatePackage:
    """Extract dot_a_phys and outer mismatch from converged interface truth."""

    rho_s_l = _validate_positive_scalar("iface_pkg.rho_s_l", iface_pkg.rho_s_l)
    mpp = _validate_finite_scalar("iface_pkg.mpp", iface_pkg.mpp)
    dot_a_frozen = _validate_finite_scalar("iface_pkg.dot_a_frozen", iface_pkg.dot_a_frozen)
    u_l_if_abs = _validate_finite_scalar("vel_pkg.u_l_if_abs", vel_pkg.u_l_if_abs)
    eps_floor = _validate_positive_scalar("eps_dot_a_floor", eps_dot_a_floor)
    _validate_radius_update_inputs(
        u_l_if_abs=u_l_if_abs,
        mpp=mpp,
        rho_s_l=rho_s_l,
        dot_a_frozen=dot_a_frozen,
        eps_dot_a_floor=eps_floor,
    )

    dot_a_phys = _compute_dot_a_phys(u_l_if_abs, mpp, rho_s_l)
    eps_dot_a = _compute_outer_velocity_mismatch(dot_a_phys, dot_a_frozen, eps_floor)
    diagnostics = _build_radius_update_diagnostics(
        dot_a_phys=dot_a_phys,
        dot_a_frozen=dot_a_frozen,
        eps_dot_a=eps_dot_a,
        u_l_if_abs=u_l_if_abs,
        mpp=mpp,
        rho_s_l=rho_s_l,
    )

    result = RadiusUpdatePackage(
        dot_a_phys=float(dot_a_phys),
        dot_a_frozen=float(dot_a_frozen),
        eps_dot_a=float(eps_dot_a),
        u_l_if_abs=float(u_l_if_abs),
        mpp=float(mpp),
        rho_s_l=float(rho_s_l),
        diagnostics=diagnostics,
    )
    _validate_radius_update_result(
        result,
        u_l_if_abs=u_l_if_abs,
        mpp=mpp,
        rho_s_l=rho_s_l,
        dot_a_frozen=dot_a_frozen,
        eps_dot_a_floor=eps_floor,
    )
    return result
