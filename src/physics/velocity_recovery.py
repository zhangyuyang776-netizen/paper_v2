from __future__ import annotations

"""Continuity-based face-velocity recovery on the frozen current geometry.

This module is part of the inner residual evaluation chain. It recovers phase
face mass fluxes and velocities from the discrete continuity recurrence using
current trial densities, old-equivalent cell masses on the current geometry,
the interface mass-flux quantity from InterfaceFacePackage, and the frozen
control-face velocity.

Forbidden here:
- Stefan-type empirical bulk velocity reconstruction
- imposing any independent gas far-field u Dirichlet
- using old-geometry raw masses instead of old-equivalent current-geometry mass
- recomputing iface_pkg.G_g_if_abs
- rebuilding v_c internally
- sending u_abs directly to convection without subtracting v_c
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.types import ConservativeContents, Mesh1D, OldStateOnCurrentGeometry, State
from physics.interface_face import InterfaceFacePackage


class VelocityRecoveryError(ValueError):
    """Raised when velocity recovery inputs are inconsistent."""


@dataclass(frozen=True)
class OldMassOnCurrentGeometry:
    mass_cell_liq: np.ndarray
    mass_cell_gas: np.ndarray


@dataclass(frozen=True)
class PhaseVelocityRecovery:
    G_face_abs: np.ndarray
    rho_face: np.ndarray
    area_face: np.ndarray
    vc_face: np.ndarray
    u_face_abs: np.ndarray
    u_face_rel: np.ndarray
    current_mass_cell: np.ndarray
    old_mass_cell: np.ndarray


@dataclass(frozen=True)
class VelocityRecoveryPackage:
    liquid: PhaseVelocityRecovery
    gas: PhaseVelocityRecovery
    u_l_if_abs: float
    u_g_if_abs: float
    G_g_if_abs: float
    diagnostics: dict[str, Any]


def _as_1d_float_array(name: str, value: Any, *, expected_size: int | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise VelocityRecoveryError(f"{name} must be a 1D float array")
    if not np.all(np.isfinite(arr)):
        raise VelocityRecoveryError(f"{name} must contain only finite values")
    if expected_size is not None and arr.shape[0] != expected_size:
        raise VelocityRecoveryError(f"{name} must have length {expected_size}")
    return arr


def _validate_positive_scalar(name: str, value: float) -> float:
    scalar = float(value)
    if not np.isfinite(scalar):
        raise VelocityRecoveryError(f"{name} must be finite")
    if scalar <= 0.0:
        raise VelocityRecoveryError(f"{name} must be > 0")
    return scalar


def _validate_finite_scalar(name: str, value: float) -> float:
    scalar = float(value)
    if not np.isfinite(scalar):
        raise VelocityRecoveryError(f"{name} must be finite")
    return scalar


def _validate_old_mass_on_current_geometry(
    old_mass_on_current_geometry: Any,
    *,
    n_liq: int,
    n_gas: int,
) -> OldMassOnCurrentGeometry:
    if isinstance(old_mass_on_current_geometry, OldMassOnCurrentGeometry):
        mass_l = _as_1d_float_array(
            "old_mass_on_current_geometry.mass_cell_liq",
            old_mass_on_current_geometry.mass_cell_liq,
            expected_size=n_liq,
        )
        mass_g = _as_1d_float_array(
            "old_mass_on_current_geometry.mass_cell_gas",
            old_mass_on_current_geometry.mass_cell_gas,
            expected_size=n_gas,
        )
        return OldMassOnCurrentGeometry(mass_cell_liq=mass_l.copy(), mass_cell_gas=mass_g.copy())

    if isinstance(old_mass_on_current_geometry, OldStateOnCurrentGeometry):
        contents = old_mass_on_current_geometry.contents
        mass_l = _as_1d_float_array("old_state_current_geom.contents.mass_l", contents.mass_l, expected_size=n_liq)
        mass_g = _as_1d_float_array("old_state_current_geom.contents.mass_g", contents.mass_g, expected_size=n_gas)
        return OldMassOnCurrentGeometry(mass_cell_liq=mass_l.copy(), mass_cell_gas=mass_g.copy())

    if isinstance(old_mass_on_current_geometry, ConservativeContents):
        mass_l = _as_1d_float_array("contents.mass_l", old_mass_on_current_geometry.mass_l, expected_size=n_liq)
        mass_g = _as_1d_float_array("contents.mass_g", old_mass_on_current_geometry.mass_g, expected_size=n_gas)
        return OldMassOnCurrentGeometry(mass_cell_liq=mass_l.copy(), mass_cell_gas=mass_g.copy())

    if hasattr(old_mass_on_current_geometry, "mass_cell_liq") and hasattr(old_mass_on_current_geometry, "mass_cell_gas"):
        mass_l = _as_1d_float_array("old_mass_on_current_geometry.mass_cell_liq", old_mass_on_current_geometry.mass_cell_liq, expected_size=n_liq)
        mass_g = _as_1d_float_array("old_mass_on_current_geometry.mass_cell_gas", old_mass_on_current_geometry.mass_cell_gas, expected_size=n_gas)
        return OldMassOnCurrentGeometry(mass_cell_liq=mass_l.copy(), mass_cell_gas=mass_g.copy())

    raise VelocityRecoveryError(
        "old_mass_on_current_geometry must provide current-geometry old cell masses "
        "via OldMassOnCurrentGeometry, OldStateOnCurrentGeometry, ConservativeContents, "
        "or mass_cell_liq/mass_cell_gas attributes"
    )


def _validate_state_densities(mesh: Mesh1D, state: State) -> tuple[np.ndarray, np.ndarray]:
    if state.rho_l is None or state.rho_g is None:
        raise VelocityRecoveryError("state.rho_l and state.rho_g must be provided for velocity recovery")
    rho_l = _as_1d_float_array("state.rho_l", state.rho_l, expected_size=mesh.n_liq)
    rho_g = _as_1d_float_array("state.rho_g", state.rho_g, expected_size=mesh.n_gas)
    if np.any(rho_l <= 0.0):
        raise VelocityRecoveryError("state.rho_l must be strictly positive")
    if np.any(rho_g <= 0.0):
        raise VelocityRecoveryError("state.rho_g must be strictly positive")
    return rho_l, rho_g


def _liquid_face_areas(mesh: Mesh1D) -> np.ndarray:
    if mesh.interface_face_index is None or mesh.interface_face_index != mesh.n_liq:
        raise VelocityRecoveryError("mesh.interface_face_index must equal mesh.n_liq for local liquid face ordering")
    return _as_1d_float_array("liquid face areas", mesh.face_areas[: mesh.n_liq + 1], expected_size=mesh.n_liq + 1)


def _gas_face_areas(mesh: Mesh1D) -> np.ndarray:
    if mesh.interface_face_index is None or mesh.interface_face_index != mesh.n_liq:
        raise VelocityRecoveryError("mesh.interface_face_index must equal mesh.n_liq for local gas face ordering")
    return _as_1d_float_array("gas face areas", mesh.face_areas[mesh.interface_face_index :], expected_size=mesh.n_gas + 1)


def _liquid_cell_volumes(mesh: Mesh1D) -> np.ndarray:
    return _as_1d_float_array("liquid cell volumes", mesh.volumes[mesh.liq_slice], expected_size=mesh.n_liq)


def _gas_cell_volumes(mesh: Mesh1D) -> np.ndarray:
    return _as_1d_float_array("gas cell volumes", mesh.volumes[mesh.gas_slice], expected_size=mesh.n_gas)


def _build_liquid_face_density(
    rho_cell_liq: np.ndarray,
) -> np.ndarray:
    n_liq = rho_cell_liq.shape[0]
    rho_face = np.empty(n_liq + 1, dtype=np.float64)
    rho_face[0] = rho_cell_liq[0]
    if n_liq > 1:
        rho_face[1:n_liq] = 0.5 * (rho_cell_liq[:-1] + rho_cell_liq[1:])
    rho_face[n_liq] = rho_cell_liq[-1]
    return rho_face


def _build_gas_face_density(
    rho_cell_gas: np.ndarray,
) -> np.ndarray:
    n_gas = rho_cell_gas.shape[0]
    rho_face = np.empty(n_gas + 1, dtype=np.float64)
    rho_face[0] = rho_cell_gas[0]
    if n_gas > 1:
        rho_face[1:n_gas] = 0.5 * (rho_cell_gas[:-1] + rho_cell_gas[1:])
    rho_face[n_gas] = rho_cell_gas[-1]
    return rho_face


def _recover_face_velocity(
    *,
    G_face_abs: np.ndarray,
    rho_face: np.ndarray,
    area_face: np.ndarray,
    vc_face: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    u_face_abs = np.empty_like(G_face_abs)
    for idx in range(G_face_abs.shape[0]):
        denom = rho_face[idx] * area_face[idx]
        if area_face[idx] == 0.0:
            if not np.isclose(G_face_abs[idx], 0.0, rtol=0.0, atol=1.0e-14):
                raise VelocityRecoveryError("zero-area face must carry zero absolute mass flux")
            u_face_abs[idx] = 0.0
            continue
        if denom <= 0.0 or not np.isfinite(denom):
            raise VelocityRecoveryError("rho_face * area_face must be finite and strictly positive on nonzero-area faces")
        u_face_abs[idx] = G_face_abs[idx] / denom
    u_face_rel = u_face_abs - vc_face
    if not np.all(np.isfinite(u_face_rel)):
        raise VelocityRecoveryError("Recovered relative face velocity must be finite")
    return u_face_abs, u_face_rel


def _validate_velocity_recovery_inputs(
    *,
    mesh: Mesh1D,
    state: State,
    old_mass: OldMassOnCurrentGeometry,
    iface_pkg: InterfaceFacePackage,
    vc_face_liq: np.ndarray,
    vc_face_gas: np.ndarray,
    dt: float,
) -> None:
    dt_value = _validate_positive_scalar("dt", dt)
    del dt_value
    if mesh.interface_face_index is None or mesh.interface_cell_liq is None or mesh.interface_cell_gas is None:
        raise VelocityRecoveryError("mesh must define interface face and neighboring cell indices for velocity recovery")
    if not (0 <= mesh.interface_face_index < mesh.n_faces):
        raise VelocityRecoveryError("mesh.interface_face_index must be in [0, n_faces)")
    if not (0 <= mesh.interface_cell_liq < mesh.n_cells):
        raise VelocityRecoveryError("mesh.interface_cell_liq must be in [0, n_cells)")
    if not (0 <= mesh.interface_cell_gas < mesh.n_cells):
        raise VelocityRecoveryError("mesh.interface_cell_gas must be in [0, n_cells)")

    _validate_state_densities(mesh, state)
    _as_1d_float_array("old_mass.mass_cell_liq", old_mass.mass_cell_liq, expected_size=mesh.n_liq)
    _as_1d_float_array("old_mass.mass_cell_gas", old_mass.mass_cell_gas, expected_size=mesh.n_gas)
    _as_1d_float_array("vc_face_liq", vc_face_liq, expected_size=mesh.n_liq + 1)
    _as_1d_float_array("vc_face_gas", vc_face_gas, expected_size=mesh.n_gas + 1)
    _validate_finite_scalar("iface_pkg.G_g_if_abs", iface_pkg.G_g_if_abs)

    face_area_liq = _liquid_face_areas(mesh)
    face_area_gas = _gas_face_areas(mesh)
    if np.any(face_area_liq[1:] <= 0.0):
        raise VelocityRecoveryError("non-center liquid face areas must be strictly positive")
    if np.any(face_area_gas <= 0.0):
        raise VelocityRecoveryError("gas face areas must be strictly positive")

    cell_volume_liq = _liquid_cell_volumes(mesh)
    cell_volume_gas = _gas_cell_volumes(mesh)
    if np.any(cell_volume_liq <= 0.0):
        raise VelocityRecoveryError("liquid cell volumes must be strictly positive")
    if np.any(cell_volume_gas <= 0.0):
        raise VelocityRecoveryError("gas cell volumes must be strictly positive")


def _replay_phase_continuity(
    phase: PhaseVelocityRecovery,
    *,
    dt: float,
) -> np.ndarray:
    n_cell = phase.current_mass_cell.shape[0]
    errors = np.zeros(n_cell, dtype=np.float64)
    for n in range(n_cell):
        f_left = n
        f_right = n + 1
        C_n = (
            phase.rho_face[f_right] * phase.vc_face[f_right] * phase.area_face[f_right]
            - phase.rho_face[f_left] * phase.vc_face[f_left] * phase.area_face[f_left]
        )
        S_n = (phase.current_mass_cell[n] - phase.old_mass_cell[n]) / dt
        expected_right = phase.G_face_abs[f_left] + C_n - S_n
        errors[n] = phase.G_face_abs[f_right] - expected_right
    return errors


def _validate_phase_recovery_result(
    phase: PhaseVelocityRecovery,
    *,
    dt: float,
    center_start: bool,
    expected_start_G: float,
) -> tuple[float, float]:
    n_face = phase.G_face_abs.shape[0]
    n_cell = phase.current_mass_cell.shape[0]
    _as_1d_float_array("phase.G_face_abs", phase.G_face_abs, expected_size=n_face)
    rho_face = _as_1d_float_array("phase.rho_face", phase.rho_face, expected_size=n_face)
    area_face = _as_1d_float_array("phase.area_face", phase.area_face, expected_size=n_face)
    vc_face = _as_1d_float_array("phase.vc_face", phase.vc_face, expected_size=n_face)
    u_face_abs = _as_1d_float_array("phase.u_face_abs", phase.u_face_abs, expected_size=n_face)
    u_face_rel = _as_1d_float_array("phase.u_face_rel", phase.u_face_rel, expected_size=n_face)
    _as_1d_float_array("phase.current_mass_cell", phase.current_mass_cell, expected_size=n_cell)
    _as_1d_float_array("phase.old_mass_cell", phase.old_mass_cell, expected_size=n_cell)

    if np.any(area_face < 0.0):
        raise VelocityRecoveryError("phase.area_face must be non-negative")
    if np.any(rho_face[area_face > 0.0] <= 0.0):
        raise VelocityRecoveryError("phase.rho_face must be strictly positive on nonzero-area faces")

    if center_start and not np.isclose(phase.G_face_abs[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("liquid phase must start from zero absolute mass flux at the center face")
    if not np.isclose(phase.G_face_abs[0], expected_start_G, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("phase start-face absolute mass flux does not match the required boundary value")

    replay_errors = _replay_phase_continuity(phase, dt=dt)
    if not np.allclose(replay_errors, 0.0, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("phase G_face_abs must satisfy the ALE continuity recurrence on every cell")
    max_abs_mass_balance_replay_error = float(np.max(np.abs(replay_errors))) if replay_errors.size > 0 else 0.0

    velocity_errors = np.zeros(n_face, dtype=np.float64)
    for idx in range(n_face):
        if area_face[idx] == 0.0:
            if not np.isclose(u_face_abs[idx], 0.0, rtol=0.0, atol=1.0e-12):
                raise VelocityRecoveryError("zero-area face must recover zero absolute face velocity")
            continue
        expected_u = phase.G_face_abs[idx] / (rho_face[idx] * area_face[idx])
        velocity_errors[idx] = u_face_abs[idx] - expected_u
    if not np.allclose(velocity_errors, 0.0, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("phase.u_face_abs must equal G_face_abs / (rho_face * area_face) on nonzero-area faces")
    if not np.allclose(u_face_rel, u_face_abs - vc_face, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("phase.u_face_rel must equal phase.u_face_abs - phase.vc_face")
    max_abs_velocity_replay_error = float(np.max(np.abs(velocity_errors))) if velocity_errors.size > 0 else 0.0
    return max_abs_mass_balance_replay_error, max_abs_velocity_replay_error


def _validate_velocity_recovery_result(
    result: VelocityRecoveryPackage,
    *,
    dt: float,
    iface_pkg: InterfaceFacePackage,
) -> None:
    _validate_finite_scalar("result.u_l_if_abs", result.u_l_if_abs)
    _validate_finite_scalar("result.u_g_if_abs", result.u_g_if_abs)
    G_g_if_abs = _validate_finite_scalar("result.G_g_if_abs", result.G_g_if_abs)
    if not np.isclose(G_g_if_abs, iface_pkg.G_g_if_abs, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("result.G_g_if_abs must match iface_pkg.G_g_if_abs")

    liq_mass_err, liq_vel_err = _validate_phase_recovery_result(
        result.liquid,
        dt=dt,
        center_start=True,
        expected_start_G=0.0,
    )
    gas_mass_err, gas_vel_err = _validate_phase_recovery_result(
        result.gas,
        dt=dt,
        center_start=False,
        expected_start_G=G_g_if_abs,
    )
    if not np.isclose(result.u_l_if_abs, result.liquid.u_face_abs[-1], rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("result.u_l_if_abs must equal the recovered liquid interface-face absolute velocity")
    if not np.isclose(result.u_g_if_abs, result.gas.u_face_abs[0], rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("result.u_g_if_abs must equal the recovered gas interface-face absolute velocity")

    diagnostics = dict(result.diagnostics)
    for key in (
        "dt",
        "G_center",
        "G_interface",
        "u_l_if_abs",
        "u_g_if_abs",
        "u_l_if_rel",
        "u_g_if_rel",
        "max_abs_mass_balance_replay_error",
        "max_abs_velocity_replay_error",
    ):
        if key in diagnostics:
            _validate_finite_scalar(f"diagnostics[{key!r}]", diagnostics[key])
    if "dt" in diagnostics and not np.isclose(float(diagnostics["dt"]), dt, rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("diagnostics['dt'] must match the recovery time step")
    if "G_center" in diagnostics and not np.isclose(float(diagnostics["G_center"]), result.liquid.G_face_abs[0], rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("diagnostics['G_center'] must match the liquid center-face absolute mass flux")
    if "G_interface" in diagnostics and not np.isclose(float(diagnostics["G_interface"]), result.gas.G_face_abs[0], rtol=0.0, atol=1.0e-12):
        raise VelocityRecoveryError("diagnostics['G_interface'] must match the gas interface-face absolute mass flux")
    if "max_abs_mass_balance_replay_error" in diagnostics:
        expected = max(liq_mass_err, gas_mass_err)
        if not np.isclose(float(diagnostics["max_abs_mass_balance_replay_error"]), expected, rtol=0.0, atol=1.0e-12):
            raise VelocityRecoveryError("diagnostics['max_abs_mass_balance_replay_error'] must match the replayed continuity residual")
    if "max_abs_velocity_replay_error" in diagnostics:
        expected = max(liq_vel_err, gas_vel_err)
        if not np.isclose(float(diagnostics["max_abs_velocity_replay_error"]), expected, rtol=0.0, atol=1.0e-12):
            raise VelocityRecoveryError("diagnostics['max_abs_velocity_replay_error'] must match the replayed velocity reconstruction error")


def _recover_liquid_phase_velocity(
    rho_cell_liq: np.ndarray,
    old_mass_cell_liq: np.ndarray,
    face_area_liq: np.ndarray,
    cell_volume_liq: np.ndarray,
    vc_face_liq: np.ndarray,
    dt: float,
) -> PhaseVelocityRecovery:
    rho_face = _build_liquid_face_density(rho_cell_liq)
    current_mass_cell = rho_cell_liq * cell_volume_liq
    G_face_abs = np.empty(rho_cell_liq.shape[0] + 1, dtype=np.float64)
    # The liquid phase starts from the symmetry center, so the center-face
    # absolute mass flux is fixed to zero by construction.
    G_face_abs[0] = 0.0

    for n in range(rho_cell_liq.shape[0]):
        f_left = n
        f_right = n + 1
        C_n = rho_face[f_right] * vc_face_liq[f_right] * face_area_liq[f_right] - rho_face[f_left] * vc_face_liq[f_left] * face_area_liq[f_left]
        S_n = (current_mass_cell[n] - old_mass_cell_liq[n]) / dt
        G_face_abs[f_right] = G_face_abs[f_left] + C_n - S_n

    u_face_abs, u_face_rel = _recover_face_velocity(
        G_face_abs=G_face_abs,
        rho_face=rho_face,
        area_face=face_area_liq,
        vc_face=vc_face_liq,
    )
    return PhaseVelocityRecovery(
        G_face_abs=G_face_abs,
        rho_face=rho_face,
        area_face=face_area_liq,
        vc_face=vc_face_liq,
        u_face_abs=u_face_abs,
        u_face_rel=u_face_rel,
        current_mass_cell=current_mass_cell,
        old_mass_cell=old_mass_cell_liq,
    )


def _recover_gas_phase_velocity(
    rho_cell_gas: np.ndarray,
    old_mass_cell_gas: np.ndarray,
    face_area_gas: np.ndarray,
    cell_volume_gas: np.ndarray,
    vc_face_gas: np.ndarray,
    G_g_if_abs: float,
    dt: float,
) -> PhaseVelocityRecovery:
    rho_face = _build_gas_face_density(rho_cell_gas)
    current_mass_cell = rho_cell_gas * cell_volume_gas
    G_face_abs = np.empty(rho_cell_gas.shape[0] + 1, dtype=np.float64)
    # The gas phase starts from the interface face, where InterfaceFacePackage
    # provides the absolute mass-flux boundary value.
    G_face_abs[0] = float(G_g_if_abs)

    for n in range(rho_cell_gas.shape[0]):
        f_left = n
        f_right = n + 1
        C_n = rho_face[f_right] * vc_face_gas[f_right] * face_area_gas[f_right] - rho_face[f_left] * vc_face_gas[f_left] * face_area_gas[f_left]
        S_n = (current_mass_cell[n] - old_mass_cell_gas[n]) / dt
        G_face_abs[f_right] = G_face_abs[f_left] + C_n - S_n

    u_face_abs, u_face_rel = _recover_face_velocity(
        G_face_abs=G_face_abs,
        rho_face=rho_face,
        area_face=face_area_gas,
        vc_face=vc_face_gas,
    )
    return PhaseVelocityRecovery(
        G_face_abs=G_face_abs,
        rho_face=rho_face,
        area_face=face_area_gas,
        vc_face=vc_face_gas,
        u_face_abs=u_face_abs,
        u_face_rel=u_face_rel,
        current_mass_cell=current_mass_cell,
        old_mass_cell=old_mass_cell_gas,
    )


def build_velocity_recovery_package(
    mesh: Mesh1D,
    state: State,
    old_mass_on_current_geometry: Any,
    iface_pkg: InterfaceFacePackage,
    vc_face_liq: Any,
    vc_face_gas: Any,
    dt: float,
) -> VelocityRecoveryPackage:
    """Recover phase face mass fluxes and velocities from discrete continuity."""

    dt_value = _validate_positive_scalar("dt", dt)
    old_mass = _validate_old_mass_on_current_geometry(
        old_mass_on_current_geometry,
        n_liq=mesh.n_liq,
        n_gas=mesh.n_gas,
    )
    vc_l = _as_1d_float_array("vc_face_liq", vc_face_liq, expected_size=mesh.n_liq + 1)
    vc_g = _as_1d_float_array("vc_face_gas", vc_face_gas, expected_size=mesh.n_gas + 1)
    _validate_velocity_recovery_inputs(
        mesh=mesh,
        state=state,
        old_mass=old_mass,
        iface_pkg=iface_pkg,
        vc_face_liq=vc_l,
        vc_face_gas=vc_g,
        dt=dt_value,
    )
    rho_l, rho_g = _validate_state_densities(mesh, state)

    face_area_liq = _liquid_face_areas(mesh)
    face_area_gas = _gas_face_areas(mesh)
    if np.any(face_area_liq[1:] <= 0.0):
        raise VelocityRecoveryError("non-center liquid face areas must be strictly positive")
    if np.any(face_area_gas <= 0.0):
        raise VelocityRecoveryError("gas face areas must be strictly positive")

    cell_volume_liq = _liquid_cell_volumes(mesh)
    cell_volume_gas = _gas_cell_volumes(mesh)
    if np.any(cell_volume_liq <= 0.0):
        raise VelocityRecoveryError("liquid cell volumes must be strictly positive")
    if np.any(cell_volume_gas <= 0.0):
        raise VelocityRecoveryError("gas cell volumes must be strictly positive")

    G_g_if_abs = _validate_finite_scalar("iface_pkg.G_g_if_abs", iface_pkg.G_g_if_abs)

    liquid = _recover_liquid_phase_velocity(
        rho_cell_liq=rho_l,
        old_mass_cell_liq=old_mass.mass_cell_liq,
        face_area_liq=face_area_liq,
        cell_volume_liq=cell_volume_liq,
        vc_face_liq=vc_l,
        dt=dt_value,
    )
    gas = _recover_gas_phase_velocity(
        rho_cell_gas=rho_g,
        old_mass_cell_gas=old_mass.mass_cell_gas,
        face_area_gas=face_area_gas,
        cell_volume_gas=cell_volume_gas,
        vc_face_gas=vc_g,
        G_g_if_abs=G_g_if_abs,
        dt=dt_value,
    )

    u_l_if_abs = float(liquid.u_face_abs[-1])
    u_g_if_abs = float(gas.u_face_abs[0])
    diagnostics = {
        "dt": float(dt_value),
        "center_face_index": 0,
        "interface_face_index": int(mesh.interface_face_index),
        "G_center": float(liquid.G_face_abs[0]),
        "G_interface": float(gas.G_face_abs[0]),
        "u_l_if_abs": u_l_if_abs,
        "u_g_if_abs": u_g_if_abs,
        "u_l_if_rel": float(liquid.u_face_rel[-1]),
        "u_g_if_rel": float(gas.u_face_rel[0]),
        "max_abs_mass_balance_replay_error": 0.0,
        "max_abs_velocity_replay_error": 0.0,
    }

    result = VelocityRecoveryPackage(
        liquid=liquid,
        gas=gas,
        u_l_if_abs=u_l_if_abs,
        u_g_if_abs=u_g_if_abs,
        G_g_if_abs=G_g_if_abs,
        diagnostics=diagnostics,
    )
    liq_mass_err, liq_vel_err = _validate_phase_recovery_result(
        result.liquid,
        dt=dt_value,
        center_start=True,
        expected_start_G=0.0,
    )
    gas_mass_err, gas_vel_err = _validate_phase_recovery_result(
        result.gas,
        dt=dt_value,
        center_start=False,
        expected_start_G=G_g_if_abs,
    )
    result.diagnostics["max_abs_mass_balance_replay_error"] = max(liq_mass_err, gas_mass_err)
    result.diagnostics["max_abs_velocity_replay_error"] = max(liq_vel_err, gas_vel_err)
    _validate_velocity_recovery_result(result, dt=dt_value, iface_pkg=iface_pkg)
    return result
