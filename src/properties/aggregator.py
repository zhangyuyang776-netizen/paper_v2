from __future__ import annotations

"""Bulk property aggregation for Phase 2.

This module intentionally aggregates only bulk liquid/gas properties from a
full-order State, Mesh1D geometry, and the already-built thermo backends.
It does not construct interface packages, equilibrium closures, fluxes, or
any residual/Jacobian contributions.
"""

from typing import Any
from types import SimpleNamespace

import numpy as np

from core.types import Mesh1D, Props, State
from properties.gas import GasThermoModel
from properties.liquid import LiquidThermoModel


class AggregatorError(Exception):
    """Base error for bulk property aggregation."""


class AggregatorValidationError(AggregatorError):
    """Raised when State/Grid/backends cannot be aggregated consistently."""


def _as_1d_float_array(name: str, value: Any, *, expected_size: int | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise AggregatorValidationError(f"{name} must be a one-dimensional float array")
    if arr.size == 0:
        raise AggregatorValidationError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise AggregatorValidationError(f"{name} must contain only finite values")
    if expected_size is not None and arr.shape[0] != expected_size:
        raise AggregatorValidationError(f"{name} must have length {expected_size}")
    return arr


def _as_2d_float_array(
    name: str,
    value: Any,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2:
        raise AggregatorValidationError(f"{name} must be a two-dimensional float array")
    if arr.size == 0:
        raise AggregatorValidationError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise AggregatorValidationError(f"{name} must contain only finite values")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise AggregatorValidationError(f"{name} must have row count {expected_rows}")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise AggregatorValidationError(f"{name} must have column count {expected_cols}")
    return arr


def _require_positive_array(name: str, arr: np.ndarray) -> np.ndarray:
    if np.any(arr <= 0.0):
        raise AggregatorValidationError(f"{name} must be strictly positive everywhere")
    return arr


def _normalize_gas_pressure(
    gas_pressure: float | np.ndarray | None,
    n_gas_cells: int,
) -> np.ndarray:
    if gas_pressure is None:
        raise AggregatorValidationError(
            "gas_pressure must be provided explicitly; silent fallback to reference pressure is not allowed"
        )
    if np.isscalar(gas_pressure):
        value = float(gas_pressure)
        if not np.isfinite(value) or value <= 0.0:
            raise AggregatorValidationError("gas_pressure scalar must be finite and strictly positive")
        return np.full(n_gas_cells, value, dtype=np.float64)
    arr = _as_1d_float_array("gas_pressure", gas_pressure, expected_size=n_gas_cells)
    if np.any(arr <= 0.0):
        raise AggregatorValidationError("gas_pressure array must be strictly positive")
    return arr


def _normalize_liquid_diffusivity(diff_value: np.ndarray | None, *, n_species: int) -> np.ndarray | None:
    if diff_value is None:
        return None
    arr = _as_1d_float_array("liquid diffusivity vector", diff_value, expected_size=n_species)
    if np.any(arr <= 0.0):
        raise AggregatorValidationError("liquid diffusivity vector must be strictly positive")
    return arr


def validate_state_grid_compatibility(state: State, grid: Mesh1D) -> None:
    if grid.n_liq != state.n_liq_cells:
        raise AggregatorValidationError("grid.n_liq must match state.n_liq_cells")
    if grid.n_gas != state.n_gas_cells:
        raise AggregatorValidationError("grid.n_gas must match state.n_gas_cells")
    if state.Tl.shape != (grid.n_liq,):
        raise AggregatorValidationError("state.Tl shape must match liquid cell count")
    if state.Yl_full.shape[0] != grid.n_liq:
        raise AggregatorValidationError("state.Yl_full row count must match liquid cell count")
    if state.Yl_full.shape[1] != state.n_liq_species_full:
        raise AggregatorValidationError("state.Yl_full column count must match state.n_liq_species_full")
    if state.Tg.shape != (grid.n_gas,):
        raise AggregatorValidationError("state.Tg shape must match gas cell count")
    if state.Yg_full.shape[0] != grid.n_gas:
        raise AggregatorValidationError("state.Yg_full row count must match gas cell count")
    if state.Yg_full.shape[1] != state.n_gas_species_full:
        raise AggregatorValidationError("state.Yg_full column count must match state.n_gas_species_full")
    if not np.all(np.isfinite(state.Tl)):
        raise AggregatorValidationError("state.Tl must be finite")
    if not np.all(np.isfinite(state.Tg)):
        raise AggregatorValidationError("state.Tg must be finite")
    if not np.all(np.isfinite(state.Yl_full)):
        raise AggregatorValidationError("state.Yl_full must be finite")
    if not np.all(np.isfinite(state.Yg_full)):
        raise AggregatorValidationError("state.Yg_full must be finite")
    if grid.liq_slice != grid.region_slices.liq:
        raise AggregatorValidationError("grid.liq_slice must match region_slices.liq")
    if grid.gas_slice != grid.region_slices.gas_all:
        raise AggregatorValidationError("grid.gas_slice must match region_slices.gas_all")


def _validate_bulk_output_arrays(
    *,
    rho_l: np.ndarray,
    cp_l: np.ndarray,
    h_l: np.ndarray,
    k_l: np.ndarray,
    mu_l: np.ndarray,
    D_l: np.ndarray | None,
    rho_g: np.ndarray,
    cp_g: np.ndarray,
    h_g: np.ndarray,
    k_g: np.ndarray,
    mu_g: np.ndarray,
    D_g: np.ndarray,
    state: State,
) -> None:
    rho_l_checked = _as_1d_float_array("rho_l", rho_l, expected_size=state.n_liq_cells)
    cp_l_checked = _as_1d_float_array("cp_l", cp_l, expected_size=state.n_liq_cells)
    _as_1d_float_array("h_l", h_l, expected_size=state.n_liq_cells)
    k_l_checked = _as_1d_float_array("k_l", k_l, expected_size=state.n_liq_cells)
    mu_l_checked = _as_1d_float_array("mu_l", mu_l, expected_size=state.n_liq_cells)

    rho_g_checked = _as_1d_float_array("rho_g", rho_g, expected_size=state.n_gas_cells)
    cp_g_checked = _as_1d_float_array("cp_g", cp_g, expected_size=state.n_gas_cells)
    _as_1d_float_array("h_g", h_g, expected_size=state.n_gas_cells)
    k_g_checked = _as_1d_float_array("k_g", k_g, expected_size=state.n_gas_cells)
    mu_g_checked = _as_1d_float_array("mu_g", mu_g, expected_size=state.n_gas_cells)

    _require_positive_array("rho_l", rho_l_checked)
    _require_positive_array("cp_l", cp_l_checked)
    _require_positive_array("k_l", k_l_checked)
    _require_positive_array("mu_l", mu_l_checked)

    _require_positive_array("rho_g", rho_g_checked)
    _require_positive_array("cp_g", cp_g_checked)
    _require_positive_array("k_g", k_g_checked)
    _require_positive_array("mu_g", mu_g_checked)

    D_g_checked = _as_2d_float_array(
        "D_g",
        D_g,
        expected_rows=state.n_gas_cells,
        expected_cols=state.n_gas_species_full,
    )
    _require_positive_array("D_g", D_g_checked)

    if D_l is not None:
        D_l_checked = _as_2d_float_array(
            "D_l",
            D_l,
            expected_rows=state.n_liq_cells,
            expected_cols=state.n_liq_species_full,
        )
        _require_positive_array("D_l", D_l_checked)


def build_bulk_props(
    *,
    state: State,
    grid: Mesh1D,
    liquid_thermo: LiquidThermoModel,
    gas_thermo: GasThermoModel,
    gas_pressure: float | np.ndarray,
) -> Props:
    validate_state_grid_compatibility(state, grid)

    if state.n_liq_species_full != liquid_thermo.n_species:
        raise AggregatorValidationError("state liquid species dimension must match liquid_thermo.n_species")
    if state.n_gas_species_full != gas_thermo.n_species:
        raise AggregatorValidationError("state gas species dimension must match gas_thermo.n_species")

    gas_pressure_arr = _normalize_gas_pressure(gas_pressure, state.n_gas_cells)

    rho_l = liquid_thermo.density_mass_batch(state.Tl, state.Yl_full)
    cp_l = liquid_thermo.cp_mass_batch(state.Tl, state.Yl_full)
    h_l = liquid_thermo.enthalpy_mass_batch(state.Tl, state.Yl_full)
    k_l = np.array(
        [liquid_thermo.conductivity(float(state.Tl[i]), state.Yl_full[i, :]) for i in range(state.n_liq_cells)],
        dtype=np.float64,
    )
    mu_l = np.array(
        [liquid_thermo.viscosity(float(state.Tl[i]), state.Yl_full[i, :]) for i in range(state.n_liq_cells)],
        dtype=np.float64,
    )
    liquid_diff_rows = [
        _normalize_liquid_diffusivity(
            liquid_thermo.diffusivity(float(state.Tl[i]), state.Yl_full[i, :]),
            n_species=liquid_thermo.n_species,
        )
        for i in range(state.n_liq_cells)
    ]
    if all(row is None for row in liquid_diff_rows):
        D_l = None
    elif any(row is None for row in liquid_diff_rows):
        raise AggregatorValidationError("liquid diffusivity rows must be consistently None or vectors")
    else:
        D_l = np.vstack(liquid_diff_rows)

    rho_g = gas_thermo.density_mass_batch(state.Tg, state.Yg_full, gas_pressure_arr)
    cp_g = gas_thermo.cp_mass_batch(state.Tg, state.Yg_full, gas_pressure_arr)
    h_g = gas_thermo.enthalpy_mass_batch(state.Tg, state.Yg_full, gas_pressure_arr)
    k_g = np.array(
        [
            gas_thermo.conductivity(float(state.Tg[i]), state.Yg_full[i, :], float(gas_pressure_arr[i]))
            for i in range(state.n_gas_cells)
        ],
        dtype=np.float64,
    )
    mu_g = np.array(
        [
            gas_thermo.viscosity(float(state.Tg[i]), state.Yg_full[i, :], float(gas_pressure_arr[i]))
            for i in range(state.n_gas_cells)
        ],
        dtype=np.float64,
    )
    D_g = np.vstack(
        [
            gas_thermo.diffusivity(float(state.Tg[i]), state.Yg_full[i, :], float(gas_pressure_arr[i]))
            for i in range(state.n_gas_cells)
        ]
    )
    _validate_bulk_output_arrays(
        rho_l=rho_l,
        cp_l=cp_l,
        h_l=h_l,
        k_l=k_l,
        mu_l=mu_l,
        D_l=D_l,
        rho_g=rho_g,
        cp_g=cp_g,
        h_g=h_g,
        k_g=k_g,
        mu_g=mu_g,
        D_g=D_g,
        state=state,
    )
    diagnostics = {
        "n_liq_cells": state.n_liq_cells,
        "n_gas_cells": state.n_gas_cells,
        "liquid_species_count": state.n_liq_species_full,
        "gas_species_count": state.n_gas_species_full,
        "gas_pressure_input_kind": ("scalar" if np.isscalar(gas_pressure) else "array"),
        "gas_pressure_is_uniform": bool(np.allclose(gas_pressure_arr, gas_pressure_arr[0])),
        "min_rho_l": float(np.min(rho_l)),
        "min_rho_g": float(np.min(rho_g)),
        "min_cp_l": float(np.min(cp_l)),
        "min_cp_g": float(np.min(cp_g)),
        "min_k_l": float(np.min(k_l)),
        "min_k_g": float(np.min(k_g)),
        "min_mu_l": float(np.min(mu_l)),
        "min_mu_g": float(np.min(mu_g)),
        "min_gas_pressure": float(np.min(gas_pressure_arr)),
        "max_gas_pressure": float(np.max(gas_pressure_arr)),
        "liquid_diffusivity_present": bool(D_l is not None),
        "all_finite": True,
    }

    return Props(
        rho_l=rho_l,
        cp_l=cp_l,
        h_l=h_l,
        k_l=k_l,
        mu_l=mu_l,
        D_l=D_l,
        rho_g=rho_g,
        cp_g=cp_g,
        h_g=h_g,
        k_g=k_g,
        mu_g=mu_g,
        D_g=D_g,
        diagnostics=diagnostics,
    )


BulkProps = Props


def build_props_current_from_distributed_seed(
    *,
    state_seed,
    mesh_current,
    liquid_thermo,
    gas_thermo,
    gas_pressure: float,
) -> object:
    """Build local bulk properties directly from a distributed local-state seed."""

    if getattr(state_seed, "kind", None) != "distributed_local_seed":
        raise AggregatorValidationError("state_seed must be a distributed_local_seed")

    liq_seed = getattr(state_seed, "state_seed_local_liq", None)
    gas_seed = getattr(state_seed, "state_seed_local_gas", None)
    if liq_seed is None or gas_seed is None:
        raise AggregatorValidationError(
            "distributed state seed must provide state_seed_local_liq and state_seed_local_gas"
        )

    Tl = _as_1d_float_array("state_seed_local_liq.Tl", liq_seed.get("Tl"))
    Yl_full = _as_2d_float_array(
        "state_seed_local_liq.Yl_full",
        liq_seed.get("Yl_full"),
        expected_rows=Tl.size,
    )
    Tg = _as_1d_float_array("state_seed_local_gas.Tg", gas_seed.get("Tg"))
    Yg_full = _as_2d_float_array(
        "state_seed_local_gas.Yg_full",
        gas_seed.get("Yg_full"),
        expected_rows=Tg.size,
    )

    rho_l = _as_1d_float_array(
        "state_seed_local_liq.rho_l",
        liq_seed.get("rho_l"),
        expected_size=Tl.size,
    )
    h_l = _as_1d_float_array(
        "state_seed_local_liq.hl",
        liq_seed.get("hl"),
        expected_size=Tl.size,
    )
    rho_g = _as_1d_float_array(
        "state_seed_local_gas.rho_g",
        gas_seed.get("rho_g"),
        expected_size=Tg.size,
    )
    h_g = _as_1d_float_array(
        "state_seed_local_gas.hg",
        gas_seed.get("hg"),
        expected_size=Tg.size,
    )

    cp_l = np.array(
        [float(liquid_thermo.cp_mass(float(Tl[i]), Yl_full[i, :])) for i in range(Tl.size)],
        dtype=np.float64,
    )
    k_l = np.array(
        [float(liquid_thermo.conductivity(float(Tl[i]), Yl_full[i, :])) for i in range(Tl.size)],
        dtype=np.float64,
    )
    mu_l = np.array(
        [float(liquid_thermo.viscosity(float(Tl[i]), Yl_full[i, :])) for i in range(Tl.size)],
        dtype=np.float64,
    )
    liquid_diff_rows = [
        _normalize_liquid_diffusivity(
            liquid_thermo.diffusivity(float(Tl[i]), Yl_full[i, :]),
            n_species=Yl_full.shape[1],
        )
        for i in range(Tl.size)
    ]
    if all(row is None for row in liquid_diff_rows):
        D_l = None
    elif any(row is None for row in liquid_diff_rows):
        raise AggregatorValidationError(
            "liquid diffusivity rows must be consistently None or vectors for distributed seed aggregation"
        )
    else:
        D_l = np.vstack(liquid_diff_rows)

    gas_pressure_arr = _normalize_gas_pressure(gas_pressure, Tg.size)
    cp_g = np.array(
        [float(gas_thermo.cp_mass(float(Tg[i]), Yg_full[i, :], float(gas_pressure_arr[i]))) for i in range(Tg.size)],
        dtype=np.float64,
    )
    k_g = np.array(
        [
            float(gas_thermo.conductivity(float(Tg[i]), Yg_full[i, :], float(gas_pressure_arr[i])))
            for i in range(Tg.size)
        ],
        dtype=np.float64,
    )
    mu_g = np.array(
        [
            float(gas_thermo.viscosity(float(Tg[i]), Yg_full[i, :], float(gas_pressure_arr[i])))
            for i in range(Tg.size)
        ],
        dtype=np.float64,
    )
    D_g = np.vstack(
        [
            gas_thermo.diffusivity(float(Tg[i]), Yg_full[i, :], float(gas_pressure_arr[i]))
            for i in range(Tg.size)
        ]
    )

    if np.any(cp_l <= 0.0) or np.any(k_l <= 0.0) or np.any(mu_l <= 0.0):
        raise AggregatorValidationError("distributed liquid props must remain strictly positive")
    if np.any(cp_g <= 0.0) or np.any(k_g <= 0.0) or np.any(mu_g <= 0.0):
        raise AggregatorValidationError("distributed gas props must remain strictly positive")
    if D_l is not None and np.any(D_l <= 0.0):
        raise AggregatorValidationError("distributed liquid diffusivity must be strictly positive")
    if np.any(D_g <= 0.0):
        raise AggregatorValidationError("distributed gas diffusivity must be strictly positive")

    diagnostics = {
        "props_kind": "distributed_local_seed",
        "n_liq_cells_local": int(Tl.size),
        "n_gas_cells_local": int(Tg.size),
        "liquid_species_count_local": int(Yl_full.shape[1]),
        "gas_species_count_local": int(Yg_full.shape[1]),
        "gas_pressure_input_kind": "scalar",
        "mesh_matches_seed": bool(getattr(state_seed, "mesh", None) is mesh_current),
    }
    return SimpleNamespace(
        props_kind="distributed_local_seed",
        rho_l_local=rho_l,
        cp_l_local=cp_l,
        h_l_local=h_l,
        k_l_local=k_l,
        mu_l_local=mu_l,
        D_l_local=D_l,
        rho_g_local=rho_g,
        cp_g_local=cp_g,
        h_g_local=h_g,
        k_g_local=k_g,
        mu_g_local=mu_g,
        D_g_local=D_g,
        rho_l=rho_l,
        cp_l=cp_l,
        h_l=h_l,
        k_l=k_l,
        mu_l=mu_l,
        D_l=D_l,
        rho_g=rho_g,
        cp_g=cp_g,
        h_g=h_g,
        k_g=k_g,
        mu_g=mu_g,
        D_g=D_g,
        hl=h_l,
        hg=h_g,
        diagnostics=diagnostics,
    )


__all__ = [
    "AggregatorError",
    "AggregatorValidationError",
    "BulkProps",
    "build_bulk_props",
    "build_props_current_from_distributed_seed",
    "validate_state_grid_compatibility",
]
