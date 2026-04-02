import numpy as np

from .state_recovery import (
    GasThermoProtocol,
    LiquidThermoProtocol,
    build_temperature_seeds_from_state,
    query_gas_density_required,
    query_liquid_density_required,
    recover_state_from_contents_detailed,
)
from .types import (
    ConservativeContents,
    GeometryState,
    InterfaceState,
    Mesh1D,
    OldStateOnCurrentGeometry,
    RecoveryConfig,
    SpeciesMaps,
    State,
    StateRecoveryResult,
    StateTransferRecord,
)


OVERLAP_RTOL = 1.0e-12


class RemapError(ValueError):
    """Raised when conservative transfer between two geometries cannot be completed safely."""


def _gas_local_slice(mesh: Mesh1D, region_slice: slice) -> slice:
    gas_start = mesh.region_slices.gas_all.start
    return slice(region_slice.start - gas_start, region_slice.stop - gas_start)


def _faces_for_region(mesh: Mesh1D, region_slice: slice) -> np.ndarray:
    return mesh.r_faces[region_slice.start : region_slice.stop + 1]


def _build_old_conservative_contents(old_state: State, old_mesh: Mesh1D) -> ConservativeContents:
    required = (
        ("rho_l", old_state.rho_l),
        ("rho_g", old_state.rho_g),
        ("hl", old_state.hl),
        ("hg", old_state.hg),
    )
    missing = [name for name, value in required if value is None]
    if missing:
        missing_names = ", ".join(missing)
        raise RemapError(f"old_state is missing required derived fields for remap: {missing_names}")

    liq_volumes = old_mesh.volumes[old_mesh.region_slices.liq]
    gas_volumes = old_mesh.volumes[old_mesh.region_slices.gas_all]

    mass_l = old_state.rho_l * liq_volumes
    species_mass_l = old_state.rho_l[:, None] * old_state.Yl_full * liq_volumes[:, None]
    enthalpy_l = old_state.rho_l * old_state.hl * liq_volumes

    mass_g = old_state.rho_g * gas_volumes
    species_mass_g = old_state.rho_g[:, None] * old_state.Yg_full * gas_volumes[:, None]
    enthalpy_g = old_state.rho_g * old_state.hg * gas_volumes

    return ConservativeContents(
        mass_l=mass_l,
        species_mass_l=species_mass_l,
        enthalpy_l=enthalpy_l,
        mass_g=mass_g,
        species_mass_g=species_mass_g,
        enthalpy_g=enthalpy_g,
    )


def _compute_overlap_1d(old_left: float, old_right: float, new_left: float, new_right: float) -> float:
    if old_right < old_left:
        raise RemapError("old interval must satisfy left <= right")
    if new_right < new_left:
        raise RemapError("new interval must satisfy left <= right")
    return max(0.0, min(old_right, new_right) - max(old_left, new_left))


def _spherical_shell_volume(r_left: float, r_right: float) -> float:
    if r_right < r_left:
        raise RemapError("spherical shell requires r_right >= r_left")
    return float((4.0 * np.pi / 3.0) * (r_right**3 - r_left**3))


def _compute_overlap_matrix_spherical(old_faces: np.ndarray, new_faces: np.ndarray) -> np.ndarray:
    old_faces = np.asarray(old_faces, dtype=np.float64)
    new_faces = np.asarray(new_faces, dtype=np.float64)
    if old_faces.ndim != 1 or new_faces.ndim != 1:
        raise RemapError("old_faces and new_faces must be one-dimensional")
    if old_faces.size < 2 or new_faces.size < 2:
        raise RemapError("old_faces and new_faces must contain at least two entries")
    if np.any(np.diff(old_faces) <= 0.0):
        raise RemapError("old_faces must be strictly increasing")
    if np.any(np.diff(new_faces) <= 0.0):
        raise RemapError("new_faces must be strictly increasing")

    n_old = old_faces.size - 1
    n_new = new_faces.size - 1
    overlap = np.zeros((n_old, n_new), dtype=np.float64)
    for i_old in range(n_old):
        for j_new in range(n_new):
            left = max(old_faces[i_old], new_faces[j_new])
            right = min(old_faces[i_old + 1], new_faces[j_new + 1])
            if right <= left:
                continue
            overlap[i_old, j_new] = _spherical_shell_volume(left, right)
    return overlap


def _remap_phase_contents_from_overlap(
    *,
    old_mass: np.ndarray,
    old_species_mass: np.ndarray,
    old_enthalpy: np.ndarray,
    old_cell_volumes: np.ndarray,
    overlap_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    old_mass = np.asarray(old_mass, dtype=np.float64)
    old_species_mass = np.asarray(old_species_mass, dtype=np.float64)
    old_enthalpy = np.asarray(old_enthalpy, dtype=np.float64)
    old_cell_volumes = np.asarray(old_cell_volumes, dtype=np.float64)
    overlap_matrix = np.asarray(overlap_matrix, dtype=np.float64)

    n_old, _n_new = overlap_matrix.shape
    if old_mass.shape != (n_old,):
        raise RemapError("old_mass shape must match overlap old-cell dimension")
    if old_enthalpy.shape != (n_old,):
        raise RemapError("old_enthalpy shape must match overlap old-cell dimension")
    if old_cell_volumes.shape != (n_old,):
        raise RemapError("old_cell_volumes shape must match overlap old-cell dimension")
    if old_species_mass.shape[0] != n_old:
        raise RemapError("old_species_mass row count must match overlap old-cell dimension")
    if np.any(old_cell_volumes <= 0.0):
        raise RemapError("old_cell_volumes must be strictly positive")
    if np.any(overlap_matrix < 0.0):
        raise RemapError("overlap_matrix must be non-negative")

    mass_density = old_mass / old_cell_volumes
    species_mass_density = old_species_mass / old_cell_volumes[:, None]
    enthalpy_density = old_enthalpy / old_cell_volumes

    new_mass = overlap_matrix.T @ mass_density
    new_species_mass = overlap_matrix.T @ species_mass_density
    new_enthalpy = overlap_matrix.T @ enthalpy_density
    return new_mass, new_species_mass, new_enthalpy


def _compute_uncovered_new_volume(new_faces: np.ndarray, overlap_matrix: np.ndarray) -> np.ndarray:
    new_faces = np.asarray(new_faces, dtype=np.float64)
    overlap_matrix = np.asarray(overlap_matrix, dtype=np.float64)
    new_volumes = np.array(
        [_spherical_shell_volume(new_faces[j], new_faces[j + 1]) for j in range(new_faces.size - 1)],
        dtype=np.float64,
    )
    covered = np.sum(overlap_matrix, axis=0)
    uncovered = new_volumes - covered

    scale = max(float(np.max(new_volumes)), 1.0e-30)
    tol = OVERLAP_RTOL * scale
    if np.any(uncovered < -tol):
        raise RemapError("computed uncovered volume is negative beyond tolerance")
    uncovered[uncovered < 0.0] = 0.0
    return uncovered


def _complete_newly_exposed_subvolume_liquid(
    *,
    new_mass: np.ndarray,
    new_species_mass: np.ndarray,
    new_enthalpy: np.ndarray,
    uncovered_volume: np.ndarray,
    reference_rho: float,
    reference_y_full: np.ndarray,
    reference_h: float,
    tol: float,
) -> None:
    if reference_rho <= 0.0 or not np.isfinite(reference_rho):
        raise RemapError("liquid completion reference_rho must be finite and > 0")
    if not np.isfinite(reference_h):
        raise RemapError("liquid completion reference_h must be finite")
    for j_new, vol in enumerate(uncovered_volume):
        if vol <= tol:
            continue
        new_mass[j_new] += reference_rho * vol
        new_species_mass[j_new, :] += reference_rho * reference_y_full * vol
        new_enthalpy[j_new] += reference_rho * reference_h * vol


def _complete_newly_exposed_subvolume_gas_near(
    *,
    new_mass: np.ndarray,
    new_species_mass: np.ndarray,
    new_enthalpy: np.ndarray,
    uncovered_volume: np.ndarray,
    reference_rho: float,
    reference_y_full: np.ndarray,
    reference_h: float,
    tol: float,
) -> None:
    if reference_rho <= 0.0 or not np.isfinite(reference_rho):
        raise RemapError("gas completion reference_rho must be finite and > 0")
    if not np.isfinite(reference_h):
        raise RemapError("gas completion reference_h must be finite")
    for j_new, vol in enumerate(uncovered_volume):
        if vol <= tol:
            continue
        new_mass[j_new] += reference_rho * vol
        new_species_mass[j_new, :] += reference_rho * reference_y_full * vol
        new_enthalpy[j_new] += reference_rho * reference_h * vol


def _identity_copy_region3_gas_contents(
    old_contents: ConservativeContents,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    old_far_faces = _faces_for_region(old_mesh, old_mesh.region_slices.gas_far)
    new_far_faces = _faces_for_region(new_mesh, new_mesh.region_slices.gas_far)
    if not np.array_equal(old_far_faces, new_far_faces):
        raise RemapError("gas region-3 identity remap requires identical old/new region-3 faces")

    old_far_local = _gas_local_slice(old_mesh, old_mesh.region_slices.gas_far)
    new_far_local = _gas_local_slice(new_mesh, new_mesh.region_slices.gas_far)
    if (old_far_local.stop - old_far_local.start) != (new_far_local.stop - new_far_local.start):
        raise RemapError("gas region-3 identity remap requires the same old/new region-3 cell count")

    return (
        old_contents.mass_g[old_far_local].copy(),
        old_contents.species_mass_g[old_far_local, :].copy(),
        old_contents.enthalpy_g[old_far_local].copy(),
    )


def _validate_completion_vector(name: str, value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise RemapError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise RemapError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise RemapError(f"{name} must be finite")
    return arr


def _derive_interface_completion_references(
    *,
    old_state: State,
    liquid_thermo: LiquidThermoProtocol,
    gas_thermo: GasThermoProtocol,
    gas_pressure: float,
) -> tuple[dict[str, object], dict[str, object]]:
    interface = old_state.interface
    Ts = float(interface.Ts)
    if not np.isfinite(Ts):
        raise RemapError("old_state.interface.Ts must be finite for remap completion")
    if not np.isfinite(float(gas_pressure)) or float(gas_pressure) <= 0.0:
        raise RemapError("gas_pressure must be finite and > 0 for remap completion")

    Ys_l_full = _validate_completion_vector("interface.Ys_l_full", interface.Ys_l_full)
    Ys_g_full = _validate_completion_vector("interface.Ys_g_full", interface.Ys_g_full)

    liq_rho = query_liquid_density_required(liquid_thermo, T=Ts, Y_full=Ys_l_full)
    liq_h = float(liquid_thermo.enthalpy_mass(Ts, Ys_l_full))
    if not np.isfinite(liq_h):
        raise RemapError("liquid interface completion enthalpy must be finite")

    gas_rho = query_gas_density_required(gas_thermo, T=Ts, Y_full=Ys_g_full, gas_pressure=float(gas_pressure))
    try:
        gas_h = float(gas_thermo.enthalpy_mass(Ts, Ys_g_full, float(gas_pressure)))
    except TypeError:
        gas_h = float(gas_thermo.enthalpy_mass(Ts, Ys_g_full))
    if not np.isfinite(gas_h):
        raise RemapError("gas interface completion enthalpy must be finite")

    liq_ref = {
        "rho": liq_rho,
        "Y_full": np.array(Ys_l_full, dtype=np.float64, copy=True),
        "h": liq_h,
        "source": "old_interface_state",
    }
    gas_ref = {
        "rho": gas_rho,
        "Y_full": np.array(Ys_g_full, dtype=np.float64, copy=True),
        "h": gas_h,
        "source": "old_interface_state",
    }
    return liq_ref, gas_ref


def _assemble_new_conservative_contents(
    *,
    liquid_part: tuple[np.ndarray, np.ndarray, np.ndarray],
    gas_near_part: tuple[np.ndarray, np.ndarray, np.ndarray],
    gas_far_part: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> ConservativeContents:
    mass_l, species_mass_l, enthalpy_l = liquid_part
    mass_g_near, species_mass_g_near, enthalpy_g_near = gas_near_part
    mass_g_far, species_mass_g_far, enthalpy_g_far = gas_far_part
    return ConservativeContents(
        mass_l=mass_l,
        species_mass_l=species_mass_l,
        enthalpy_l=enthalpy_l,
        mass_g=np.concatenate((mass_g_near, mass_g_far)),
        species_mass_g=np.concatenate((species_mass_g_near, species_mass_g_far), axis=0),
        enthalpy_g=np.concatenate((enthalpy_g_near, enthalpy_g_far)),
    )


def _build_transferred_contents(
    *,
    old_state: State,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    liquid_thermo: LiquidThermoProtocol,
    gas_thermo: GasThermoProtocol,
    gas_pressure: float,
) -> tuple[ConservativeContents, dict[str, object]]:
    old_contents = _build_old_conservative_contents(old_state, old_mesh)
    liq_ref, gas_ref = _derive_interface_completion_references(
        old_state=old_state,
        liquid_thermo=liquid_thermo,
        gas_thermo=gas_thermo,
        gas_pressure=gas_pressure,
    )
    if str(liq_ref["source"]) != "old_interface_state":
        raise RemapError("liquid completion reference must come from old_interface_state")
    if str(gas_ref["source"]) != "old_interface_state":
        raise RemapError("gas completion reference must come from old_interface_state")

    old_liq_faces = _faces_for_region(old_mesh, old_mesh.region_slices.liq)
    new_liq_faces = _faces_for_region(new_mesh, new_mesh.region_slices.liq)
    liq_overlap = _compute_overlap_matrix_spherical(old_liq_faces, new_liq_faces)
    liquid_part = _remap_phase_contents_from_overlap(
        old_mass=old_contents.mass_l,
        old_species_mass=old_contents.species_mass_l,
        old_enthalpy=old_contents.enthalpy_l,
        old_cell_volumes=old_mesh.volumes[old_mesh.region_slices.liq],
        overlap_matrix=liq_overlap,
    )
    liq_uncovered = _compute_uncovered_new_volume(new_liq_faces, liq_overlap)
    liq_scale = max(float(np.max(new_mesh.volumes[new_mesh.region_slices.liq])), 1.0e-30)
    _complete_newly_exposed_subvolume_liquid(
        new_mass=liquid_part[0],
        new_species_mass=liquid_part[1],
        new_enthalpy=liquid_part[2],
        uncovered_volume=liq_uncovered,
        reference_rho=float(liq_ref["rho"]),
        reference_y_full=np.asarray(liq_ref["Y_full"], dtype=np.float64),
        reference_h=float(liq_ref["h"]),
        tol=OVERLAP_RTOL * liq_scale,
    )

    old_gas_near_local = _gas_local_slice(old_mesh, old_mesh.region_slices.gas_near)
    old_gas_near_faces = _faces_for_region(old_mesh, old_mesh.region_slices.gas_near)
    new_gas_near_faces = _faces_for_region(new_mesh, new_mesh.region_slices.gas_near)
    gas_near_overlap = _compute_overlap_matrix_spherical(old_gas_near_faces, new_gas_near_faces)
    gas_near_part = _remap_phase_contents_from_overlap(
        old_mass=old_contents.mass_g[old_gas_near_local],
        old_species_mass=old_contents.species_mass_g[old_gas_near_local, :],
        old_enthalpy=old_contents.enthalpy_g[old_gas_near_local],
        old_cell_volumes=old_mesh.volumes[old_mesh.region_slices.gas_near],
        overlap_matrix=gas_near_overlap,
    )
    gas_near_uncovered = _compute_uncovered_new_volume(new_gas_near_faces, gas_near_overlap)
    gas_near_scale = max(float(np.max(new_mesh.volumes[new_mesh.region_slices.gas_near])), 1.0e-30)
    _complete_newly_exposed_subvolume_gas_near(
        new_mass=gas_near_part[0],
        new_species_mass=gas_near_part[1],
        new_enthalpy=gas_near_part[2],
        uncovered_volume=gas_near_uncovered,
        reference_rho=float(gas_ref["rho"]),
        reference_y_full=np.asarray(gas_ref["Y_full"], dtype=np.float64),
        reference_h=float(gas_ref["h"]),
        tol=OVERLAP_RTOL * gas_near_scale,
    )

    gas_far_part = _identity_copy_region3_gas_contents(old_contents, old_mesh, new_mesh)
    contents = _assemble_new_conservative_contents(
        liquid_part=liquid_part,
        gas_near_part=gas_near_part,
        gas_far_part=gas_far_part,
    )
    remap_diag: dict[str, object] = {
        "remap_liq_completion_source": str(liq_ref["source"]),
        "remap_gas_completion_source": str(gas_ref["source"]),
        "remap_completion_Ts": float(old_state.interface.Ts),
        "remap_completion_pressure": float(gas_pressure),
        "remap_completion_pressure_source": "explicit_gas_pressure",
        "recovery_used": False,
    }
    return contents, remap_diag


def build_old_contents_on_current_geometry(
    *,
    old_state: State,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    liquid_thermo: LiquidThermoProtocol,
    gas_thermo: GasThermoProtocol,
    gas_pressure: float,
) -> ConservativeContents:
    contents, _ = _build_transferred_contents(
        old_state=old_state,
        old_mesh=old_mesh,
        new_mesh=new_mesh,
        liquid_thermo=liquid_thermo,
        gas_thermo=gas_thermo,
        gas_pressure=gas_pressure,
    )
    return contents


def _recover_transferred_state(
    *,
    contents: ConservativeContents,
    new_mesh: Mesh1D,
    geometry_new: GeometryState,
    old_state: State,
    recovery_config: RecoveryConfig,
    species_maps: SpeciesMaps,
    liquid_thermo: LiquidThermoProtocol,
    gas_thermo: GasThermoProtocol,
    gas_pressure: float,
) -> StateRecoveryResult:
    try:
        return recover_state_from_contents_detailed(
            contents=contents,
            mesh=new_mesh,
            species_maps=species_maps,
            recovery_cfg=recovery_config,
            liquid_thermo=liquid_thermo,
            gas_thermo=gas_thermo,
            interface_seed=old_state.interface,
            gas_pressure=float(gas_pressure),
            temperature_seeds=build_temperature_seeds_from_state(old_state),
            time=geometry_new.t,
            state_id=old_state.state_id,
        )
    except NotImplementedError as exc:  # pragma: no cover
        raise RemapError("state recovery is not available for remap finalization") from exc
    except Exception as exc:
        if isinstance(exc, RemapError):
            raise
        raise RemapError(str(exc)) from exc


def _build_transfer_record(
    *,
    contents: ConservativeContents,
    state: State,
    geometry_new: GeometryState,
    new_mesh: Mesh1D,
    source_outer_iter_index: int | None,
    identity_transfer: bool,
    diagnostics: dict[str, object] | None = None,
) -> StateTransferRecord:
    return StateTransferRecord(
        contents=contents,
        state=state,
        geometry=geometry_new,
        mesh=new_mesh,
        source_outer_iter_index=source_outer_iter_index,
        identity_transfer=identity_transfer,
        diagnostics=diagnostics,
    )


def _copy_interface_for_identity_transfer(interface: object) -> object:
    if isinstance(interface, InterfaceState):
        return InterfaceState(
            Ts=float(interface.Ts),
            mpp=float(interface.mpp),
            Ys_g_full=np.array(interface.Ys_g_full, dtype=np.float64, copy=True),
            Ys_l_full=np.array(interface.Ys_l_full, dtype=np.float64, copy=True),
        )
    return interface


def _copy_state_for_identity_transfer(old_state: State, *, time_new: float | None) -> State:
    return State(
        Tl=np.array(old_state.Tl, dtype=np.float64, copy=True),
        Yl_full=np.array(old_state.Yl_full, dtype=np.float64, copy=True),
        Tg=np.array(old_state.Tg, dtype=np.float64, copy=True),
        Yg_full=np.array(old_state.Yg_full, dtype=np.float64, copy=True),
        interface=_copy_interface_for_identity_transfer(old_state.interface),
        rho_l=None if old_state.rho_l is None else np.array(old_state.rho_l, dtype=np.float64, copy=True),
        rho_g=None if old_state.rho_g is None else np.array(old_state.rho_g, dtype=np.float64, copy=True),
        hl=None if old_state.hl is None else np.array(old_state.hl, dtype=np.float64, copy=True),
        hg=None if old_state.hg is None else np.array(old_state.hg, dtype=np.float64, copy=True),
        Xg_full=None if old_state.Xg_full is None else np.array(old_state.Xg_full, dtype=np.float64, copy=True),
        time=time_new,
        state_id=old_state.state_id,
    )


def _build_identity_transfer_record(
    *,
    old_state: State,
    old_mesh: Mesh1D,
    geometry_new: GeometryState,
    source_outer_iter_index: int | None = None,
) -> StateTransferRecord:
    contents = _build_old_conservative_contents(old_state, old_mesh)
    state = _copy_state_for_identity_transfer(old_state, time_new=geometry_new.t)
    diagnostics = summarize_transfer_diagnostics(
        old_contents=contents,
        new_contents=contents,
        old_mesh=old_mesh,
        new_mesh=old_mesh,
        identity_transfer=True,
        extra_diagnostics={
            "remap_liq_completion_source": "identity_transfer",
            "remap_gas_completion_source": "identity_transfer",
            "recovery_used": False,
            "gas_pressure_source": "not_used_identity_transfer",
            "remap_completion_pressure_source": "not_used_identity_transfer",
            "remap_mass_err_liquid": 0.0,
            "remap_mass_err_gas": 0.0,
            "remap_enthalpy_err_liquid": 0.0,
            "remap_enthalpy_err_gas": 0.0,
            "remap_species_err_liquid_max": 0.0,
            "remap_species_err_gas_max": 0.0,
        },
    )
    return _build_transfer_record(
        contents=contents,
        state=state,
        geometry_new=geometry_new,
        new_mesh=old_mesh,
        source_outer_iter_index=source_outer_iter_index,
        identity_transfer=True,
        diagnostics=diagnostics,
    )


def build_transfer_state_on_new_geometry(
    *,
    old_state: State,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    geometry_new: GeometryState,
    recovery_config: RecoveryConfig,
    species_maps: SpeciesMaps,
    liquid_thermo: LiquidThermoProtocol,
    gas_thermo: GasThermoProtocol,
    gas_pressure: float,
    source_outer_iter_index: int | None = None,
) -> StateTransferRecord:
    if old_mesh.same_geometry(new_mesh):
        return _build_identity_transfer_record(
            old_state=old_state,
            old_mesh=old_mesh,
            geometry_new=geometry_new,
            source_outer_iter_index=source_outer_iter_index,
        )

    old_contents = _build_old_conservative_contents(old_state, old_mesh)
    contents, remap_diag = _build_transferred_contents(
        old_state=old_state,
        old_mesh=old_mesh,
        new_mesh=new_mesh,
        liquid_thermo=liquid_thermo,
        gas_thermo=gas_thermo,
        gas_pressure=gas_pressure,
    )
    recovery_result = _recover_transferred_state(
        contents=contents,
        new_mesh=new_mesh,
        geometry_new=geometry_new,
        old_state=old_state,
        recovery_config=recovery_config,
        species_maps=species_maps,
        liquid_thermo=liquid_thermo,
        gas_thermo=gas_thermo,
        gas_pressure=gas_pressure,
    )
    transfer_diag = summarize_transfer_diagnostics(
        old_contents=old_contents,
        new_contents=contents,
        old_mesh=old_mesh,
        new_mesh=new_mesh,
        identity_transfer=False,
        extra_diagnostics={
            **remap_diag,
            **recovery_result.diagnostics,
            "recovery_used": True,
            "gas_pressure_source": "explicit_argument",
        },
    )
    return _build_transfer_record(
        contents=contents,
        state=recovery_result.state,
        geometry_new=geometry_new,
        new_mesh=new_mesh,
        source_outer_iter_index=source_outer_iter_index,
        identity_transfer=False,
        diagnostics=transfer_diag,
    )


def build_old_state_on_current_geometry(
    *,
    old_state: State,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    geometry: GeometryState,
    recovery_config: RecoveryConfig,
    species_maps: SpeciesMaps,
    liquid_thermo: LiquidThermoProtocol,
    gas_thermo: GasThermoProtocol,
    gas_pressure: float,
) -> OldStateOnCurrentGeometry:
    """Compatibility wrapper for the legacy old-state/current-geometry name.

    New transfer mainline should use ``build_transfer_state_on_new_geometry``.
    """

    return build_transfer_state_on_new_geometry(
        old_state=old_state,
        old_mesh=old_mesh,
        new_mesh=new_mesh,
        geometry_new=geometry,
        recovery_config=recovery_config,
        species_maps=species_maps,
        liquid_thermo=liquid_thermo,
        gas_thermo=gas_thermo,
        gas_pressure=gas_pressure,
    )


def _relative_error(new_total: float, old_total: float, *, eps: float) -> float:
    return float(abs(new_total - old_total) / max(abs(old_total), eps))


def _species_relative_error_max(old_values: np.ndarray, new_values: np.ndarray, *, eps: float) -> float:
    old_total = np.sum(np.asarray(old_values, dtype=np.float64), axis=0)
    new_total = np.sum(np.asarray(new_values, dtype=np.float64), axis=0)
    if old_total.size == 0:
        return 0.0
    rel_err = np.abs(new_total - old_total) / np.maximum(np.abs(old_total), eps)
    return float(np.max(rel_err))


def summarize_remap_diagnostics(
    old_contents: ConservativeContents,
    new_contents: ConservativeContents,
    *,
    eps: float = 1.0e-30,
) -> dict[str, float]:
    mass_l_before = float(np.sum(old_contents.mass_l))
    mass_l_after = float(np.sum(new_contents.mass_l))
    mass_g_before = float(np.sum(old_contents.mass_g))
    mass_g_after = float(np.sum(new_contents.mass_g))
    species_mass_l_before = float(np.sum(old_contents.species_mass_l))
    species_mass_l_after = float(np.sum(new_contents.species_mass_l))
    species_mass_g_before = float(np.sum(old_contents.species_mass_g))
    species_mass_g_after = float(np.sum(new_contents.species_mass_g))
    enthalpy_l_before = float(np.sum(old_contents.enthalpy_l))
    enthalpy_l_after = float(np.sum(new_contents.enthalpy_l))
    enthalpy_g_before = float(np.sum(old_contents.enthalpy_g))
    enthalpy_g_after = float(np.sum(new_contents.enthalpy_g))
    return {
        "mass_l_before": mass_l_before,
        "mass_l_after": mass_l_after,
        "mass_g_before": mass_g_before,
        "mass_g_after": mass_g_after,
        "species_mass_l_before": species_mass_l_before,
        "species_mass_l_after": species_mass_l_after,
        "species_mass_g_before": species_mass_g_before,
        "species_mass_g_after": species_mass_g_after,
        "enthalpy_l_before": enthalpy_l_before,
        "enthalpy_l_after": enthalpy_l_after,
        "enthalpy_g_before": enthalpy_g_before,
        "enthalpy_g_after": enthalpy_g_after,
        "remap_mass_err_liquid": _relative_error(mass_l_after, mass_l_before, eps=eps),
        "remap_mass_err_gas": _relative_error(mass_g_after, mass_g_before, eps=eps),
        "remap_enthalpy_err_liquid": _relative_error(enthalpy_l_after, enthalpy_l_before, eps=eps),
        "remap_enthalpy_err_gas": _relative_error(enthalpy_g_after, enthalpy_g_before, eps=eps),
        "remap_species_err_liquid_max": _species_relative_error_max(
            old_contents.species_mass_l, new_contents.species_mass_l, eps=eps
        ),
        "remap_species_err_gas_max": _species_relative_error_max(
            old_contents.species_mass_g, new_contents.species_mass_g, eps=eps
        ),
    }


def summarize_transfer_diagnostics(
    *,
    old_contents: ConservativeContents,
    new_contents: ConservativeContents,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    identity_transfer: bool,
    extra_diagnostics: dict[str, object] | None = None,
) -> dict[str, object]:
    diag: dict[str, object] = {
        "identity_transfer": bool(identity_transfer),
        "old_n_liq": int(old_mesh.n_liq),
        "new_n_liq": int(new_mesh.n_liq),
        "old_n_gas": int(old_mesh.n_gas),
        "new_n_gas": int(new_mesh.n_gas),
        **summarize_remap_diagnostics(old_contents, new_contents),
    }
    if extra_diagnostics:
        diag.update(extra_diagnostics)
    return diag


def _normalize_owned_phase_cells(name: str, cells: np.ndarray | list[int]) -> np.ndarray:
    arr = np.asarray(cells, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise RemapError(f"{name} must be a non-empty one-dimensional index array")
    if np.any(arr < 0):
        raise RemapError(f"{name} must be non-negative")
    if np.any(np.diff(arr) != 1):
        raise RemapError(f"{name} must be strictly contiguous with unit stride")
    return arr


def _extract_local_phase_contents(
    *,
    old_contents_local: object,
    phase: str,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if phase == "liquid":
        mass_name = "mass_l"
        species_name = "species_mass_l"
        enthalpy_name = "enthalpy_l"
    else:
        mass_name = "mass_g"
        species_name = "species_mass_g"
        enthalpy_name = "enthalpy_g"

    if isinstance(old_contents_local, dict):
        mass = np.asarray(old_contents_local["mass"], dtype=np.float64)
        species_mass = np.asarray(old_contents_local["species_mass"], dtype=np.float64)
        enthalpy = np.asarray(old_contents_local["enthalpy"], dtype=np.float64)
    else:
        mass = np.asarray(getattr(old_contents_local, mass_name), dtype=np.float64)
        species_mass = np.asarray(getattr(old_contents_local, species_name), dtype=np.float64)
        enthalpy = np.asarray(getattr(old_contents_local, enthalpy_name), dtype=np.float64)

    if mass.shape != (n_cells,):
        raise RemapError(f"{phase} local mass shape must be ({n_cells},)")
    if enthalpy.shape != (n_cells,):
        raise RemapError(f"{phase} local enthalpy shape must be ({n_cells},)")
    if species_mass.ndim != 2 or species_mass.shape[0] != n_cells:
        raise RemapError(f"{phase} local species_mass row count must be {n_cells}")
    return mass, species_mass, enthalpy


def remap_liquid_conservative_contents_local(
    *,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    old_contents_local,
    owned_liq_cells_local,
    overlap_policy: str = "owned_only",
) -> dict[str, np.ndarray]:
    """Remap one liquid owned-cell slab without full-state gather.

    This is a local conservative kernel only. It assumes the caller already
    selected the owned liquid cell slab for the current rank.
    """

    if overlap_policy != "owned_only":
        raise RemapError("only overlap_policy='owned_only' is currently supported")
    cells = _normalize_owned_phase_cells("owned_liq_cells_local", owned_liq_cells_local)
    mass_old, species_mass_old, enthalpy_old = _extract_local_phase_contents(
        old_contents_local=old_contents_local,
        phase="liquid",
        n_cells=int(cells.size),
    )
    old_faces = old_mesh.r_faces[int(cells[0]) : int(cells[-1]) + 2]
    new_faces = new_mesh.r_faces[int(cells[0]) : int(cells[-1]) + 2]
    overlap = _compute_overlap_matrix_spherical(old_faces, new_faces)
    new_mass, new_species_mass, new_enthalpy = _remap_phase_contents_from_overlap(
        old_mass=mass_old,
        old_species_mass=species_mass_old,
        old_enthalpy=enthalpy_old,
        old_cell_volumes=old_mesh.volumes[cells],
        overlap_matrix=overlap,
    )
    return {
        "mass": new_mass,
        "species_mass": new_species_mass,
        "enthalpy": new_enthalpy,
    }


def remap_gas_conservative_contents_local(
    *,
    old_mesh: Mesh1D,
    new_mesh: Mesh1D,
    old_contents_local,
    owned_gas_cells_local,
    overlap_policy: str = "owned_only",
) -> dict[str, np.ndarray]:
    """Remap one gas owned-cell slab without full-state gather."""

    if overlap_policy != "owned_only":
        raise RemapError("only overlap_policy='owned_only' is currently supported")
    cells = _normalize_owned_phase_cells("owned_gas_cells_local", owned_gas_cells_local)
    mass_old, species_mass_old, enthalpy_old = _extract_local_phase_contents(
        old_contents_local=old_contents_local,
        phase="gas",
        n_cells=int(cells.size),
    )
    gas_all_start = old_mesh.region_slices.gas_all.start
    old_faces = old_mesh.r_faces[gas_all_start + int(cells[0]) : gas_all_start + int(cells[-1]) + 2]
    new_faces = new_mesh.r_faces[new_mesh.region_slices.gas_all.start + int(cells[0]) : new_mesh.region_slices.gas_all.start + int(cells[-1]) + 2]
    overlap = _compute_overlap_matrix_spherical(old_faces, new_faces)
    gas_volumes_old = old_mesh.volumes[old_mesh.region_slices.gas_all][cells]
    new_mass, new_species_mass, new_enthalpy = _remap_phase_contents_from_overlap(
        old_mass=mass_old,
        old_species_mass=species_mass_old,
        old_enthalpy=enthalpy_old,
        old_cell_volumes=gas_volumes_old,
        overlap_matrix=overlap,
    )
    return {
        "mass": new_mass,
        "species_mass": new_species_mass,
        "enthalpy": new_enthalpy,
    }


__all__ = [
    "RemapError",
    "build_old_contents_on_current_geometry",
    "build_old_state_on_current_geometry",
    "build_transfer_state_on_new_geometry",
    "remap_gas_conservative_contents_local",
    "remap_liquid_conservative_contents_local",
    "summarize_remap_diagnostics",
    "summarize_transfer_diagnostics",
]
