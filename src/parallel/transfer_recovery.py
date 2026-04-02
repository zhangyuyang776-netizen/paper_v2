from __future__ import annotations

"""Distributed outer-transfer / recovery orchestration helpers.

This module owns the multi-rank mainline transfer/recovery path only. It does
not own DM lifecycle, solver callback construction, runtime logging, or
residual/Jacobian formulae.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from core.remap import (
    remap_gas_conservative_contents_local,
    remap_liquid_conservative_contents_local,
)
from core.state_pack import _closure_full_index, _reconstruct_full_from_reduced
from core.state_recovery import (
    query_gas_density_required,
    query_liquid_density_required,
    recover_gas_state_local_from_contents,
    recover_liquid_state_local_from_contents,
)
from parallel.local_state import (
    LocalStateError,
    create_distributed_vec_from_owned_local_chunk,
    local_state_view,
    trial_local_state_view_from_owned_local_chunk,
)


class DistributedTransferRecoveryError(RuntimeError):
    """Raised when distributed outer-transfer / recovery cannot be completed safely."""


@dataclass(slots=True)
class DistributedStateSeed:
    kind: str
    geometry: object
    mesh: object
    layout: object
    state_seed_local_liq: object
    state_seed_local_gas: object
    interface_values_local: object | None
    diagnostics: dict[str, object]
    interface_visibility_mode: str | None = None
    interface_insert_owner_rank: int | None = None
    interface_local_size: int | None = None


@dataclass(slots=True)
class DistributedTransferRecord:
    geometry: object
    mesh: object
    layout: object
    contents_local_liq: object
    contents_local_gas: object
    state_seed_local_liq: object
    state_seed_local_gas: object
    u_guess_vec: object | None
    source_outer_iter_index: int | None
    diagnostics: dict[str, object]
    interface_visibility_mode: str | None = None
    interface_insert_owner_rank: int | None = None
    interface_local_size: int | None = None
    state: object | None = None
    contents: object | None = None
    identity_transfer: bool = False


def _comm_allgather(comm: object, payload: object) -> list[object]:
    if comm is None:
        return [payload]
    to_mpi4py = getattr(comm, "tompi4py", None)
    if callable(to_mpi4py):
        return list(to_mpi4py().allgather(payload))
    allgather = getattr(comm, "allgather", None)
    if callable(allgather):
        return list(allgather(payload))
    return [payload]


def _load_interface_contract_from_parallel_handles(parallel_handles: dict[str, object]) -> dict[str, object]:
    handles = dict(parallel_handles or {})
    contract = {
        "interface_visibility_mode": handles.get("interface_visibility_mode"),
        "interface_insert_owner_rank": handles.get("interface_insert_owner_rank"),
        "interface_n_local_expected": handles.get("interface_n_local_expected"),
    }
    missing = [name for name, value in contract.items() if value is None]
    if missing:
        raise DistributedTransferRecoveryError(
            "distributed transfer/recovery requires interface contract entries: " + ", ".join(missing)
        )
    contract["interface_insert_owner_rank"] = int(contract["interface_insert_owner_rank"])
    contract["interface_n_local_expected"] = int(contract["interface_n_local_expected"])
    return contract


def _object_interface_contract(obj: object) -> dict[str, object]:
    diagnostics = getattr(obj, "diagnostics", None)
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    return {
        "interface_visibility_mode": getattr(obj, "interface_visibility_mode", diagnostics.get("interface_visibility_mode")),
        "interface_insert_owner_rank": getattr(obj, "interface_insert_owner_rank", diagnostics.get("interface_insert_owner_rank")),
        "interface_n_local_expected": getattr(obj, "interface_local_size", diagnostics.get("interface_local_size")),
    }


def _validate_seed_interface_contract_and_shape(
    state_seed: DistributedStateSeed,
    *,
    expected_contract: dict[str, object] | None = None,
) -> None:
    contract = _object_interface_contract(state_seed)
    missing = [name for name, value in contract.items() if value is None]
    if missing:
        raise ValueError(
            "distributed state seed must carry complete interface contract metadata: " + ", ".join(missing)
        )
    if str(contract["interface_visibility_mode"]) != "redundant_all_ranks":
        raise ValueError("distributed state seed must use interface_visibility_mode='redundant_all_ranks'")
    values = getattr(state_seed, "interface_values_local", None)
    if values is None:
        raise ValueError("distributed state seed must provide all-rank visible interface_values_local")
    values_arr = np.asarray(values, dtype=np.float64)
    if values_arr.ndim != 1:
        raise ValueError("distributed state seed interface_values_local must be one-dimensional")
    expected_local = int(contract["interface_n_local_expected"])
    if values_arr.shape[0] != expected_local:
        raise ValueError(
            "distributed state seed interface local size mismatch: "
            f"expected={expected_local}, actual={values_arr.shape[0]}"
        )
    if expected_contract is not None:
        for key, expected in expected_contract.items():
            if key not in contract:
                continue
            if contract[key] != expected:
                raise ValueError(
                    f"distributed state seed {key} mismatch: expected={expected!r}, actual={contract[key]!r}"
                )


def _validate_transfer_state_interface_contract_and_shape(
    transfer_record: DistributedTransferRecord,
    *,
    expected_contract: dict[str, object] | None = None,
) -> None:
    contract = _object_interface_contract(transfer_record)
    missing = [name for name, value in contract.items() if value is None]
    if missing:
        raise ValueError(
            "distributed transfer record must carry complete interface contract metadata: " + ", ".join(missing)
        )
    state = getattr(transfer_record, "state", None)
    if not isinstance(state, DistributedStateSeed):
        raise ValueError("distributed transfer record must carry a DistributedStateSeed state")
    _validate_seed_interface_contract_and_shape(state, expected_contract=expected_contract or contract)


def _validate_materialized_interface_value_consistency(
    *,
    interface_values_local: np.ndarray,
    parallel_handles: dict[str, object],
) -> None:
    contract = _load_interface_contract_from_parallel_handles(parallel_handles)
    comm = dict(parallel_handles or {}).get("comm")
    local_arr = np.asarray(interface_values_local, dtype=np.float64)
    gathered = _comm_allgather(comm, np.array(local_arr, dtype=np.float64, copy=True))
    expected_local = int(contract["interface_n_local_expected"])
    for rank, values in enumerate(gathered):
        values_arr = np.asarray(values, dtype=np.float64)
        if values_arr.ndim != 1 or values_arr.shape[0] != expected_local:
            raise DistributedTransferRecoveryError(
                "materialized interface values must match interface_n_local_expected on every rank"
            )
        if not np.allclose(values_arr, local_arr):
            raise DistributedTransferRecoveryError(
                "same-source materialized interface values must agree across ranks; "
                f"first_mismatch_rank={int(rank)}"
            )


def _vec_local_chunk(vec: object) -> np.ndarray:
    if hasattr(vec, "getArray"):
        try:
            return np.array(vec.getArray(readonly=True), dtype=np.float64, copy=True)
        except TypeError:
            return np.array(vec.getArray(), dtype=np.float64, copy=True)
    if hasattr(vec, "array"):
        return np.array(getattr(vec, "array"), dtype=np.float64, copy=True)
    return np.asarray(vec, dtype=np.float64).copy()


@contextmanager
def _previous_inner_local_view(*, previous_inner_result: object, parallel_handles: dict[str, object]):
    solution_vec = getattr(previous_inner_result, "solution_vec", None)
    if solution_vec is None:
        solution_vec = getattr(previous_inner_result, "state_vec", None)
    if solution_vec is None:
        raise DistributedTransferRecoveryError(
            "previous_inner_result must provide solution_vec or state_vec"
        )
    dm_mgr = dict(parallel_handles or {}).get("dm_manager")
    if dm_mgr is not None and hasattr(solution_vec, "getArray"):
        try:
            with local_state_view(dm_mgr, solution_vec) as view:
                yield view
                return
        except LocalStateError:
            pass
    with trial_local_state_view_from_owned_local_chunk(
        local_owned_chunk=_vec_local_chunk(solution_vec),
        parallel_handles=parallel_handles,
    ) as view:
        yield view


def _reconstruct_phase_full_rows(
    *,
    reduced_rows: np.ndarray,
    reduced_to_full: np.ndarray,
    closure_full_index: int | None,
    n_full: int,
) -> np.ndarray:
    full_rows = np.zeros((reduced_rows.shape[0], n_full), dtype=np.float64)
    for i_row in range(reduced_rows.shape[0]):
        full_rows[i_row, :] = _reconstruct_full_from_reduced(
            reduced_rows[i_row, :],
            reduced_to_full,
            n_full,
            closure_full_index,
        )
    return full_rows


def _extract_owned_liquid_state(local_view, *, species_maps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    owned = local_view.liq.array_view[local_view.liq.owned_local_slice, :]
    Tl = np.asarray(owned[:, 0], dtype=np.float64)
    Yl_red = np.asarray(owned[:, 1 : 1 + species_maps.n_liq_red], dtype=np.float64)
    closure = _closure_full_index(species_maps.liq_full_names, species_maps.liq_closure_name)
    Yl_full = _reconstruct_phase_full_rows(
        reduced_rows=Yl_red,
        reduced_to_full=species_maps.liq_reduced_to_full,
        closure_full_index=closure,
        n_full=species_maps.n_liq_full,
    )
    owned_cells = np.arange(int(local_view.liq.xs), int(local_view.liq.xs + local_view.liq.xm), dtype=np.int64)
    return owned_cells, Tl, Yl_full


def _extract_owned_gas_state(local_view, *, species_maps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    owned = local_view.gas.array_view[local_view.gas.owned_local_slice, :]
    Tg = np.asarray(owned[:, 0], dtype=np.float64)
    Yg_red = np.asarray(owned[:, 1 : 1 + species_maps.n_gas_red], dtype=np.float64)
    closure = _closure_full_index(species_maps.gas_full_names, species_maps.gas_closure_name)
    Yg_full = _reconstruct_phase_full_rows(
        reduced_rows=Yg_red,
        reduced_to_full=species_maps.gas_reduced_to_full,
        closure_full_index=closure,
        n_full=species_maps.n_gas_full,
    )
    owned_cells = np.arange(int(local_view.gas.xs), int(local_view.gas.xs + local_view.gas.xm), dtype=np.int64)
    return owned_cells, Tg, Yg_full


def _build_local_conservative_contents(
    *,
    mesh,
    species_maps,
    liquid_thermo,
    gas_thermo,
    gas_pressure: float,
    local_view,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    liq_cells, Tl, Yl_full = _extract_owned_liquid_state(local_view, species_maps=species_maps)
    gas_cells, Tg, Yg_full = _extract_owned_gas_state(local_view, species_maps=species_maps)

    liq_volumes = np.asarray(mesh.volumes[mesh.region_slices.liq], dtype=np.float64)[liq_cells]
    gas_volumes = np.asarray(mesh.volumes[mesh.region_slices.gas_all], dtype=np.float64)[gas_cells]

    rho_l = np.array(
        [query_liquid_density_required(liquid_thermo, T=float(Tl[i]), Y_full=Yl_full[i, :]) for i in range(Tl.size)],
        dtype=np.float64,
    )
    hl = np.array(
        [float(liquid_thermo.enthalpy_mass(float(Tl[i]), Yl_full[i, :])) for i in range(Tl.size)],
        dtype=np.float64,
    )
    rho_g = np.array(
        [
            query_gas_density_required(
                gas_thermo,
                T=float(Tg[i]),
                Y_full=Yg_full[i, :],
                gas_pressure=float(gas_pressure),
            )
            for i in range(Tg.size)
        ],
        dtype=np.float64,
    )
    hg = np.array(
        [
            float(gas_thermo.enthalpy_mass(float(Tg[i]), Yg_full[i, :], float(gas_pressure)))
            for i in range(Tg.size)
        ],
        dtype=np.float64,
    )

    liq_contents = {
        "mass": rho_l * liq_volumes,
        "species_mass": rho_l[:, None] * Yl_full * liq_volumes[:, None],
        "enthalpy": rho_l * hl * liq_volumes,
    }
    gas_contents = {
        "mass": rho_g * gas_volumes,
        "species_mass": rho_g[:, None] * Yg_full * gas_volumes[:, None],
        "enthalpy": rho_g * hg * gas_volumes,
    }
    return liq_contents, gas_contents, liq_cells, gas_cells


def _phase_local_mesh_from_global(mesh, *, phase_cells: np.ndarray, phase: str):
    if phase == "liquid":
        volumes = np.asarray(mesh.volumes[mesh.region_slices.liq], dtype=np.float64)[phase_cells]
    else:
        volumes = np.asarray(mesh.volumes[mesh.region_slices.gas_all], dtype=np.float64)[phase_cells]
    return SimpleNamespace(volumes=volumes)


def _write_layout_value_into_owned_chunk(
    *,
    owned_chunk: np.ndarray,
    layout_to_petsc: np.ndarray,
    rstart: int,
    rend: int,
    layout_index: int,
    value: float,
) -> None:
    petsc_index = int(layout_to_petsc[int(layout_index)])
    if rstart <= petsc_index < rend:
        owned_chunk[petsc_index - rstart] = float(value)


def build_distributed_u_guess_vec_from_local_state_seed(
    *,
    layout,
    species_maps,
    parallel_handles: dict[str, object],
    liq_cells_local: np.ndarray,
    gas_cells_local: np.ndarray,
    liq_seed: dict[str, np.ndarray],
    gas_seed: dict[str, np.ndarray],
    interface_values_local: np.ndarray | None,
) -> object:
    ownership_range = dict(parallel_handles or {}).get("ownership_range")
    layout_to_petsc_raw = dict(parallel_handles or {}).get("layout_to_petsc")
    template = dict(parallel_handles or {}).get("global_vec_template")
    if ownership_range is None or template is None or layout_to_petsc_raw is None:
        raise DistributedTransferRecoveryError(
            "parallel_handles.ownership_range, layout_to_petsc, and global_vec_template are required"
        )
    layout_to_petsc = np.asarray(layout_to_petsc_raw, dtype=np.int64)
    rstart, rend = (int(v) for v in ownership_range)
    owned_chunk = np.zeros(rend - rstart, dtype=np.float64)

    for local_idx, cell in enumerate(liq_cells_local.tolist()):
        _write_layout_value_into_owned_chunk(
            owned_chunk=owned_chunk,
            layout_to_petsc=layout_to_petsc,
            rstart=rstart,
            rend=rend,
            layout_index=layout.liq_temperature_index(int(cell)),
            value=float(liq_seed["Tl"][local_idx]),
        )
        for red_idx, full_idx in enumerate(np.asarray(species_maps.liq_reduced_to_full, dtype=np.int64).tolist()):
            _write_layout_value_into_owned_chunk(
                owned_chunk=owned_chunk,
                layout_to_petsc=layout_to_petsc,
                rstart=rstart,
                rend=rend,
                layout_index=layout.liq_species_slice_for_cell(int(cell)).start + red_idx,
                value=float(liq_seed["Yl_full"][local_idx, int(full_idx)]),
            )

    for local_idx, cell in enumerate(gas_cells_local.tolist()):
        _write_layout_value_into_owned_chunk(
            owned_chunk=owned_chunk,
            layout_to_petsc=layout_to_petsc,
            rstart=rstart,
            rend=rend,
            layout_index=layout.gas_temperature_index(int(cell)),
            value=float(gas_seed["Tg"][local_idx]),
        )
        for red_idx, full_idx in enumerate(np.asarray(species_maps.gas_reduced_to_full, dtype=np.int64).tolist()):
            _write_layout_value_into_owned_chunk(
                owned_chunk=owned_chunk,
                layout_to_petsc=layout_to_petsc,
                rstart=rstart,
                rend=rend,
                layout_index=layout.gas_species_slice_for_cell(int(cell)).start + red_idx,
                value=float(gas_seed["Yg_full"][local_idx, int(full_idx)]),
            )

    if interface_values_local is None:
        raise DistributedTransferRecoveryError(
            "distributed local state seed must provide all-rank visible interface_values_local"
        )
    if interface_values_local.ndim != 1:
        raise DistributedTransferRecoveryError("interface_values_local must be one-dimensional")
    if interface_values_local.shape[0] != int(layout.n_if_unknowns):
        raise DistributedTransferRecoveryError(
            "interface_values_local length must match layout.n_if_unknowns"
        )
    for offset, value in enumerate(interface_values_local.tolist()):
        _write_layout_value_into_owned_chunk(
            owned_chunk=owned_chunk,
            layout_to_petsc=layout_to_petsc,
            rstart=rstart,
            rend=rend,
            layout_index=layout.if_block.start + int(offset),
            value=float(value),
        )

    return create_distributed_vec_from_owned_local_chunk(
        local_owned_chunk=owned_chunk,
        template=template,
        parallel_handles=parallel_handles,
    )


def build_distributed_transfer_record_from_previous_inner_result(
    *,
    previous_inner_result: object,
    reference_record_current_mesh: object,
    old_mesh,
    new_mesh,
    new_geometry,
    layout_new,
    species_maps,
    recovery_config,
    liquid_thermo,
    gas_thermo,
    gas_pressure: float,
    parallel_handles: dict[str, object],
    outer_iter_index: int | None,
) -> DistributedTransferRecord:
    """Build the multi-rank outer-transfer record without mainline full gather."""

    if parallel_handles is None or dict(parallel_handles).get("dm_manager") is None:
        raise DistributedTransferRecoveryError("parallel_handles.dm_manager is required")
    interface_contract = _load_interface_contract_from_parallel_handles(parallel_handles)

    with _previous_inner_local_view(
        previous_inner_result=previous_inner_result,
        parallel_handles=parallel_handles,
    ) as local_view:
        local_interface_values = np.array(local_view.if_array_view, dtype=np.float64, copy=True)
        expected_local = int(interface_contract["interface_n_local_expected"])
        if local_interface_values.ndim != 1 or local_interface_values.shape[0] != expected_local:
            raise DistributedTransferRecoveryError(
                "local_state interface view must match interface_n_local_expected on every rank"
            )
        liq_contents_old, gas_contents_old, liq_cells_local, gas_cells_local = _build_local_conservative_contents(
            mesh=old_mesh,
            species_maps=species_maps,
            liquid_thermo=liquid_thermo,
            gas_thermo=gas_thermo,
            gas_pressure=gas_pressure,
            local_view=local_view,
        )
        liq_contents_new = remap_liquid_conservative_contents_local(
            old_mesh=old_mesh,
            new_mesh=new_mesh,
            old_contents_local=liq_contents_old,
            owned_liq_cells_local=liq_cells_local,
        )
        gas_contents_new = remap_gas_conservative_contents_local(
            old_mesh=old_mesh,
            new_mesh=new_mesh,
            old_contents_local=gas_contents_old,
            owned_gas_cells_local=gas_cells_local,
        )
        liq_seed = recover_liquid_state_local_from_contents(
            contents_local=liq_contents_new,
            mesh_local=_phase_local_mesh_from_global(new_mesh, phase_cells=liq_cells_local, phase="liquid"),
            species_maps=species_maps,
            recovery_config=recovery_config,
            liquid_thermo=liquid_thermo,
        )
        gas_seed = recover_gas_state_local_from_contents(
            contents_local=gas_contents_new,
            mesh_local=_phase_local_mesh_from_global(new_mesh, phase_cells=gas_cells_local, phase="gas"),
            species_maps=species_maps,
            recovery_config=recovery_config,
            gas_thermo=gas_thermo,
            gas_pressure=gas_pressure,
        )
        if int(local_view.interface_local_size) != expected_local:
            raise DistributedTransferRecoveryError(
                "local_state interface_local_size must match interface_n_local_expected"
            )
        if int(local_view.interface_insert_owner_rank) != int(interface_contract["interface_insert_owner_rank"]):
            raise DistributedTransferRecoveryError(
                "local_state interface_insert_owner_rank must match parallel interface contract"
            )
        interface_values_local = local_interface_values
        _validate_materialized_interface_value_consistency(
            interface_values_local=interface_values_local,
            parallel_handles=parallel_handles,
        )
        u_guess_vec = build_distributed_u_guess_vec_from_local_state_seed(
            layout=layout_new,
            species_maps=species_maps,
            parallel_handles=parallel_handles,
            liq_cells_local=liq_cells_local,
            gas_cells_local=gas_cells_local,
            liq_seed=liq_seed,
            gas_seed=gas_seed,
            interface_values_local=interface_values_local,
        )
        state_seed = DistributedStateSeed(
            kind="distributed_local_seed",
            geometry=new_geometry,
            mesh=new_mesh,
            layout=layout_new,
            state_seed_local_liq=liq_seed,
            state_seed_local_gas=gas_seed,
            interface_values_local=interface_values_local,
            interface_visibility_mode=str(interface_contract["interface_visibility_mode"]),
            interface_insert_owner_rank=int(interface_contract["interface_insert_owner_rank"]),
            interface_local_size=int(interface_contract["interface_n_local_expected"]),
            diagnostics={
                "transfer_recovery_mode": "distributed_local_conservative",
                "state_seed_kind": "distributed_local_seed",
                "interface_visibility_mode": str(interface_contract["interface_visibility_mode"]),
                "interface_insert_owner_rank": int(interface_contract["interface_insert_owner_rank"]),
                "interface_local_size": int(interface_contract["interface_n_local_expected"]),
                "interface_value_materialization": "same_source_scatter",
            },
        )
        _validate_seed_interface_contract_and_shape(state_seed, expected_contract=interface_contract)

    record = DistributedTransferRecord(
        geometry=new_geometry,
        mesh=new_mesh,
        layout=layout_new,
        contents_local_liq=liq_contents_new,
        contents_local_gas=gas_contents_new,
        state_seed_local_liq=liq_seed,
        state_seed_local_gas=gas_seed,
        u_guess_vec=u_guess_vec,
        source_outer_iter_index=None if outer_iter_index is None else int(outer_iter_index),
        diagnostics={
            "transfer_recovery_mode": "distributed_local_conservative",
            "state_seed_kind": "distributed_local_seed",
            "u_guess_vec_available": bool(u_guess_vec is not None),
            "n_owned_liq_cells_local": int(liq_cells_local.size),
            "n_owned_gas_cells_local": int(gas_cells_local.size),
            "reference_record_source": "distributed_outer_transfer",
            "interface_visibility_mode": str(interface_contract["interface_visibility_mode"]),
            "interface_insert_owner_rank": int(interface_contract["interface_insert_owner_rank"]),
            "interface_local_size": int(interface_contract["interface_n_local_expected"]),
            "interface_value_materialization": "same_source_scatter",
        },
        interface_visibility_mode=str(interface_contract["interface_visibility_mode"]),
        interface_insert_owner_rank=int(interface_contract["interface_insert_owner_rank"]),
        interface_local_size=int(interface_contract["interface_n_local_expected"]),
        state=state_seed,
        contents=None,
        identity_transfer=False,
    )
    _validate_transfer_state_interface_contract_and_shape(record, expected_contract=interface_contract)
    return record


__all__ = [
    "DistributedStateSeed",
    "DistributedTransferRecoveryError",
    "DistributedTransferRecord",
    "build_distributed_transfer_record_from_previous_inner_result",
    "build_distributed_u_guess_vec_from_local_state_seed",
]
