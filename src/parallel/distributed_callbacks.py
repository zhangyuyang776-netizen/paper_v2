from __future__ import annotations

"""Transition distributed callback factories for multi-rank solver entry.

This module only builds distributed-safe callback bundles. It does not own
physics assembly, recovery, remap, or DM lifecycle logic.
"""

import os
import sys
from typing import Any

import numpy as np

from assembly.jacobian_global import (
    GlobalJacobianFDOptions,
    assemble_and_insert_distributed_fd_jacobian,
)
from assembly.jacobian_pattern import build_jacobian_pattern
from assembly.residual_global import (
    assemble_global_residual_from_local_view,
    build_all_local_residual_arrays,
)
from core.state_pack import apply_trial_vector_to_state
from parallel.local_state import (
    gather_layout_vector_from_owned_local_chunk,
    trial_local_state_view_from_owned_local_chunk,
)
from physics.interface_face import build_interface_face_package
from physics.radius_update import build_radius_update_package
from physics.velocity_recovery import build_velocity_recovery_package
from properties.aggregator import build_bulk_props


class DistributedCallbackError(RuntimeError):
    """Raised when distributed callback factory inputs are incomplete or inconsistent."""


def _mpi_trace_enabled() -> bool:
    value = os.environ.get("PAPER_V1_MPI_TRACE", "")
    return value.strip().lower() in {"1", "true", "yes", "on", "debug"}


def _comm_rank(comm: object) -> int | None:
    for attr in ("Get_rank", "getRank"):
        fn = getattr(comm, attr, None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                continue
    rank = getattr(comm, "rank", None)
    return None if rank is None else int(rank)


def _mpi_trace(comm: object, tag: str, **payload: object) -> None:
    if not _mpi_trace_enabled():
        return
    rank = _comm_rank(comm)
    parts = [f"[MPI_TRACE][rank={rank if rank is not None else '?'}] {tag}"]
    for key, value in payload.items():
        parts.append(f"{key}={value}")
    print(" ".join(parts), file=sys.stderr, flush=True)


def _any_rank_failed(comm: object, *, local_failed: bool) -> bool:
    allreduce_upper = getattr(comm, "Allreduce", None)
    if callable(allreduce_upper):
        try:
            from mpi4py import MPI

            send = np.asarray([1 if local_failed else 0], dtype=np.int32)
            recv = np.zeros(1, dtype=np.int32)
            allreduce_upper(send, recv, op=MPI.SUM)
            return bool(int(recv[0]) > 0)
        except Exception as exc:
            raise DistributedCallbackError(f"distributed residual failure-flag Allreduce failed: {exc}") from exc

    allreduce_lower = getattr(comm, "allreduce", None)
    if callable(allreduce_lower):
        try:
            total = allreduce_lower(int(local_failed))
        except Exception as exc:
            raise DistributedCallbackError(f"distributed residual failure-flag allreduce failed: {exc}") from exc
        return bool(int(total) > 0)

    allgather = getattr(comm, "allgather", None)
    if callable(allgather):
        try:
            gathered = allgather(int(local_failed))
        except Exception as exc:
            raise DistributedCallbackError(f"distributed residual failure-flag allgather failed: {exc}") from exc
        return any(int(flag) != 0 for flag in gathered)

    return bool(local_failed)


def _load_interface_contract_from_parallel_handles(parallel_handles: dict[str, object]) -> dict[str, object]:
    handles = dict(parallel_handles or {})
    contract = {
        "interface_visibility_mode": handles.get("interface_visibility_mode"),
        "interface_insert_owner_rank": handles.get("interface_insert_owner_rank"),
        "interface_n_local_expected": handles.get("interface_n_local_expected"),
    }
    missing = [name for name, value in contract.items() if value is None]
    if missing:
        raise DistributedCallbackError(
            "distributed callback factory requires interface contract entries: " + ", ".join(missing)
        )
    contract["interface_insert_owner_rank"] = int(contract["interface_insert_owner_rank"])
    contract["interface_n_local_expected"] = int(contract["interface_n_local_expected"])
    return contract


def _validate_callback_interface_view_against_contract(*, local_view: object, contract: dict[str, object]) -> None:
    if not bool(getattr(local_view, "interface_local_visible", False)):
        raise DistributedCallbackError("LocalStateView must expose an all-rank visible interface view")
    local_size = int(getattr(local_view, "interface_local_size", -1))
    expected_local = int(contract["interface_n_local_expected"])
    if local_size != expected_local:
        raise DistributedCallbackError(
            f"LocalStateView.interface_local_size mismatch: expected={expected_local}, actual={local_size}"
        )
    if int(getattr(local_view, "interface_insert_owner_rank", -1)) != int(contract["interface_insert_owner_rank"]):
        raise DistributedCallbackError("LocalStateView.interface_insert_owner_rank must match interface contract")
    interface_values = np.asarray(getattr(local_view, "if_array_view", np.empty(0)), dtype=np.float64)
    if interface_values.ndim != 1 or interface_values.shape[0] != expected_local:
        raise DistributedCallbackError(
            "LocalStateView.if_array_view must be one-dimensional and match interface_n_local_expected"
        )


def _require_parallel_callback_inputs(
    *,
    state_init: object,
    reference_record_current_mesh: object,
    mesh: object,
    layout: object,
    species_maps: object,
    run_cfg: object,
    liquid_thermo: object,
    gas_thermo: object,
    control_surface_metrics: object,
    farfield_bc: object,
    residual_ownership: object,
    jacobian_ownership: object,
    parallel_handles: dict[str, object],
) -> None:
    if not isinstance(parallel_handles, dict):
        raise DistributedCallbackError("parallel_handles must be a dict")
    required_parallel = (
        "comm",
        "ownership_range",
        "ownership_ranges",
        "petsc_to_layout",
        "layout_to_petsc",
    )
    missing_parallel = [name for name in required_parallel if parallel_handles.get(name) is None]
    if missing_parallel:
        raise DistributedCallbackError(
            "parallel callback factory requires parallel_handles entries: " + ", ".join(missing_parallel)
        )
    total_size = getattr(layout, "total_size", None)
    if total_size is None or int(total_size) <= 0:
        raise DistributedCallbackError("layout.total_size must be a positive integer")
    required_objects = {
        "state_init": state_init,
        "reference_record_current_mesh": reference_record_current_mesh,
        "mesh": mesh,
        "layout": layout,
        "species_maps": species_maps,
        "run_cfg": run_cfg,
        "liquid_thermo": liquid_thermo,
        "gas_thermo": gas_thermo,
        "control_surface_metrics": control_surface_metrics,
        "farfield_bc": farfield_bc,
        "residual_ownership": residual_ownership,
        "jacobian_ownership": jacobian_ownership,
    }
    missing_required = [name for name, value in required_objects.items() if value is None]
    if missing_required:
        raise DistributedCallbackError(
            "distributed callback factory is missing required inputs: " + ", ".join(missing_required)
        )
    _load_interface_contract_from_parallel_handles(parallel_handles)


def _coerce_owned_local_chunk_from_state_vec(state_vec: object) -> np.ndarray:
    get_array = getattr(state_vec, "getArray", None)
    if callable(get_array):
        for kwargs in ({"readonly": True}, {}):
            try:
                return np.asarray(get_array(**kwargs), dtype=np.float64)
            except TypeError:
                continue
    return np.asarray(state_vec, dtype=np.float64)


def _global_result_to_owned_local_chunk(
    *,
    result: object,
    parallel_handles: dict[str, object],
) -> np.ndarray:
    handles = dict(parallel_handles or {})
    rows_global = np.asarray(getattr(result, "rows_global"), dtype=np.int64)
    values = np.asarray(getattr(result, "values"), dtype=np.float64)
    layout_to_petsc = np.asarray(handles.get("layout_to_petsc"), dtype=np.int64)
    ownership_range = handles.get("ownership_range")
    comm = handles.get("comm")
    if ownership_range is None:
        raise DistributedCallbackError("parallel_handles.ownership_range is required for local residual chunk assembly")
    if rows_global.shape != values.shape:
        raise DistributedCallbackError("distributed residual rows_global and values must have matching shapes")
    _mpi_trace(
        comm,
        "residual_local_chunk_begin",
        row_count=int(rows_global.size),
        ownership_range=ownership_range,
    )
    rstart, rend = (int(v) for v in ownership_range)
    n_global = int(layout_to_petsc.shape[0])
    local_full = np.zeros(n_global, dtype=np.float64)
    local_counts = np.zeros(n_global, dtype=np.int32)
    for row_global, value in zip(rows_global.tolist(), values.tolist()):
        petsc_index = int(layout_to_petsc[int(row_global)])
        if local_counts[petsc_index]:
            if not np.isclose(local_full[petsc_index], float(value), rtol=0.0, atol=1.0e-12):
                raise DistributedCallbackError(
                    "distributed residual assembly produced conflicting duplicate values on one rank: "
                    f"row_global={int(row_global)}, petsc_index={petsc_index}, "
                    f"existing={local_full[petsc_index]}, new={float(value)}"
                )
            continue
        local_full[petsc_index] = float(value)
        local_counts[petsc_index] = 1

    global_full = np.array(local_full, copy=True)
    global_counts = np.array(local_counts, copy=True)
    allreduce_upper = getattr(comm, "Allreduce", None)
    if callable(allreduce_upper):
        try:
            from mpi4py import MPI

            _mpi_trace(comm, "residual_local_chunk_before_allreduce", n_global=n_global)
            allreduce_upper(local_full, global_full, op=MPI.SUM)
            allreduce_upper(local_counts, global_counts, op=MPI.SUM)
            _mpi_trace(
                comm,
                "residual_local_chunk_after_allreduce",
                local_nonzero=int(np.count_nonzero(local_counts)),
                global_nonzero=int(np.count_nonzero(global_counts)),
            )
        except Exception as exc:
            raise DistributedCallbackError(f"dense distributed residual Allreduce failed: {exc}") from exc
    else:
        allgather = getattr(comm, "allgather", None)
        if callable(allgather):
            _mpi_trace(comm, "residual_local_chunk_before_allgather_fallback", n_global=n_global)
            full_pieces = [np.asarray(piece, dtype=np.float64) for piece in allgather(local_full)]
            count_pieces = [np.asarray(piece, dtype=np.int32) for piece in allgather(local_counts)]
            global_full = np.sum(full_pieces, axis=0, dtype=np.float64)
            global_counts = np.sum(count_pieces, axis=0, dtype=np.int32)
            _mpi_trace(
                comm,
                "residual_local_chunk_after_allgather_fallback",
                gathered=len(full_pieces),
                global_nonzero=int(np.count_nonzero(global_counts)),
            )

    local_counts_owned = global_counts[rstart:rend]
    if np.any(local_counts_owned > 1):
        dup_indices = np.nonzero(local_counts_owned > 1)[0]
        sample = [int(rstart + idx) for idx in dup_indices[:8].tolist()]
        raise DistributedCallbackError(
            "distributed residual assembly produced duplicate ownership for PETSc rows: "
            f"duplicate_petsc_rows={sample}"
        )
    owned = np.asarray(global_full[rstart:rend], dtype=np.float64)
    _mpi_trace(
        comm,
        "residual_local_chunk_end",
        owned_size=int(owned.size),
        owned_nonzero=int(np.count_nonzero(owned)),
    )
    return owned


def build_distributed_inner_callbacks(
    *,
    state_init: object,
    reference_record_current_mesh: object,
    mesh: object,
    layout: object,
    species_maps: object,
    run_cfg: object,
    liquid_thermo: object,
    gas_thermo: object,
    equilibrium_model: object | None,
    control_surface_metrics: object,
    farfield_bc: object,
    residual_ownership: object,
    jacobian_ownership: object,
    parallel_handles: dict[str, object],
    jacobian_pattern: object | None = None,
    global_jacobian_fd_options: object | None = None,
) -> dict[str, object]:
    """Build distributed-safe solver callbacks via local ghosted trial views."""

    _require_parallel_callback_inputs(
        state_init=state_init,
        reference_record_current_mesh=reference_record_current_mesh,
        mesh=mesh,
        layout=layout,
        species_maps=species_maps,
        run_cfg=run_cfg,
        liquid_thermo=liquid_thermo,
        gas_thermo=gas_thermo,
        control_surface_metrics=control_surface_metrics,
        farfield_bc=farfield_bc,
        residual_ownership=residual_ownership,
        jacobian_ownership=jacobian_ownership,
        parallel_handles=parallel_handles,
    )

    pattern = jacobian_pattern
    if pattern is None:
        pattern = build_jacobian_pattern(mesh=mesh, layout=layout, species_maps=species_maps)
    fd_options = (
        global_jacobian_fd_options
        if global_jacobian_fd_options is not None
        else GlobalJacobianFDOptions()
    )
    interface_contract = _load_interface_contract_from_parallel_handles(parallel_handles)

    def _with_validated_local_view(u_trial_local_owned: np.ndarray):
        return trial_local_state_view_from_owned_local_chunk(
            local_owned_chunk=np.asarray(u_trial_local_owned, dtype=np.float64),
            parallel_handles=parallel_handles,
        )

    def _assemble_global_residual_from_layout_vector(u_trial_local_owned: np.ndarray):
        with _with_validated_local_view(u_trial_local_owned) as local_view:
            _validate_callback_interface_view_against_contract(
                local_view=local_view,
                contract=interface_contract,
            )
            return assemble_global_residual_from_local_view(
                local_view=local_view,
                reference_record_current_mesh=reference_record_current_mesh,
                mesh=mesh,
                layout=layout,
                species_maps=species_maps,
                residual_ownership=residual_ownership,
                run_cfg=run_cfg,
                liquid_thermo=liquid_thermo,
                gas_thermo=gas_thermo,
                equilibrium_model=equilibrium_model,
                control_surface_metrics=control_surface_metrics,
                farfield_bc=farfield_bc,
            )

    def _assemble_owned_local_residual_from_owned_chunk(u_trial_local_owned: np.ndarray) -> np.ndarray:
        comm = parallel_handles.get("comm")
        _mpi_trace(comm, "assemble_owned_local_residual_enter", local_size=int(np.asarray(u_trial_local_owned).size))
        local_exc: BaseException | None = None
        result = None
        try:
            result = _assemble_global_residual_from_layout_vector(u_trial_local_owned)
        except BaseException as exc:
            local_exc = exc
            _mpi_trace(
                comm,
                "assemble_owned_local_residual_local_exception",
                exc_type=type(exc).__name__,
                message=str(exc),
            )
        any_failed = _any_rank_failed(comm, local_failed=local_exc is not None)
        _mpi_trace(
            comm,
            "assemble_owned_local_residual_after_failure_sync",
            local_failed=int(local_exc is not None),
            any_failed=int(any_failed),
        )
        if any_failed:
            if local_exc is not None:
                raise local_exc
            raise DistributedCallbackError(
                "distributed residual local assembly failed on another rank before residual redistribution"
            )
        assert result is not None
        return _global_result_to_owned_local_chunk(result=result, parallel_handles=parallel_handles)

    def _build_all_residual_blocks_from_layout_vector(u_trial_local_owned: np.ndarray):
        result = _assemble_global_residual_from_layout_vector(u_trial_local_owned)
        return result.liquid, result.interface, result.gas

    def _build_all_local_residual_arrays_from_owned_chunk(u_trial_local_owned: np.ndarray):
        with _with_validated_local_view(u_trial_local_owned) as local_view:
            _validate_callback_interface_view_against_contract(
                local_view=local_view,
                contract=interface_contract,
            )
            return build_all_local_residual_arrays(
                local_view=local_view,
                reference_record_current_mesh=reference_record_current_mesh,
                mesh=mesh,
                layout=layout,
                species_maps=species_maps,
                run_cfg=run_cfg,
                liquid_thermo=liquid_thermo,
                gas_thermo=gas_thermo,
                equilibrium_model=equilibrium_model,
                control_surface_metrics=control_surface_metrics,
                farfield_bc=farfield_bc,
                residual_ownership=residual_ownership,
            )

    def _evaluate_global_residual_from_owned_chunk(u_trial_local_owned: np.ndarray):
        return _assemble_global_residual_from_layout_vector(u_trial_local_owned)

    def _distributed_jacobian_inserter(*, u_trial_layout: np.ndarray, mat: object, PETSc: object):
        return assemble_and_insert_distributed_fd_jacobian(
            u_trial_local_owned=np.asarray(u_trial_layout, dtype=np.float64),
            layout=layout,
            mesh=mesh,
            species_maps=species_maps,
            ownership=jacobian_ownership,
            parallel_handles=parallel_handles,
            pattern=pattern,
            build_all_local_residual_arrays_from_owned_chunk=_build_all_local_residual_arrays_from_owned_chunk,
            evaluate_global_residual_from_owned_chunk=_evaluate_global_residual_from_owned_chunk,
            mat=mat,
            PETSc=PETSc,
            fd_options=fd_options,
            zero_before_insert=True,
            assembly_flush=True,
        )

    def _distributed_dot_a_phys_getter(*, ctx: object, state_vec: object, residual_cache: object) -> float:
        _ = (ctx, residual_cache)
        _mpi_trace(parallel_handles.get("comm"), "dot_a_phys_getter_enter")
        u_trial_local_owned = _coerce_owned_local_chunk_from_state_vec(state_vec)
        u_layout = gather_layout_vector_from_owned_local_chunk(
            local_owned_chunk=np.asarray(u_trial_local_owned, dtype=np.float64),
            parallel_handles=parallel_handles,
        )
        state_trial = apply_trial_vector_to_state(
            base_state=state_init,
            vec_trial=u_layout,
            layout=layout,
            species_maps=species_maps,
        )
        props_trial = build_bulk_props(
            state=state_trial,
            grid=mesh,
            liquid_thermo=liquid_thermo,
            gas_thermo=gas_thermo,
            gas_pressure=float(run_cfg.pressure),
        )
        state_with_props = state_trial.copy_shallow()
        state_with_props.rho_l = props_trial.rho_l.copy()
        state_with_props.rho_g = props_trial.rho_g.copy()
        state_with_props.hl = props_trial.h_l.copy()
        state_with_props.hg = props_trial.h_g.copy()
        iface_face_pkg = build_interface_face_package(
            run_cfg=run_cfg,
            mesh=mesh,
            state=state_with_props,
            gas_props=gas_thermo,
            liquid_props=liquid_thermo,
            equilibrium_model=equilibrium_model,
            dot_a_frozen=float(reference_record_current_mesh.geometry.dot_a),
        )
        v_c_faces = np.asarray(control_surface_metrics.v_c_faces, dtype=np.float64)
        vel_pkg = build_velocity_recovery_package(
            mesh=mesh,
            state=state_with_props,
            old_mass_on_current_geometry=reference_record_current_mesh,
            iface_pkg=iface_face_pkg,
            vc_face_liq=v_c_faces[: mesh.n_liq + 1],
            vc_face_gas=v_c_faces[mesh.interface_face_index :],
            dt=float(reference_record_current_mesh.geometry.dt),
        )
        dot_a_phys = float(build_radius_update_package(iface_face_pkg, vel_pkg).dot_a_phys)
        _mpi_trace(parallel_handles.get("comm"), "dot_a_phys_getter_exit", dot_a_phys=dot_a_phys)
        return dot_a_phys

    return {
        "assemble_global_residual_from_layout_vector": _assemble_global_residual_from_layout_vector,
        "assemble_owned_local_residual_from_owned_chunk": _assemble_owned_local_residual_from_owned_chunk,
        "build_all_residual_blocks_from_layout_vector": _build_all_residual_blocks_from_layout_vector,
        "assemble_and_insert_global_jacobian": _distributed_jacobian_inserter,
        "dot_a_phys_getter": _distributed_dot_a_phys_getter,
        "distributed_callback_mode": "local_ghosted_owned_rows",
        "interface_visibility_mode": str(interface_contract["interface_visibility_mode"]),
        "interface_insert_owner_rank": int(interface_contract["interface_insert_owner_rank"]),
        "interface_n_local_expected": int(interface_contract["interface_n_local_expected"]),
        "callback_interface_view_source": "LocalStateView",
        "callback_interface_contract_source": "parallel_handles",
        "jacobian_pattern": pattern,
        "global_jacobian_fd_options": fd_options,
    }


__all__ = [
    "DistributedCallbackError",
    "build_distributed_inner_callbacks",
]
