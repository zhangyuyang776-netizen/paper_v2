from __future__ import annotations

"""Distributed-safe export and validation of layout-driven PETSc fieldsplit IS."""

from dataclasses import dataclass
import numpy as np


class FieldSplitExportError(RuntimeError):
    """Raised when layout-driven fieldsplit export or validation fails."""


@dataclass(slots=True)
class FieldSplitISRecord:
    """One exported layout-driven fieldsplit with owned-count diagnostics."""

    name: str
    blocks: tuple[str, ...]
    policy: str
    is_obj: object
    global_index_count: int
    local_visible_count: int
    owned_index_count: int
    validation_mode: str = "owned_rows"


def _resolve_parallel_contract(
    *,
    parallel_handles: dict[str, object] | None = None,
    interface_visibility_mode: str | None = None,
    interface_insert_owner_rank: int | None = None,
    interface_n_local_expected: int | None = None,
    comm: object | None = None,
) -> dict[str, object]:
    handles = dict(parallel_handles or {})
    resolved_comm = comm if comm is not None else handles.get("comm")
    resolved_visibility = (
        interface_visibility_mode
        if interface_visibility_mode is not None
        else handles.get("interface_visibility_mode", "redundant_all_ranks")
    )
    resolved_owner = (
        interface_insert_owner_rank
        if interface_insert_owner_rank is not None
        else handles.get("interface_insert_owner_rank", handles.get("interface_owner_rank"))
    )
    resolved_local_expected = (
        interface_n_local_expected
        if interface_n_local_expected is not None
        else handles.get("interface_n_local_expected", handles.get("n_if_unknowns"))
    )
    return {
        "comm": resolved_comm,
        "interface_visibility_mode": None if resolved_visibility is None else str(resolved_visibility),
        "interface_insert_owner_rank": None if resolved_owner is None else int(resolved_owner),
        "interface_n_local_expected": None if resolved_local_expected is None else int(resolved_local_expected),
    }


def _interface_indices_for_all_ranks(*, layout: object, layout_to_petsc=None) -> tuple[int, ...]:
    if hasattr(layout, "interface_block_slice"):
        iface_slice = layout.interface_block_slice()
    else:
        iface_slice = getattr(layout, "if_block")
    indices = list(range(int(iface_slice.start), int(iface_slice.stop)))
    if layout_to_petsc is None:
        return tuple(indices)
    perm = np.asarray(layout_to_petsc, dtype=np.int64)
    return tuple(int(perm[idx]) for idx in indices)


def _comm_allgather(comm: object | None, payload: object) -> list[object]:
    if comm is None:
        return [payload]
    to_mpi4py = getattr(comm, "tompi4py", None)
    if callable(to_mpi4py):
        return list(to_mpi4py().allgather(payload))
    allgather = getattr(comm, "allgather", None)
    if callable(allgather):
        return list(allgather(payload))
    return [payload]


def _require_layout_fieldsplit_api(layout: object) -> None:
    for attr in ("default_fieldsplit_plan", "describe_fieldsplits", "build_is_petsc"):
        if not hasattr(layout, attr):
            raise FieldSplitExportError(f"layout missing required fieldsplit API: {attr}")


def _normalize_plan(plan: str | None) -> str:
    plan_name = "bulk_iface" if plan is None else str(plan).strip()
    if plan_name != "bulk_iface":
        raise FieldSplitExportError(f"unsupported fieldsplit plan: {plan_name}")
    return plan_name


def _owned_count_from_is(is_obj: object) -> int:
    get_local_size = getattr(is_obj, "getLocalSize", None)
    if callable(get_local_size):
        return int(get_local_size())
    get_indices = getattr(is_obj, "getIndices", None)
    if callable(get_indices):
        return len(tuple(get_indices()))
    indices = getattr(is_obj, "indices", None)
    if indices is not None:
        return len(tuple(indices))
    raise FieldSplitExportError("PETSc IS object does not expose local size information")


def export_fieldsplit_is(
    *,
    layout: object,
    PETSc: object,
    plan: str = "bulk_iface",
    ownership_range: tuple[int, int] | None = None,
    layout_to_petsc=None,
    parallel_handles: dict[str, object] | None = None,
    interface_visibility_mode: str | None = None,
    interface_insert_owner_rank: int | None = None,
    interface_n_local_expected: int | None = None,
) -> dict[str, object]:
    """Export layout-driven PETSc IS objects for the requested fieldsplit plan."""

    _require_layout_fieldsplit_api(layout)
    plan_name = _normalize_plan(plan)
    contract = _resolve_parallel_contract(
        parallel_handles=parallel_handles,
        interface_visibility_mode=interface_visibility_mode,
        interface_insert_owner_rank=interface_insert_owner_rank,
        interface_n_local_expected=interface_n_local_expected,
    )
    try:
        try:
            built = layout.build_is_petsc(
                PETSc=PETSc,
                plan=plan_name,
                ownership_range=ownership_range,
                layout_to_petsc=layout_to_petsc,
            )
        except TypeError:
            built = layout.build_is_petsc(
                PETSc=PETSc,
                plan=plan_name,
                ownership_range=ownership_range,
            )
        is_map = dict(built)
        if contract["interface_visibility_mode"] == "redundant_all_ranks":
            iface_indices = _interface_indices_for_all_ranks(
                layout=layout,
                layout_to_petsc=layout_to_petsc,
            )
            expected = contract["interface_n_local_expected"]
            if expected is not None and len(iface_indices) != int(expected):
                raise FieldSplitExportError(
                    "interface local visible width mismatch: "
                    f"len(iface_indices)={len(iface_indices)} != interface_n_local_expected={expected}"
                )
            petsc_int_type = np.dtype(getattr(PETSc, "IntType", np.int32)).type
            iface_indices_petsc = [int(v) for v in np.asarray(iface_indices, dtype=petsc_int_type).tolist()]
            is_map["iface"] = PETSc.IS().createGeneral(iface_indices_petsc)
        return is_map
    except Exception as exc:
        raise FieldSplitExportError(f"layout.build_is_petsc(...) failed: {exc}") from exc


def validate_fieldsplit_is_records(
    records: tuple[FieldSplitISRecord, ...],
    *,
    layout: object,
    plan: str = "bulk_iface",
    ownership_range: tuple[int, int] | None = None,
    parallel_handles: dict[str, object] | None = None,
) -> None:
    """Validate exported split names, counts, and iface/Rd invariants."""

    _ = ownership_range
    _require_layout_fieldsplit_api(layout)
    plan_name = _normalize_plan(plan)

    expected = tuple(layout.default_fieldsplit_plan(plan_name))
    expected_names = tuple(str(item["name"]) for item in expected)
    got_names = tuple(rec.name for rec in records)
    if got_names != expected_names:
        raise FieldSplitExportError(f"split name/order mismatch: expected {expected_names}, got {got_names}")

    desc_map = {str(item["name"]): dict(item) for item in tuple(layout.describe_fieldsplits(plan_name))}
    seen: set[str] = set()
    all_local_indices: set[int] = set()
    for rec in records:
        if rec.name in seen:
            raise FieldSplitExportError(f"duplicate split name: {rec.name}")
        seen.add(rec.name)
        if rec.name not in desc_map:
            raise FieldSplitExportError(f"missing layout description for split '{rec.name}'")
        if rec.name == "iface" and any(block.strip().lower() == "rd" for block in rec.blocks):
            raise FieldSplitExportError("iface split must not include Rd")

        expected_count = int(desc_map[rec.name]["index_count"])
        if rec.global_index_count != expected_count:
            raise FieldSplitExportError(
                f"global index count mismatch for split '{rec.name}': {rec.global_index_count} != {expected_count}"
            )
        if rec.owned_index_count < 0 or rec.owned_index_count > rec.global_index_count:
            raise FieldSplitExportError(
                f"invalid owned count for split '{rec.name}': {rec.owned_index_count}"
            )
        get_indices = getattr(rec.is_obj, "getIndices", None)
        local_indices = tuple(int(v) for v in get_indices()) if callable(get_indices) else ()
        overlap = all_local_indices.intersection(local_indices)
        if overlap:
            raise FieldSplitExportError(
                f"local split overlap detected for '{rec.name}': preview={tuple(sorted(overlap)[:10])}"
            )
        all_local_indices.update(local_indices)

    contract = _resolve_parallel_contract(parallel_handles=parallel_handles)
    if contract["interface_visibility_mode"] == "redundant_all_ranks":
        iface_record = next((rec for rec in records if rec.name == "iface"), None)
        if iface_record is None or iface_record.owned_index_count <= 0:
            raise FieldSplitExportError("iface split must be locally non-empty under redundant_all_ranks")


def build_fieldsplit_is_records(
    *,
    layout: object,
    PETSc: object,
    plan: str = "bulk_iface",
    ownership_range: tuple[int, int] | None = None,
    layout_to_petsc=None,
    parallel_handles: dict[str, object] | None = None,
    interface_visibility_mode: str | None = None,
    interface_insert_owner_rank: int | None = None,
    interface_n_local_expected: int | None = None,
) -> tuple[FieldSplitISRecord, ...]:
    """Build structured fieldsplit records from layout metadata and exported PETSc IS."""

    _require_layout_fieldsplit_api(layout)
    plan_name = _normalize_plan(plan)
    raw_plan = tuple(layout.default_fieldsplit_plan(plan_name))
    descriptions = {str(item["name"]): dict(item) for item in tuple(layout.describe_fieldsplits(plan_name))}
    is_map = export_fieldsplit_is(
        layout=layout,
        PETSc=PETSc,
        plan=plan_name,
        ownership_range=ownership_range,
        layout_to_petsc=layout_to_petsc,
        parallel_handles=parallel_handles,
        interface_visibility_mode=interface_visibility_mode,
        interface_insert_owner_rank=interface_insert_owner_rank,
        interface_n_local_expected=interface_n_local_expected,
    )

    records: list[FieldSplitISRecord] = []
    for item in raw_plan:
        name = str(item["name"])
        if name not in is_map:
            raise FieldSplitExportError(f"missing IS for split '{name}'")
        desc = descriptions.get(name)
        if desc is None:
            raise FieldSplitExportError(f"missing description for split '{name}'")
        records.append(
            FieldSplitISRecord(
                name=name,
                blocks=tuple(str(block) for block in tuple(item["blocks"])),
                policy=str(item["policy"]),
                is_obj=is_map[name],
                global_index_count=int(desc["index_count"]),
                local_visible_count=_owned_count_from_is(is_map[name]),
                owned_index_count=_owned_count_from_is(is_map[name]),
                validation_mode="iface_contract" if name == "iface" else "owned_rows",
            )
        )

    records_tuple = tuple(records)
    validate_fieldsplit_is_records(
        records_tuple,
        layout=layout,
        plan=plan_name,
        ownership_range=ownership_range,
        parallel_handles=parallel_handles,
    )
    return records_tuple


def build_fieldsplit_contract_diagnostics(
    *,
    records: tuple[FieldSplitISRecord, ...],
    parallel_handles: dict[str, object] | None = None,
    comm: object | None = None,
    interface_insert_owner_rank: int | None = None,
) -> dict[str, object]:
    contract = _resolve_parallel_contract(
        parallel_handles=parallel_handles,
        comm=comm,
        interface_insert_owner_rank=interface_insert_owner_rank,
    )
    local_sizes = {rec.name: int(rec.owned_index_count) for rec in records}
    gathered = _comm_allgather(contract["comm"], local_sizes)
    sizes_by_split: dict[str, tuple[int, ...]] = {}
    zero_ranks_by_split: dict[str, tuple[int, ...]] = {}
    for name in tuple(rec.name for rec in records):
        sizes = tuple(int(item.get(name, 0)) for item in gathered)
        sizes_by_split[name] = sizes
        zero_ranks_by_split[name] = tuple(rank for rank, value in enumerate(sizes) if value == 0)
    return {
        "interface_visibility_mode": contract["interface_visibility_mode"],
        "sizes_by_split": sizes_by_split,
        "zero_ranks_by_split": zero_ranks_by_split,
        "interface_insert_owner_rank": contract["interface_insert_owner_rank"],
        "interface_n_local_expected": contract["interface_n_local_expected"],
    }


def describe_owned_fieldsplits(
    *,
    layout: object,
    PETSc: object,
    plan: str = "bulk_iface",
    ownership_range: tuple[int, int] | None = None,
    layout_to_petsc=None,
    parallel_handles: dict[str, object] | None = None,
) -> tuple[dict[str, object], ...]:
    """Return per-split global and owned index counts for diagnostics."""

    records = build_fieldsplit_is_records(
        layout=layout,
        PETSc=PETSc,
        plan=plan,
        ownership_range=ownership_range,
        layout_to_petsc=layout_to_petsc,
        parallel_handles=parallel_handles,
    )
    return tuple(
        {
            "name": rec.name,
            "blocks": rec.blocks,
            "policy": rec.policy,
            "global_index_count": rec.global_index_count,
            "local_visible_count": rec.local_visible_count,
            "owned_index_count": rec.owned_index_count,
            "validation_mode": rec.validation_mode,
        }
        for rec in records
    )


def build_fieldsplit_handles(
    *,
    layout: object,
    PETSc: object,
    ownership_range: tuple[int, int] | None = None,
    plan: str = "bulk_iface",
    layout_to_petsc=None,
    parallel_handles: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a compact fieldsplit export bundle for diagnostics or future hooks."""

    plan_name = _normalize_plan(plan)
    is_map = export_fieldsplit_is(
        layout=layout,
        PETSc=PETSc,
        plan=plan_name,
        ownership_range=ownership_range,
        layout_to_petsc=layout_to_petsc,
        parallel_handles=parallel_handles,
    )
    records = build_fieldsplit_is_records(
        layout=layout,
        PETSc=PETSc,
        plan=plan_name,
        ownership_range=ownership_range,
        layout_to_petsc=layout_to_petsc,
        parallel_handles=parallel_handles,
    )
    contract_diag = build_fieldsplit_contract_diagnostics(
        records=records,
        parallel_handles=parallel_handles,
    )
    return {
        "fieldsplit_plan": plan_name,
        "fieldsplit_is_map": is_map,
        "fieldsplit_is_records": records,
        "fieldsplit_records": records,
        "fieldsplit_contract": contract_diag,
        "sizes_by_split": contract_diag["sizes_by_split"],
        "zero_ranks_by_split": contract_diag["zero_ranks_by_split"],
        **(
            {"interface_insert_owner_rank": contract_diag["interface_insert_owner_rank"]}
            if contract_diag.get("interface_insert_owner_rank") is not None
            else {}
        ),
        **(
            {"interface_n_local_expected": contract_diag["interface_n_local_expected"]}
            if contract_diag.get("interface_n_local_expected") is not None
            else {}
        ),
    }


def build_fieldsplit_specs_from_parallel(
    *,
    layout: object,
    PETSc: object,
    ownership_range: tuple[int, int] | None = None,
    plan: str = "bulk_iface",
    layout_to_petsc=None,
    parallel_handles: dict[str, object] | None = None,
) -> tuple[dict[str, object], ...]:
    """Return spec-like dictionaries without importing solver-internal dataclasses."""

    return tuple(
        {
            "name": rec.name,
            "blocks": rec.blocks,
            "policy": rec.policy,
            "is_obj": rec.is_obj,
            "index_count": rec.global_index_count,
            "local_visible_count": rec.local_visible_count,
            "owned_index_count": rec.owned_index_count,
            "validation_mode": rec.validation_mode,
        }
        for rec in build_fieldsplit_is_records(
            layout=layout,
            PETSc=PETSc,
            plan=plan,
            ownership_range=ownership_range,
            layout_to_petsc=layout_to_petsc,
            parallel_handles=parallel_handles,
        )
    )


__all__ = [
    "FieldSplitExportError",
    "FieldSplitISRecord",
    "build_fieldsplit_handles",
    "build_fieldsplit_is_records",
    "build_fieldsplit_contract_diagnostics",
    "build_fieldsplit_specs_from_parallel",
    "describe_owned_fieldsplits",
    "export_fieldsplit_is",
    "validate_fieldsplit_is_records",
]
