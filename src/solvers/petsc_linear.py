from __future__ import annotations

"""PETSc linear-layer configuration helpers for the fixed-geometry inner solve.

This module only configures KSP / PC / fieldsplit / Schur / sub-KSP structure.
It does not create SNES objects, assemble residuals/Jacobians, or touch outer
predictor-corrector / accept-reject logic.
"""

from dataclasses import dataclass, field, replace
import sys
import traceback
from typing import Any

from .nonlinear_context import NonlinearContext


def _get_petsc():
    """Import PETSc lazily so tests can run without petsc4py at import time."""

    try:
        from parallel.mpi_bootstrap import bootstrap_mpi_before_petsc
    except ImportError:
        bootstrap_mpi_before_petsc = None

    if bootstrap_mpi_before_petsc is not None:
        bootstrap_mpi_before_petsc()
    from petsc4py import PETSc

    return PETSc


@dataclass(slots=True, kw_only=True)
class FieldSplitSpec:
    """One layout-derived fieldsplit definition consumed by PETSc PCFIELDSPLIT."""

    name: str
    blocks: tuple[str, ...]
    policy: str
    is_obj: object | None = None
    index_count: int = 0
    local_indices: tuple[int, ...] = ()
    is_local_size: int | None = None
    is_global_size: int | None = None
    index_min: int | None = None
    index_max: int | None = None
    local_visible_count: int | None = None
    owned_index_count: int | None = None
    validation_mode: str = "owned_rows"


@dataclass(slots=True, kw_only=True)
class LinearConfigView:
    """Normalized linear-solver configuration view read from solver_inner_petsc."""

    ksp_type: str = "fgmres"
    pc_type: str = "fieldsplit"
    fieldsplit_scheme: str = "bulk_iface"
    fieldsplit_type: str = "schur"
    schur_fact_type: str = "full"
    schur_precondition: str = "a11"
    rtol: float = 1.0e-8
    atol: float = 1.0e-12
    max_it: int = 200
    restart: int = 50
    gmres_modified_gram_schmidt: bool = True
    gmres_preallocate: bool = True
    bulk_ksp_type: str = "fgmres"
    bulk_pc_type: str = "asm"
    bulk_sub_ksp_type: str = "preonly"
    bulk_sub_pc_type: str = "ilu"
    bulk_asm_overlap: int = 1
    iface_ksp_type: str = "preonly"
    iface_pc_type: str = "lu"


@dataclass(slots=True, kw_only=True)
class LinearPCDiagnostics:
    """Structured diagnostics emitted after configuring the PETSc linear layer."""

    ksp_type: str = ""
    pc_type: str = ""
    fieldsplit_type: str = ""
    schur_fact_type: str = ""
    schur_precondition: str = ""
    restart: int | None = None
    ew_enabled: bool | None = None
    splits: list[dict[str, object]] = field(default_factory=list)
    used_layout_build_is: bool = False
    preassembly_registered: bool = False
    post_assembly_setup_done: bool = False
    subksp_configured: bool = False
    from_options_applied: bool = False
    post_assembly_setup_source: str = ""
    meta: dict[str, object] = field(default_factory=dict)


def _get_nested(source: object, *path: str, default: object = None) -> object:
    current: object = source
    for key in path:
        if current is None:
            return default
        if isinstance(current, dict):
            if key not in current:
                return default
            current = current[key]
            continue
        if not hasattr(current, key):
            return default
        current = getattr(current, key)
    return current


def _to_float(name: str, value: object, default: float) -> float:
    if value is None:
        return float(default)
    number = float(value)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _to_positive_int(name: str, value: object, default: int) -> int:
    if value is None:
        return int(default)
    number = int(value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0")
    return number


def _to_nonnegative_int(name: str, value: object, default: int) -> int:
    if value is None:
        return int(default)
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _to_bool(value: object, default: bool) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _normalize_ksp_type(ksp_type: str) -> str:
    """Normalize and validate supported PETSc KSP types."""

    normalized = str(ksp_type).strip().lower()
    if normalized not in {"fgmres", "gmres", "preonly"}:
        raise ValueError(f"unsupported KSP type: {ksp_type}")
    return normalized


def _normalize_pc_type(pc_type: str) -> str:
    """Normalize and validate supported PETSc PC types."""

    normalized = str(pc_type).strip().lower()
    if normalized not in {"fieldsplit", "asm", "ilu", "lu", "jacobi", "none"}:
        raise ValueError(f"unsupported PC type: {pc_type}")
    return normalized


def _normalize_fieldsplit_type(fs_type: str) -> str:
    """Normalize and validate supported PETSc PCFIELDSPLIT coupling types."""

    normalized = str(fs_type).strip().lower()
    if normalized not in {"schur", "additive", "multiplicative", "symmetric_multiplicative"}:
        raise ValueError(f"unsupported fieldsplit type: {fs_type}")
    return normalized


def _normalize_fieldsplit_scheme(scheme: str) -> str:
    """Normalize and validate supported layout-driven fieldsplit schemes."""

    normalized = str(scheme).strip().lower()
    if normalized not in {"bulk_iface"}:
        raise ValueError(f"unsupported fieldsplit scheme: {scheme}")
    return normalized


def _normalize_schur_fact_type(fact_type: str) -> str:
    normalized = str(fact_type).strip().lower()
    if normalized not in {"diag", "lower", "upper", "full"}:
        raise ValueError(f"unsupported Schur fact type: {fact_type}")
    return normalized


def _normalize_schur_precondition(precondition: str) -> str:
    normalized = str(precondition).strip().lower()
    if normalized not in {"a11", "self", "selfp", "user"}:
        raise ValueError(f"unsupported Schur precondition: {precondition}")
    return normalized


def build_linear_config_view(ctx: NonlinearContext) -> LinearConfigView:
    """Read and normalize linear-layer configuration from the normalized solver config."""

    normalized_solver_cfg = _get_nested(ctx.cfg, "inner_solver", default=None)
    raw_solver_cfg = _get_nested(ctx.cfg, "solver_inner_petsc", default=None)
    if normalized_solver_cfg is None and raw_solver_cfg is None:
        raise ValueError("NonlinearContext.cfg must provide inner_solver or solver_inner_petsc")
    if normalized_solver_cfg is not None and raw_solver_cfg is not None and normalized_solver_cfg is not raw_solver_cfg:
        raise ValueError(
            "NonlinearContext.cfg must not provide conflicting inner_solver and solver_inner_petsc sources"
        )
    solver_cfg = normalized_solver_cfg if normalized_solver_cfg is not None else raw_solver_cfg

    fieldsplit_cfg = _get_nested(solver_cfg, "fieldsplit", default=None)
    bulk_cfg = _get_nested(fieldsplit_cfg, "bulk", default=None)
    iface_cfg = _get_nested(fieldsplit_cfg, "iface", default=None)

    return LinearConfigView(
        ksp_type=_normalize_ksp_type(str(_get_nested(solver_cfg, "ksp_type", default="fgmres"))),
        pc_type=_normalize_pc_type(str(_get_nested(solver_cfg, "pc_type", default="fieldsplit"))),
        fieldsplit_scheme=_normalize_fieldsplit_scheme(
            str(_get_nested(fieldsplit_cfg, "scheme", default="bulk_iface"))
        ),
        fieldsplit_type=_normalize_fieldsplit_type(str(_get_nested(fieldsplit_cfg, "type", default="schur"))),
        schur_fact_type=_normalize_schur_fact_type(
            str(_get_nested(fieldsplit_cfg, "schur_fact_type", default="full"))
        ),
        schur_precondition=_normalize_schur_precondition(
            str(_get_nested(fieldsplit_cfg, "schur_precondition", default="a11"))
        ),
        rtol=_to_float("ksp_rtol", _get_nested(solver_cfg, "ksp_rtol", default=None), 1.0e-8),
        atol=_to_float("ksp_atol", _get_nested(solver_cfg, "ksp_atol", default=None), 1.0e-12),
        max_it=_to_positive_int("ksp_max_it", _get_nested(solver_cfg, "ksp_max_it", default=None), 200),
        restart=_to_positive_int("restart", _get_nested(solver_cfg, "restart", default=None), 50),
        gmres_modified_gram_schmidt=_to_bool(
            _get_nested(solver_cfg, "gmres_modified_gram_schmidt", default=None), True
        ),
        gmres_preallocate=_to_bool(_get_nested(solver_cfg, "gmres_preallocate", default=None), True),
        bulk_ksp_type=_normalize_ksp_type(str(_get_nested(bulk_cfg, "ksp_type", default="fgmres"))),
        bulk_pc_type=_normalize_pc_type(str(_get_nested(bulk_cfg, "pc_type", default="asm"))),
        bulk_sub_ksp_type=_normalize_ksp_type(str(_get_nested(bulk_cfg, "sub_ksp_type", default="preonly"))),
        bulk_sub_pc_type=_normalize_pc_type(str(_get_nested(bulk_cfg, "sub_pc_type", default="ilu"))),
        bulk_asm_overlap=_to_nonnegative_int(
            "bulk_asm_overlap", _get_nested(bulk_cfg, "asm_overlap", default=None), 1
        ),
        iface_ksp_type=_normalize_ksp_type(str(_get_nested(iface_cfg, "ksp_type", default="preonly"))),
        iface_pc_type=_normalize_pc_type(str(_get_nested(iface_cfg, "pc_type", default="lu"))),
    )


def _pc_stage_mark(ctx: NonlinearContext, stage: str, **extra: object) -> None:
    """
    Emit a PETSc linear-layer stage marker directly to stderr and cache it in
    ctx.meta so C-side aborts still leave one final breadcrumb.
    """

    meta = getattr(ctx, "meta", None)
    if isinstance(meta, dict):
        meta["linear_pc_stage"] = str(stage)
        if extra:
            meta["linear_pc_stage_meta"] = dict(extra)

    msg = f"[PC_STAGE] {stage}"
    if extra:
        extra_text = " ".join(f"{key}={value}" for key, value in extra.items())
        msg = f"{msg} {extra_text}"
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def _run_pc_stage(ctx: NonlinearContext, stage: str, fn, **extra: object):
    """
    Run one PETSc linear-layer stage with a hard stderr marker before execution.
    """

    _pc_stage_mark(ctx, stage, **extra)
    try:
        return fn()
    except Exception as exc:
        _pc_stage_mark(
            ctx,
            f"{stage}_exception",
            exception_type=type(exc).__name__,
            message=str(exc),
        )
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        sys.stderr.write(tb)
        sys.stderr.flush()
        raise


def _resolve_petsc_provider(ctx: NonlinearContext) -> Any:
    provider = ctx.parallel_handles.get("PETSc") if isinstance(ctx.parallel_handles, dict) else None
    return provider if provider is not None else _get_petsc()


def _comm_allgather(comm: object, payload: object) -> list[object]:
    """
    Best-effort allgather for runtime communicators.
    Supports mpi4py-style communicators and PETSc communicators exposing tompi4py().
    """

    if comm is None:
        return [payload]

    to_mpi4py = getattr(comm, "tompi4py", None)
    if callable(to_mpi4py):
        mpi_comm = to_mpi4py()
        return list(mpi_comm.allgather(payload))

    allgather = getattr(comm, "allgather", None)
    if callable(allgather):
        return list(allgather(payload))

    return [payload]


def _extract_is_indices(is_obj: object) -> tuple[int, ...]:
    """
    Best-effort extraction of local indices from a PETSc IS object.
    This is validation-only and may be O(n_local).
    """

    if is_obj is None:
        return ()

    getter = getattr(is_obj, "getIndices", None)
    if not callable(getter):
        return ()

    raw = getter()
    try:
        return tuple(int(v) for v in raw)
    finally:
        restore = getattr(is_obj, "restoreIndices", None)
        if callable(restore):
            try:
                restore(raw)
            except TypeError:
                restore()


def _safe_is_local_size(is_obj: object) -> int | None:
    getter = getattr(is_obj, "getLocalSize", None)
    if not callable(getter):
        return None
    try:
        return int(getter())
    except Exception:
        return None


def _safe_is_global_size(is_obj: object) -> int | None:
    getter = getattr(is_obj, "getSize", None)
    if not callable(getter):
        return None
    try:
        return int(getter())
    except Exception:
        return None


def build_fieldsplit_specs(
    ctx: NonlinearContext,
    *,
    plan: str | None = None,
    ownership_range: tuple[int, int] | None = None,
) -> list[FieldSplitSpec]:
    """Build fieldsplit specs from parallel fieldsplit handles without re-deriving split truth."""

    layout = ctx.layout
    plan_name = "bulk_iface" if plan is None else str(plan)
    if not hasattr(layout, "default_fieldsplit_plan"):
        raise ValueError("ctx.layout must provide default_fieldsplit_plan(plan)")
    if not hasattr(layout, "describe_fieldsplits"):
        raise ValueError("ctx.layout must provide describe_fieldsplits(plan)")
    has_block = getattr(layout, "has_block", None)
    if callable(has_block):
        try:
            if bool(has_block("Rd")):
                raise ValueError("layout must not expose Rd inside the inner fieldsplit structure")
        except TypeError:
            if bool(has_block(block_name="Rd")):
                raise ValueError("layout must not expose Rd inside the inner fieldsplit structure")

    raw_plan = tuple(layout.default_fieldsplit_plan(plan_name))
    descriptions = {str(item["name"]): dict(item) for item in tuple(layout.describe_fieldsplits(plan_name))}
    parallel_handles = ctx.parallel_handles if isinstance(ctx.parallel_handles, dict) else {}
    raw_records = parallel_handles.get("fieldsplit_is_records")
    if raw_records is None:
        raise ValueError(
            "formal PETSc fieldsplit route requires parallel_handles['fieldsplit_is_records']; "
            "layout.build_is_petsc(...) is no longer a production authority"
        )
    records_by_name = {str(getattr(record, "name", "")): record for record in tuple(raw_records)}

    specs: list[FieldSplitSpec] = []
    for item in raw_plan:
        name = str(item["name"])
        blocks = tuple(str(block) for block in tuple(item["blocks"]))
        if name == "iface" and any(block.strip().lower() == "rd" for block in blocks):
            raise ValueError("iface fieldsplit must not include Rd")
        record = records_by_name.get(name)
        if record is None:
            raise ValueError(f"parallel fieldsplit records missing split '{name}' required by fieldsplit plan")
        desc = descriptions.get(name, {})
        index_count = int(desc.get("index_count", 0))
        is_obj = getattr(record, "is_obj", None)
        if is_obj is None:
            raise ValueError(f"parallel fieldsplit record '{name}' must provide is_obj")
        local_indices = _extract_is_indices(is_obj)
        is_local_size = _safe_is_local_size(is_obj)
        is_global_size = _safe_is_global_size(is_obj)
        specs.append(
            FieldSplitSpec(
                name=name,
                blocks=blocks,
                policy=str(item["policy"]),
                is_obj=is_obj,
                index_count=index_count,
                local_indices=local_indices,
                is_local_size=is_local_size,
                is_global_size=is_global_size,
                index_min=min(local_indices) if local_indices else None,
                index_max=max(local_indices) if local_indices else None,
                local_visible_count=getattr(record, "local_visible_count", is_local_size),
                owned_index_count=getattr(record, "owned_index_count", is_local_size),
                validation_mode=str(getattr(record, "validation_mode", "owned_rows")),
            )
        )
    return specs


def validate_fieldsplit_specs(
    *,
    ctx: NonlinearContext,
    specs: list[FieldSplitSpec],
    ownership_range: tuple[int, int] | None,
    A: object | None,
    P: object | None,
) -> dict[str, object]:
    """
    Validate the local fieldsplit/IS contract before passing it into PETSc.
    """

    parallel_handles = ctx.parallel_handles if isinstance(ctx.parallel_handles, dict) else {}
    fieldsplit_contract = parallel_handles.get("fieldsplit_contract")
    fieldsplit_contract = dict(fieldsplit_contract) if isinstance(fieldsplit_contract, dict) else {}
    if len(specs) != 2:
        raise ValueError(f"expected exactly 2 fieldsplits (bulk, iface), got {len(specs)}")

    names = tuple(spec.name for spec in specs)
    if names != ("bulk", "iface"):
        raise ValueError(f"unexpected fieldsplit names/order: {names!r}")

    rstart = rend = None
    if ownership_range is not None:
        rstart, rend = int(ownership_range[0]), int(ownership_range[1])
        if rend < rstart:
            raise ValueError(f"invalid ownership_range: {ownership_range!r}")

    for mat_name, mat in (("A", A), ("P", P)):
        if mat is None:
            continue
        get_or = getattr(mat, "getOwnershipRange", None)
        if callable(get_or) and ownership_range is not None:
            mat_range = tuple(int(v) for v in get_or())
            if mat_range != tuple(int(v) for v in ownership_range):
                raise ValueError(
                    f"{mat_name} ownership_range mismatch: "
                    f"mat_range={mat_range}, expected={ownership_range}"
                )

    bulk_seen: set[int] = set()
    bulk_local_indices: list[int] = []
    split_summary: list[dict[str, object]] = []
    bulk_spec: FieldSplitSpec | None = None

    for spec in specs:
        if spec.is_obj is None:
            raise ValueError(f"FieldSplitSpec '{spec.name}' has no PETSc IS object")

        idx = tuple(int(v) for v in spec.local_indices)
        if spec.is_local_size is not None and spec.is_local_size != len(idx):
            raise ValueError(
                f"split '{spec.name}' local IS size mismatch: "
                f"is_local_size={spec.is_local_size}, len(local_indices)={len(idx)}"
            )

        if len(idx) != len(set(idx)):
            raise ValueError(f"split '{spec.name}' contains duplicate local indices")

        if spec.name == "bulk":
            bulk_spec = spec
            if rstart is not None and rend is not None:
                out_of_range = [v for v in idx if v < rstart or v >= rend]
                if out_of_range:
                    raise ValueError(
                        f"split '{spec.name}' has indices outside ownership_range {ownership_range}: "
                        f"first_bad={out_of_range[:10]}"
                    )
            overlap = bulk_seen.intersection(idx)
            if overlap:
                overlap_preview = tuple(sorted(overlap)[:10])
                raise ValueError(
                    f"bulk split overlaps previous owned rows; overlap preview={overlap_preview}"
                )
            bulk_seen.update(idx)
            bulk_local_indices.extend(idx)
        elif spec.name == "iface":
            if str(fieldsplit_contract.get("interface_visibility_mode")) != "redundant_all_ranks":
                raise ValueError("iface split requires fieldsplit_contract.interface_visibility_mode='redundant_all_ranks'")
            expected_local = fieldsplit_contract.get("interface_n_local_expected")
            if expected_local is None:
                raise ValueError("iface split requires fieldsplit_contract.interface_n_local_expected")
            actual_local = int(spec.local_visible_count or spec.is_local_size or -1)
            if actual_local != int(expected_local):
                raise ValueError(
                    f"iface split local visible count mismatch: expected={int(expected_local)}, actual={actual_local}"
                )
            zero_ranks_by_split = fieldsplit_contract.get("zero_ranks_by_split")
            if isinstance(zero_ranks_by_split, dict):
                iface_zero_ranks = tuple(zero_ranks_by_split.get("iface", ()))
                if iface_zero_ranks:
                    raise ValueError(
                        "iface split contract does not permit empty local ranks: "
                        f"zero_ranks_by_split={iface_zero_ranks}"
                    )
            if spec.validation_mode != "iface_contract":
                raise ValueError("iface split must declare validation_mode='iface_contract'")
        split_summary.append(
            {
                "name": spec.name,
                "blocks": spec.blocks,
                "index_count_global": spec.index_count,
                "is_local_size": spec.is_local_size,
                "is_global_size": spec.is_global_size,
                "index_min": spec.index_min,
                "index_max": spec.index_max,
                "local_visible_count": spec.local_visible_count,
                "owned_index_count": spec.owned_index_count,
                "validation_mode": spec.validation_mode,
            }
        )

    if bulk_spec is not None and ownership_range is not None:
        layout = ctx.layout
        generic_build = getattr(layout, "build_is_petsc", None)
        if callable(generic_build):
            petsc = _resolve_petsc_provider(ctx)
            generic_is = generic_build(
                PETSc=petsc,
                plan="bulk_iface",
                ownership_range=ownership_range,
                layout_to_petsc=parallel_handles.get("layout_to_petsc"),
            )
            expected_bulk_indices = tuple(int(v) for v in _extract_is_indices(generic_is["bulk"]))
            actual = set(bulk_local_indices)
            expected = set(expected_bulk_indices)
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            if missing or extra:
                raise ValueError(
                    "bulk fieldsplit owned-row coverage mismatch: "
                    f"ownership_range={ownership_range}, "
                    f"missing_preview={tuple(missing[:10])}, "
                    f"extra_preview={tuple(extra[:10])}, "
                    f"local_union_size={len(actual)}, expected_local_size={len(expected)}"
                )

    return {
        "ownership_range": None if ownership_range is None else tuple(int(v) for v in ownership_range),
        "local_union_size": len(set(bulk_local_indices)),
        "have_explicit_local_indices": bool(bulk_local_indices),
        "fieldsplit_validation_mode": "bulk_owned_rows + iface_contract",
        "split_summary": split_summary,
    }


def validate_parallel_schur_nonempty_splits(
    *,
    ctx: NonlinearContext,
    cfg_lin: LinearConfigView,
    specs: list[FieldSplitSpec],
) -> dict[str, object]:
    """
    For parallel PCFIELDSPLIT Schur mode, collect local split sizes across ranks
    before entering pc.setUp().
    """

    if cfg_lin.pc_type != "fieldsplit":
        return {"checked": False, "reason": "pc_type != fieldsplit"}

    if cfg_lin.fieldsplit_type != "schur":
        return {"checked": False, "reason": "fieldsplit_type != schur"}

    parallel_handles = getattr(ctx, "parallel_handles", None)
    comm = parallel_handles.get("comm") if isinstance(parallel_handles, dict) else None

    size = 1
    if comm is not None:
        size_attr = getattr(comm, "size", None)
        if size_attr is not None:
            size = int(size_attr)
        else:
            get_size = getattr(comm, "Get_size", None)
            if callable(get_size):
                size = int(get_size())

    if size <= 1:
        return {"checked": False, "reason": "serial communicator"}

    if isinstance(parallel_handles, dict):
        contract = parallel_handles.get("fieldsplit_contract")
        if isinstance(contract, dict):
            sizes_by_split = contract.get("sizes_by_split")
            zero_ranks_by_split = contract.get("zero_ranks_by_split")
            if isinstance(sizes_by_split, dict) and isinstance(zero_ranks_by_split, dict):
                return {
                    "checked": True,
                    "sizes_by_split": sizes_by_split,
                    "zero_ranks_by_split": zero_ranks_by_split,
                }

    local_sizes = {spec.name: int(spec.local_visible_count or spec.is_local_size or 0) for spec in specs}
    gathered = _comm_allgather(comm, local_sizes)

    sizes_by_split: dict[str, tuple[int, ...]] = {}
    zero_ranks_by_split: dict[str, tuple[int, ...]] = {}
    for name in tuple(spec.name for spec in specs):
        sizes = tuple(int(item.get(name, 0)) for item in gathered)
        zero_ranks = tuple(rank for rank, val in enumerate(sizes) if val == 0)
        sizes_by_split[name] = sizes
        zero_ranks_by_split[name] = zero_ranks

    return {
        "checked": True,
        "sizes_by_split": sizes_by_split,
        "zero_ranks_by_split": zero_ranks_by_split,
    }


def enforce_parallel_schur_nonempty_splits(
    *,
    ctx: NonlinearContext,
    cfg_lin: LinearConfigView,
    specs: list[FieldSplitSpec],
) -> dict[str, object]:
    """
    Strong guard: in parallel fieldsplit+schur mode, reject configurations with
    locally empty splits on any rank.
    """

    info = validate_parallel_schur_nonempty_splits(ctx=ctx, cfg_lin=cfg_lin, specs=specs)
    if not info.get("checked", False):
        return info

    zero_ranks_by_split = info["zero_ranks_by_split"]
    sizes_by_split = info["sizes_by_split"]
    offenders = {
        name: zero_ranks
        for name, zero_ranks in zero_ranks_by_split.items()
        if len(zero_ranks) > 0
    }
    if offenders:
        raise ValueError(
            "parallel schur fieldsplit requires every split to be locally non-empty on every rank; "
            f"zero_ranks_by_split={offenders}, sizes_by_split={sizes_by_split}"
        )
    return info


def configure_ksp_tolerances(ksp: object, cfg_lin: LinearConfigView) -> None:
    """Apply top-level KSP tolerances and GMRES/FGMRES options."""

    if hasattr(ksp, "setTolerances"):
        ksp.setTolerances(rtol=cfg_lin.rtol, atol=cfg_lin.atol, max_it=cfg_lin.max_it)
    if hasattr(ksp, "setInitialGuessNonzero"):
        ksp.setInitialGuessNonzero(False)
    if cfg_lin.ksp_type in {"fgmres", "gmres"}:
        if hasattr(ksp, "setGMRESRestart"):
            ksp.setGMRESRestart(cfg_lin.restart)
        if hasattr(ksp, "setGMRESModifiedGramSchmidt"):
            ksp.setGMRESModifiedGramSchmidt(cfg_lin.gmres_modified_gram_schmidt)
        if hasattr(ksp, "setGMRESPreAllocateVectors"):
            ksp.setGMRESPreAllocateVectors(cfg_lin.gmres_preallocate)


def _configure_named_ksp(ksp: object, *, ksp_type: str, pc_type: str, restart: int | None = None) -> None:
    if hasattr(ksp, "setType"):
        ksp.setType(ksp_type)
    if hasattr(ksp, "getPC"):
        pc = ksp.getPC()
        if hasattr(pc, "setType"):
            pc.setType(pc_type)
        if restart is not None and ksp_type in {"fgmres", "gmres"} and hasattr(ksp, "setGMRESRestart"):
            ksp.setGMRESRestart(restart)


def apply_fieldsplit_subksp_defaults(
    *,
    pc: object,
    cfg_lin: LinearConfigView,
    specs: list[FieldSplitSpec],
) -> dict[str, object]:
    """Apply default sub-KSP configuration for bulk/iface fieldsplits."""

    if not hasattr(pc, "getFieldSplitSubKSP"):
        raise ValueError("PC object must provide getFieldSplitSubKSP() after setUp()")
    sub_ksps = list(pc.getFieldSplitSubKSP())
    if len(sub_ksps) != len(specs):
        raise ValueError("number of PETSc sub-KSP objects does not match fieldsplit specs")

    configured_names: list[str] = []
    for spec, sub_ksp in zip(specs, sub_ksps):
        if spec.name == "bulk":
            _configure_named_ksp(
                sub_ksp,
                ksp_type=cfg_lin.bulk_ksp_type,
                pc_type=cfg_lin.bulk_pc_type,
                restart=cfg_lin.restart,
            )
            bulk_pc = sub_ksp.getPC()
            if cfg_lin.bulk_pc_type == "asm" and hasattr(bulk_pc, "setASMOverlap"):
                bulk_pc.setASMOverlap(cfg_lin.bulk_asm_overlap)
            # PETSc only materializes ASM sub-KSP objects after the nested ASM PC
            # itself has been set up. Top-level fieldsplit PCSetUp is not enough
            # once we mutate the bulk sub-PC type to ASM here.
            if cfg_lin.bulk_pc_type == "asm":
                if hasattr(sub_ksp, "setUp"):
                    sub_ksp.setUp()
                elif hasattr(bulk_pc, "setUp"):
                    bulk_pc.setUp()
            if cfg_lin.bulk_pc_type == "asm" and hasattr(bulk_pc, "getASMSubKSP"):
                for asm_ksp in list(bulk_pc.getASMSubKSP()):
                    _configure_named_ksp(
                        asm_ksp,
                        ksp_type=cfg_lin.bulk_sub_ksp_type,
                        pc_type=cfg_lin.bulk_sub_pc_type,
                    )
            configured_names.append(spec.name)
            continue
        if spec.name == "iface":
            _configure_named_ksp(
                sub_ksp,
                ksp_type=cfg_lin.iface_ksp_type,
                pc_type=cfg_lin.iface_pc_type,
            )
            configured_names.append(spec.name)
            continue
        raise ValueError(f"unsupported fieldsplit name for sub-KSP defaults: {spec.name}")

    return {"configured_names": tuple(configured_names), "subksp_count": len(sub_ksps)}


def _resolve_schur_fact_type(petsc: Any, fact_type: str) -> Any:
    enum_container = getattr(getattr(petsc, "PC", None), "SchurFactType", None)
    if enum_container is None:
        return fact_type
    return getattr(enum_container, fact_type.upper(), fact_type)


def _resolve_schur_precondition(petsc: Any, precondition: str) -> Any:
    enum_container = getattr(getattr(petsc, "PC", None), "SchurPreType", None)
    if enum_container is None:
        return precondition
    return getattr(enum_container, precondition.upper(), precondition)


def _resolve_fieldsplit_type(petsc: Any, fs_type: str) -> Any:
    """Resolve normalized fieldsplit type to the PETSc enum expected by petsc4py."""

    pc_cls = getattr(petsc, "PC", None)
    if pc_cls is None:
        return fs_type

    enum_container = getattr(pc_cls, "CompositeType", None)
    if enum_container is None:
        enum_container = getattr(pc_cls, "FieldSplitType", None)
    if enum_container is None:
        return fs_type

    mapping = {
        "additive": "ADDITIVE",
        "multiplicative": "MULTIPLICATIVE",
        "symmetric_multiplicative": "SYMMETRIC_MULTIPLICATIVE",
        "schur": "SCHUR",
    }
    enum_name = mapping.get(str(fs_type).strip().lower())
    if enum_name is None:
        return fs_type
    return getattr(enum_container, enum_name, fs_type)


def apply_structured_pc(
    *,
    ksp: object,
    ctx: NonlinearContext,
    A: object | None,
    P: object | None,
    pc_type_override: str | None = None,
) -> LinearPCDiagnostics:
    """Register PETSc linear-layer metadata before any post-assembly setup."""

    cfg_lin = build_linear_config_view(ctx)
    if pc_type_override is not None:
        cfg_lin = replace(cfg_lin, pc_type=_normalize_pc_type(pc_type_override))
    if A is None:
        raise ValueError("apply_structured_pc() requires a non-null operator matrix A")

    if hasattr(ksp, "setType"):
        ksp.setType(cfg_lin.ksp_type)
    if hasattr(ksp, "setOperators"):
        ksp.setOperators(A, A if P is None else P)
    configure_ksp_tolerances(ksp, cfg_lin)

    pc = ksp.getPC()
    if hasattr(pc, "setType"):
        pc.setType(cfg_lin.pc_type)

    diag = LinearPCDiagnostics(
        ksp_type=cfg_lin.ksp_type,
        pc_type=cfg_lin.pc_type,
        fieldsplit_type=cfg_lin.fieldsplit_type if cfg_lin.pc_type == "fieldsplit" else "",
        schur_fact_type=cfg_lin.schur_fact_type if cfg_lin.pc_type == "fieldsplit" else "",
        schur_precondition=cfg_lin.schur_precondition if cfg_lin.pc_type == "fieldsplit" else "",
        restart=cfg_lin.restart,
        ew_enabled=False,
        preassembly_registered=True,
        post_assembly_setup_done=False,
        subksp_configured=False,
        meta={
            "fieldsplit_scheme": cfg_lin.fieldsplit_scheme,
            "preassembly_registered": True,
            "post_assembly_setup_done": False,
            "post_assembly_setup_source": "",
        },
    )

    if cfg_lin.pc_type != "fieldsplit":
        return diag

    petsc = _resolve_petsc_provider(ctx)
    ownership_range = (
        ctx.parallel_handles.get("ownership_range")
        if isinstance(ctx.parallel_handles, dict)
        else None
    )
    specs = build_fieldsplit_specs(ctx, plan=cfg_lin.fieldsplit_scheme, ownership_range=ownership_range)
    _pc_stage_mark(
        ctx,
        "fieldsplit_specs_built",
        split_names=tuple(spec.name for spec in specs),
        split_blocks=tuple(spec.blocks for spec in specs),
        split_index_counts=tuple(spec.index_count for spec in specs),
    )
    validation = validate_fieldsplit_specs(
        ctx=ctx,
        specs=specs,
        ownership_range=ownership_range,
        A=A,
        P=P,
    )
    _pc_stage_mark(
        ctx,
        "fieldsplit_specs_validated",
        ownership_range=validation["ownership_range"],
        local_union_size=validation["local_union_size"],
        split_summary=validation["split_summary"],
    )
    schur_parallel_info = enforce_parallel_schur_nonempty_splits(
        ctx=ctx,
        cfg_lin=cfg_lin,
        specs=specs,
    )
    _pc_stage_mark(
        ctx,
        "fieldsplit_schur_parallel_contract",
        checked=schur_parallel_info.get("checked"),
        sizes_by_split=schur_parallel_info.get("sizes_by_split"),
        zero_ranks_by_split=schur_parallel_info.get("zero_ranks_by_split"),
    )
    diag.used_layout_build_is = False
    diag.meta["fieldsplit_validation"] = validation
    diag.meta["fieldsplit_schur_parallel_contract"] = schur_parallel_info
    diag.meta["fieldsplit_validation_mode"] = validation["fieldsplit_validation_mode"]
    diag.splits = [
        {
            "name": spec.name,
            "blocks": spec.blocks,
            "policy": spec.policy,
            "index_count": spec.index_count,
            "is_local_size": spec.is_local_size,
            "is_global_size": spec.is_global_size,
            "index_min": spec.index_min,
            "index_max": spec.index_max,
        }
        for spec in specs
    ]

    if hasattr(pc, "setFieldSplitType"):
        _run_pc_stage(
            ctx,
            "pc.setFieldSplitType",
            lambda: pc.setFieldSplitType(_resolve_fieldsplit_type(petsc, cfg_lin.fieldsplit_type)),
            fieldsplit_type=cfg_lin.fieldsplit_type,
        )
    if hasattr(pc, "setFieldSplitIS"):
        fields: list[tuple[str, object]] = []
        for spec in specs:
            if spec.is_obj is None:
                raise ValueError(f"FieldSplitSpec '{spec.name}' has no PETSc IS object")
            fields.append((spec.name, spec.is_obj))
        _run_pc_stage(
            ctx,
            "pc.setFieldSplitIS",
            lambda: pc.setFieldSplitIS(*fields),
            split_names=tuple(spec.name for spec in specs),
            n_splits=len(fields),
        )
    if cfg_lin.fieldsplit_type == "schur":
        if hasattr(pc, "setFieldSplitSchurFactType"):
            _run_pc_stage(
                ctx,
                "pc.setFieldSplitSchurFactType",
                lambda: pc.setFieldSplitSchurFactType(
                    _resolve_schur_fact_type(petsc, cfg_lin.schur_fact_type)
                ),
                schur_fact_type=cfg_lin.schur_fact_type,
            )
        if hasattr(pc, "setFieldSplitSchurPreType"):
            _run_pc_stage(
                ctx,
                "pc.setFieldSplitSchurPreType",
                lambda: pc.setFieldSplitSchurPreType(
                    _resolve_schur_precondition(petsc, cfg_lin.schur_precondition)
                ),
                schur_precondition=cfg_lin.schur_precondition,
            )
    return diag


def _mat_is_assembled(mat: object | None) -> bool | None:
    if mat is None:
        return None
    assembled_attr = getattr(mat, "assembled", None)
    if assembled_attr is not None:
        try:
            return bool(assembled_attr)
        except Exception:
            return None
    is_assembled = getattr(mat, "isAssembled", None)
    if callable(is_assembled):
        try:
            return bool(is_assembled())
        except Exception:
            return None
    return None


def finalize_structured_pc_after_assembly(
    *,
    ksp: object,
    ctx: NonlinearContext,
    diag_pc: LinearPCDiagnostics,
    cfg_lin: LinearConfigView | None = None,
    assembly_source: str = "unknown",
    assume_assembled: bool = False,
) -> None:
    """Run one-time PC setup only after the operator/preconditioner matrices are assembled."""

    if diag_pc.post_assembly_setup_done:
        return

    if cfg_lin is None:
        cfg_lin = build_linear_config_view(ctx)
    if cfg_lin.pc_type != "fieldsplit":
        diag_pc.post_assembly_setup_done = True
        diag_pc.meta["post_assembly_setup_done"] = True
        diag_pc.post_assembly_setup_source = str(assembly_source)
        diag_pc.meta["post_assembly_setup_source"] = diag_pc.post_assembly_setup_source
        return

    operators = getattr(ksp, "operators", None)
    A = P = None
    if isinstance(operators, tuple) and len(operators) >= 2:
        A, P = operators[0], operators[1]

    if not assume_assembled:
        statuses = tuple(_mat_is_assembled(mat) for mat in (A, P if P is not A else None) if mat is not None)
        known = tuple(status for status in statuses if status is not None)
        if known and not all(known):
            raise ValueError("finalize_structured_pc_after_assembly requires assembled operator/preconditioner matrices")

    pc = ksp.getPC()
    if hasattr(pc, "setUp"):
        _run_pc_stage(ctx, "pc.setUp", lambda: pc.setUp())

    ownership_range = (
        ctx.parallel_handles.get("ownership_range")
        if isinstance(ctx.parallel_handles, dict)
        else None
    )
    specs = build_fieldsplit_specs(ctx, plan=cfg_lin.fieldsplit_scheme, ownership_range=ownership_range)
    diag_pc.meta["subksp"] = _run_pc_stage(
        ctx,
        "apply_fieldsplit_subksp_defaults",
        lambda: apply_fieldsplit_subksp_defaults(pc=pc, cfg_lin=cfg_lin, specs=specs),
    )
    diag_pc.subksp_configured = True
    diag_pc.post_assembly_setup_done = True
    diag_pc.post_assembly_setup_source = str(assembly_source)
    diag_pc.meta["post_assembly_setup_done"] = True
    diag_pc.meta["subksp_configured"] = True
    diag_pc.meta["post_assembly_setup_source"] = diag_pc.post_assembly_setup_source


def finalize_ksp_config(
    ksp: object,
    diag_pc: LinearPCDiagnostics,
    *,
    from_options: bool,
) -> None:
    """Capture final KSP/PC types after optional PETSc options processing."""

    diag_pc.from_options_applied = bool(from_options)
    if hasattr(ksp, "getType"):
        diag_pc.ksp_type = str(ksp.getType())
    if hasattr(ksp, "getPC"):
        pc = ksp.getPC()
        if hasattr(pc, "getType"):
            diag_pc.pc_type = str(pc.getType())
        if hasattr(pc, "getFieldSplitType"):
            fs_type = pc.getFieldSplitType()
            diag_pc.fieldsplit_type = "" if fs_type is None else str(fs_type)


__all__ = [
    "FieldSplitSpec",
    "LinearConfigView",
    "LinearPCDiagnostics",
    "_get_petsc",
    "_resolve_fieldsplit_type",
    "_normalize_fieldsplit_type",
    "_normalize_ksp_type",
    "_normalize_pc_type",
    "validate_fieldsplit_specs",
    "validate_parallel_schur_nonempty_splits",
    "enforce_parallel_schur_nonempty_splits",
    "apply_fieldsplit_subksp_defaults",
    "apply_structured_pc",
    "build_fieldsplit_specs",
    "build_linear_config_view",
    "configure_ksp_tolerances",
    "finalize_structured_pc_after_assembly",
    "finalize_ksp_config",
]
