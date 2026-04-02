from __future__ import annotations

"""Distributed DM construction and metadata export for the PETSc inner solve."""

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parallel.mpi_bootstrap import bootstrap_mpi_before_petsc, get_comm_world, get_rank_size


class DMManagerError(RuntimeError):
    """Raised when DM construction or distributed metadata extraction fails."""


_PETSC_SHARED_LIB_CACHE: dict[str, object] = {}


@dataclass(slots=True, frozen=True)
class CellOwnership:
    """Owned cell subsets and interface-row ownership for one rank."""

    owned_liq_cells: np.ndarray
    owned_gas_cells: np.ndarray
    interface_owner_active: bool


@dataclass(slots=True)
class DMManager:
    """All PETSc DM objects and layout-aligned distributed metadata for one solve."""

    PETSc: object
    comm: object
    rank: int
    size: int

    dm_liq: object
    dm_if: object
    dm_gas: object
    dm_composite: object

    global_vec_template: object

    interface_owner_rank: int
    interface_insert_owner_rank: int
    interface_dm_kind: str
    interface_dm_replicated: bool
    interface_visibility_mode: str
    interface_n_local_expected: int
    interface_n_global: int

    n_liq_cells: int
    n_gas_cells: int
    n_if_unknowns: int
    liq_dof: int
    gas_dof: int

    liq_owned_cells: np.ndarray
    gas_owned_cells: np.ndarray

    liq_corners: tuple[int, int]
    gas_corners: tuple[int, int]
    liq_ghost_corners: tuple[int, int]
    gas_ghost_corners: tuple[int, int]

    ownership_range: tuple[int, int]
    ownership_ranges: np.ndarray

    layout_to_petsc: np.ndarray
    petsc_to_layout: np.ndarray

    residual_ownership: CellOwnership
    jacobian_ownership: CellOwnership


def _read_rank_size(comm: object) -> tuple[int, int]:
    try:
        return get_rank_size(comm)
    except Exception as exc:  # pragma: no cover - defensive wrapper
        raise DMManagerError(f"failed to read communicator rank/size: {exc}") from exc


def _get_petsc_provider(PETSc: object | None = None):
    if PETSc is not None:
        return PETSc
    bootstrap_mpi_before_petsc()
    try:
        from petsc4py import PETSc as petsc_provider
    except Exception as exc:  # pragma: no cover - exercised only with petsc4py installed
        raise DMManagerError(f"failed to import petsc4py.PETSc: {exc}") from exc
    return petsc_provider


def _get_comm(PETSc: object, comm: object | None = None):
    target = comm
    if target is None:
        try:
            target = get_comm_world()
        except Exception:
            target = getattr(PETSc, "COMM_WORLD", None)
    if target is None:
        raise DMManagerError("unable to resolve communicator from bootstrap or PETSc provider")
    to_mpi4py = getattr(target, "tompi4py", None)
    if callable(to_mpi4py):
        try:
            converted = to_mpi4py()
        except Exception as exc:
            raise DMManagerError(f"failed to convert communicator to mpi4py comm: {exc}") from exc
        if converted is None:
            raise DMManagerError("communicator.tompi4py() returned None")
        return converted
    return target


def _build_dmda(*, PETSc: object, comm: object, n_cells: int, dof: int):
    factory = getattr(PETSc, "DMDA", None)
    if factory is None:
        raise DMManagerError("PETSc provider does not expose DMDA")
    dm = factory()
    attempts = (
        ((), {"sizes": (int(n_cells),), "dof": int(dof), "stencil_width": 1, "comm": comm}),
        (([int(n_cells)],), {"dof": int(dof), "stencil_width": 1, "comm": comm}),
        ((), {"dim": 1, "sizes": (int(n_cells),), "dof": int(dof), "stencil_width": 1, "comm": comm}),
    )
    last_error: Exception | None = None
    for args, kwargs in attempts:
        try:
            return dm.create(*args, **kwargs)
        except TypeError as exc:
            last_error = exc
    raise DMManagerError(f"failed to create 1D DMDA: {last_error}")


def _build_liq_dmda(*, PETSc: object, comm: object, n_cells: int, dof: int):
    return _build_dmda(PETSc=PETSc, comm=comm, n_cells=n_cells, dof=dof)


def _build_gas_dmda(*, PETSc: object, comm: object, n_cells: int, dof: int):
    return _build_dmda(PETSc=PETSc, comm=comm, n_cells=n_cells, dof=dof)


def _format_dm_probe_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _is_type_object(obj: object) -> bool:
    return isinstance(obj, type)


def _get_petsc_int_ctype(PETSc: object):
    petsc_int_type = np.dtype(getattr(PETSc, "IntType", np.int32)).type
    if np.dtype(petsc_int_type).itemsize <= 4:
        return ctypes.c_int32
    return ctypes.c_int64


def _load_petsc_shared_library_symbol(symbol_name: str) -> tuple[object | None, str | None]:
    explicit_paths: list[str] = []
    petsc_dir = os.environ.get("PETSC_DIR")
    if petsc_dir:
        lib_dir = Path(petsc_dir) / "lib"
        if lib_dir.is_dir():
            preferred = lib_dir / "libpetsc.so"
            if preferred.exists():
                explicit_paths.append(str(preferred))
            for candidate in sorted(lib_dir.glob("libpetsc.so.*")):
                candidate_str = str(candidate)
                if candidate_str not in explicit_paths:
                    explicit_paths.append(candidate_str)

    candidate_names = ("petsc", "petsc_real", "libpetsc", "libpetsc_real")
    attempted_paths: list[str] = []
    for lib_path in explicit_paths:
        attempted_paths.append(str(lib_path))
        cached = _PETSC_SHARED_LIB_CACHE.get(str(lib_path))
        if cached is None:
            try:
                cached = ctypes.CDLL(lib_path)
            except Exception:
                _PETSC_SHARED_LIB_CACHE[str(lib_path)] = False
                continue
            _PETSC_SHARED_LIB_CACHE[str(lib_path)] = cached
        if cached is False:
            continue
        symbol = getattr(cached, symbol_name, None)
        if symbol is not None:
            return symbol, str(lib_path)

    for lib_name in candidate_names:
        lib_path = ctypes.util.find_library(lib_name)
        if not lib_path:
            continue
        attempted_paths.append(str(lib_path))
        cached = _PETSC_SHARED_LIB_CACHE.get(str(lib_path))
        if cached is None:
            try:
                cached = ctypes.CDLL(lib_path)
            except Exception:
                _PETSC_SHARED_LIB_CACHE[str(lib_path)] = False
                continue
            _PETSC_SHARED_LIB_CACHE[str(lib_path)] = cached
        if cached is False:
            continue
        symbol = getattr(cached, symbol_name, None)
        if symbol is not None:
            return symbol, str(lib_path)
    if attempted_paths:
        return None, "searched shared libraries: " + ", ".join(attempted_paths)
    return None, "no PETSc shared library path found via ctypes.util.find_library"


def _try_configure_redundant_probe_dm(
    probe_dm: object,
    *,
    owner_rank: int,
    n_if_unknowns: int,
) -> tuple[bool, list[str]]:
    probe_attempt_errors: list[str] = []

    for method_name in ("setRedundantSize", "setSize", "setSizes"):
        setter = getattr(probe_dm, method_name, None)
        if not callable(setter):
            continue
        attempts = (
            (int(owner_rank), int(n_if_unknowns)),
            (int(n_if_unknowns), int(owner_rank)),
            ((int(n_if_unknowns),),),
            (int(n_if_unknowns),),
            (int(n_if_unknowns), int(n_if_unknowns)),
        )
        for args in attempts:
            try:
                setter(*args)
                return True, probe_attempt_errors
            except Exception as exc:
                probe_attempt_errors.append(f"{method_name}{args!r}: {_format_dm_probe_error(exc)}")

    set_owner = getattr(probe_dm, "setOwnershipRank", None)
    set_local = getattr(probe_dm, "setLocalSize", None)
    set_n = getattr(probe_dm, "setN", None)
    if callable(set_owner) and callable(set_local):
        try:
            set_owner(int(owner_rank))
            set_local(int(n_if_unknowns))
            return True, probe_attempt_errors
        except Exception as exc:
            probe_attempt_errors.append(
                "setOwnershipRank/setLocalSize: " + _format_dm_probe_error(exc)
            )
    if callable(set_owner) and callable(set_n):
        try:
            set_owner(int(owner_rank))
            set_n(int(n_if_unknowns))
            return True, probe_attempt_errors
        except Exception as exc:
            probe_attempt_errors.append(
                "setOwnershipRank/setN: " + _format_dm_probe_error(exc)
            )
    return False, probe_attempt_errors


def _try_configure_redundant_probe_dm_via_low_level_api(
    PETSc: object,
    probe_dm: object,
    *,
    owner_rank: int,
    n_if_unknowns: int,
) -> tuple[bool, list[str]]:
    low_level_errors: list[str] = []
    handle = getattr(probe_dm, "handle", None)
    if handle is None:
        return False, ["probe DM does not expose ctypes handle"]

    func_candidates: list[tuple[object, str]] = [
        (getattr(PETSc, "DMRedundantSetSize", None), "PETSc.DMRedundantSetSize"),
        (getattr(getattr(PETSc, "lib", None), "DMRedundantSetSize", None), "PETSc.lib.DMRedundantSetSize"),
    ]
    shared_symbol, shared_symbol_source = _load_petsc_shared_library_symbol("DMRedundantSetSize")
    if shared_symbol is not None:
        func_candidates.append((shared_symbol, f"{shared_symbol_source}:DMRedundantSetSize"))

    dm_redundant_set_size = None
    dm_redundant_set_size_source = None
    for candidate, source in func_candidates:
        if callable(candidate):
            dm_redundant_set_size = candidate
            dm_redundant_set_size_source = source
            break
    if dm_redundant_set_size is None:
        source_hint = shared_symbol_source or "shared library symbol lookup unavailable"
        return False, [f"DMRedundantSetSize unavailable in petsc4py provider and shared library bridge ({source_hint})"]

    petsc_int_ctype = _get_petsc_int_ctype(PETSc)
    try:
        dm_redundant_set_size.argtypes = [ctypes.c_void_p, petsc_int_ctype, petsc_int_ctype]
        dm_redundant_set_size.restype = ctypes.c_int
    except Exception:
        pass

    handle_value = handle
    if not isinstance(handle_value, ctypes.c_void_p):
        try:
            handle_value = ctypes.c_void_p(int(handle))
        except Exception:
            handle_value = handle

    try:
        ierr = dm_redundant_set_size(handle_value, int(owner_rank), int(n_if_unknowns))
    except Exception as exc:
        low_level_errors.append(f"{dm_redundant_set_size_source}: " + _format_dm_probe_error(exc))
        return False, low_level_errors

    if ierr not in (None, 0):
        low_level_errors.append(f"{dm_redundant_set_size_source} returned ierr={int(ierr)}")
        return False, low_level_errors
    return True, low_level_errors


def _try_build_interface_dm_redundant_explicit(
    *,
    PETSc: object,
    comm: object,
    n_if_unknowns: int,
    owner_rank: int,
):
    attempt_errors: list[str] = []

    factory = getattr(PETSc, "DMRedundant", None)
    if factory is None:
        attempt_errors.append("PETSc.DMRedundant unavailable")
    else:
        dm = factory()
        attempts = (
            ((), {"comm": comm, "n": int(n_if_unknowns), "rank": int(owner_rank)}),
            ((int(n_if_unknowns), int(owner_rank)), {"comm": comm}),
            ((comm, int(owner_rank), int(n_if_unknowns)), {}),
        )
        for args, kwargs in attempts:
            try:
                return dm.create(*args, **kwargs)
            except Exception as exc:
                attempt_errors.append(
                    f"DMRedundant.create args={args!r} kwargs={kwargs!r}: {_format_dm_probe_error(exc)}"
                )

    generic_factory = getattr(PETSc, "DM", None)
    if generic_factory is None:
        attempt_errors.append("PETSc.DM unavailable")
        raise DMManagerError("failed to create formal DMREDUNDANT interface DM: " + " | ".join(attempt_errors))

    generic_candidates: list[object] = []
    if callable(generic_factory):
        try:
            generic_dm = generic_factory()
            if generic_dm is not None and not _is_type_object(generic_dm):
                generic_candidates.append(generic_dm)
        except Exception as exc:
            attempt_errors.append(f"DM(): {_format_dm_probe_error(exc)}")
    if not generic_candidates:
        attempt_errors.append("DM() did not produce a usable DM instance")

    created_candidates: list[object] = []
    for candidate in tuple(generic_candidates):
        create_generic = getattr(candidate, "create", None)
        if not callable(create_generic):
            continue
        create_attempts = (
            ((), {"comm": comm}),
            ((comm,), {}),
            ((), {}),
        )
        for args, kwargs in create_attempts:
            try:
                created = create_generic(*args, **kwargs)
            except Exception as exc:
                attempt_errors.append(
                    f"DM.create args={args!r} kwargs={kwargs!r}: {_format_dm_probe_error(exc)}"
                )
                continue
            if created is not None:
                created_candidates.append(created)
            break

    redundant_candidates: list[object] = []
    for candidate in generic_candidates + created_candidates:
        if candidate is not None and not _is_type_object(candidate) and candidate not in redundant_candidates:
            redundant_candidates.append(candidate)

    create_redundant_available = False
    for candidate in redundant_candidates:
        if candidate is None:
            continue
        create_redundant = getattr(candidate, "createRedundant", None)
        if not callable(create_redundant):
            continue
        create_redundant_available = True
        attempts = (
            ((), {"comm": comm, "n": int(n_if_unknowns), "rank": int(owner_rank)}),
            ((int(n_if_unknowns), int(owner_rank)), {"comm": comm}),
            ((comm, int(owner_rank), int(n_if_unknowns)), {}),
            ((comm, int(n_if_unknowns), int(owner_rank)), {}),
        )
        for args, kwargs in attempts:
            try:
                return create_redundant(*args, **kwargs)
            except Exception as exc:
                attempt_errors.append(
                    "DM.createRedundant "
                    f"args={args!r} kwargs={kwargs!r}: {_format_dm_probe_error(exc)}"
                )
    if not create_redundant_available:
        attempt_errors.append("DM.createRedundant unavailable")

    probe_candidates: list[object] = []
    for candidate in created_candidates + redundant_candidates:
        if candidate is not None and not _is_type_object(candidate) and candidate not in probe_candidates:
            probe_candidates.append(candidate)

    probe_available = False
    for probe_dm in probe_candidates:
        set_type = getattr(probe_dm, "setType", None)
        if not callable(set_type):
            continue
        probe_available = True
        dm_type_candidates: list[object] = []
        for type_container in (
            getattr(type(probe_dm), "Type", None),
            getattr(generic_factory, "Type", None) if not _is_type_object(probe_dm) else None,
        ):
            redundant_type = getattr(type_container, "REDUNDANT", None)
            if redundant_type is not None and redundant_type not in dm_type_candidates:
                dm_type_candidates.append(redundant_type)
        if "redundant" not in dm_type_candidates:
            dm_type_candidates.append("redundant")

        set_type_errors: list[str] = []
        for dm_type in dm_type_candidates:
            try:
                set_type(dm_type)
            except Exception as exc:
                set_type_errors.append(f"setType({dm_type!r}): {_format_dm_probe_error(exc)}")
                continue

            configured, probe_attempt_errors = _try_configure_redundant_probe_dm(
                probe_dm,
                owner_rank=owner_rank,
                n_if_unknowns=n_if_unknowns,
            )
            if not configured:
                configured, low_level_probe_errors = _try_configure_redundant_probe_dm_via_low_level_api(
                    PETSc,
                    probe_dm,
                    owner_rank=owner_rank,
                    n_if_unknowns=n_if_unknowns,
                )
                probe_attempt_errors.extend(low_level_probe_errors)
            if configured:
                set_up = getattr(probe_dm, "setUp", None)
                if callable(set_up):
                    try:
                        set_up()
                    except Exception as exc:
                        attempt_errors.append(f"DM.Type.REDUNDANT setUp: {_format_dm_probe_error(exc)}")
                        continue
                return probe_dm
            if probe_attempt_errors:
                attempt_errors.append(
                    "DM.Type.REDUNDANT probe "
                    f"after setType({dm_type!r}): " + "; ".join(probe_attempt_errors)
                )

        if set_type_errors:
            attempt_errors.append("DM.Type.REDUNDANT setType failures: " + "; ".join(set_type_errors))

    if not probe_available:
        attempt_errors.append("DM.Type.REDUNDANT/setType unavailable")

    raise DMManagerError("failed to create formal DMREDUNDANT interface DM: " + " | ".join(attempt_errors))


def _build_interface_dm(
    *,
    PETSc: object,
    comm: object,
    n_if_unknowns: int,
    owner_rank: int,
    comm_size: int,
) -> tuple[object, str, bool]:
    try:
        explicit = _try_build_interface_dm_redundant_explicit(
            PETSc=PETSc,
            comm=comm,
            n_if_unknowns=n_if_unknowns,
            owner_rank=owner_rank,
        )
    except DMManagerError as exc:
        raise DMManagerError(
            "failed to construct interface DMREDUNDANT; owner-only and single-rank "
            "fallback routes are not allowed on the formal parallel mainline "
            f"(owner_rank={int(owner_rank)}, comm_size={int(comm_size)}): {exc}"
        ) from exc
    return explicit, "dmredundant", True


def _compose_dm(*, PETSc: object, comm: object, dm_liq: object, dm_if: object, dm_gas: object):
    factory = getattr(PETSc, "DMComposite", None)
    if factory is None:
        raise DMManagerError("PETSc provider does not expose DMComposite")
    composite = factory()
    try:
        dm = composite.create(comm=comm)
    except TypeError:
        dm = composite.create()
    for child in (dm_liq, dm_if, dm_gas):
        add_dm = getattr(dm, "addDM", None)
        if not callable(add_dm):
            raise DMManagerError("DMComposite object does not expose addDM")
        add_dm(child)
    return dm


def _parse_dmda_1d_corners(raw: object, *, label: str) -> tuple[int, int]:
    """Normalize petsc4py DMDA corner metadata to the 1D ``(xs, xm)`` form."""

    try:
        seq = tuple(raw)
    except TypeError as exc:
        raise DMManagerError(f"unsupported DMDA {label} format: {raw!r}") from exc

    if len(seq) >= 2 and not isinstance(seq[0], (tuple, list)) and not isinstance(seq[1], (tuple, list)):
        return int(seq[0]), int(seq[1])

    if len(seq) >= 2 and isinstance(seq[0], (tuple, list)) and isinstance(seq[1], (tuple, list)):
        starts = tuple(seq[0])
        widths = tuple(seq[1])
        if len(starts) < 1 or len(widths) < 1:
            raise DMManagerError(f"{label} must contain at least one dimension")
        return int(starts[0]), int(widths[0])

    raise DMManagerError(f"unsupported DMDA {label} format: {raw!r}")


def _extract_dmda_cell_ranges(dm) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    get_corners = getattr(dm, "getCorners", None)
    get_ghost = getattr(dm, "getGhostCorners", None)
    if not callable(get_corners) or not callable(get_ghost):
        raise DMManagerError("DMDA object does not expose getCorners/getGhostCorners")

    xs, xm = _parse_dmda_1d_corners(get_corners(), label="corners")
    gxs, gxm = _parse_dmda_1d_corners(get_ghost(), label="ghost corners")
    owned = np.arange(xs, xs + xm, dtype=np.int64)
    return owned, (xs, xm), (gxs, gxm)


def _extract_global_ownership_ranges(vec, comm: object) -> tuple[tuple[int, int], np.ndarray]:
    get_ownership = getattr(vec, "getOwnershipRange", None)
    if not callable(get_ownership):
        raise DMManagerError("global_vec_template does not expose getOwnershipRange")
    local = tuple(int(v) for v in get_ownership())
    if len(local) != 2:
        raise DMManagerError("getOwnershipRange must return a 2-tuple")

    _, size = _read_rank_size(comm)
    allgather = getattr(comm, "allgather", None)
    if callable(allgather):
        gathered = allgather(local)
    elif size == 1:
        gathered = [local]
    else:
        raise DMManagerError("multi-rank communicator must expose allgather for ownership export")
    ranges = np.asarray(gathered, dtype=np.int64)
    if ranges.ndim != 2 or ranges.shape[1] != 2:
        raise DMManagerError("ownership_ranges must have shape (size, 2)")
    return (int(local[0]), int(local[1])), ranges


def _validate_inverse_permutation_pair(
    layout_to_petsc: np.ndarray,
    petsc_to_layout: np.ndarray,
    *,
    total_size: int,
) -> None:
    layout_perm = np.asarray(layout_to_petsc, dtype=np.int64)
    petsc_perm = np.asarray(petsc_to_layout, dtype=np.int64)
    if layout_perm.shape != (int(total_size),) or petsc_perm.shape != (int(total_size),):
        raise DMManagerError("layout/PETSc mappings must have length equal to total_size")
    identity = np.arange(int(total_size), dtype=np.int64)
    if np.unique(layout_perm).size != int(total_size) or np.any(np.sort(layout_perm) != identity):
        raise DMManagerError("layout_to_petsc must be a permutation of 0..total_size-1")
    if np.unique(petsc_perm).size != int(total_size) or np.any(np.sort(petsc_perm) != identity):
        raise DMManagerError("petsc_to_layout must be a permutation of 0..total_size-1")
    if not np.array_equal(layout_perm[petsc_perm], identity):
        raise DMManagerError("layout_to_petsc and petsc_to_layout must be inverse permutations")
    if not np.array_equal(petsc_perm[layout_perm], identity):
        raise DMManagerError("petsc_to_layout and layout_to_petsc must be inverse permutations")


def _build_layout_petsc_mapping(
    *,
    layout: object,
    dm_liq: object,
    dm_if: object,
    dm_gas: object,
    dm_composite: object,
    global_vec_template: object,
    comm: object,
) -> tuple[np.ndarray, np.ndarray]:
    _ = (dm_liq, dm_if, dm_gas, comm)
    total_size = int(getattr(global_vec_template, "getSize")())
    if int(getattr(layout, "total_size")) != total_size:
        raise DMManagerError("layout.total_size does not match DMComposite global size")

    layout_to_petsc_raw = getattr(dm_composite, "layout_to_petsc", None)
    if layout_to_petsc_raw is None:
        layout_to_petsc_raw = getattr(global_vec_template, "layout_to_petsc", None)
    if layout_to_petsc_raw is None:
        layout_to_petsc_raw = np.arange(total_size, dtype=np.int64)

    petsc_to_layout_raw = getattr(dm_composite, "petsc_to_layout", None)
    if petsc_to_layout_raw is None:
        petsc_to_layout_raw = getattr(global_vec_template, "petsc_to_layout", None)
    if petsc_to_layout_raw is None:
        inferred = np.empty(total_size, dtype=np.int64)
        inferred[np.asarray(layout_to_petsc_raw, dtype=np.int64)] = np.arange(total_size, dtype=np.int64)
        petsc_to_layout_raw = inferred

    layout_to_petsc = np.asarray(layout_to_petsc_raw, dtype=np.int64).copy()
    petsc_to_layout = np.asarray(petsc_to_layout_raw, dtype=np.int64).copy()
    _validate_inverse_permutation_pair(
        layout_to_petsc,
        petsc_to_layout,
        total_size=total_size,
    )
    return layout_to_petsc, petsc_to_layout


def _validate_layout_matches_dm_blocks(
    *,
    layout: object,
    n_liq_cells: int,
    liq_dof: int,
    n_if_unknowns: int,
    n_gas_cells: int,
    gas_dof: int,
    total_size: int,
) -> None:
    liq_size = int(n_liq_cells) * int(liq_dof)
    if_size = int(n_if_unknowns)
    gas_size = int(n_gas_cells) * int(gas_dof)

    liq_block = getattr(layout, "liq_block")
    if_block = getattr(layout, "if_block")
    gas_block = getattr(layout, "gas_block")

    if int(liq_block.stop) - int(liq_block.start) != liq_size:
        raise DMManagerError("liquid DM block size does not match layout.liq_block")
    if int(if_block.stop) - int(if_block.start) != if_size:
        raise DMManagerError("interface DM block size does not match layout.if_block")
    if int(gas_block.stop) - int(gas_block.start) != gas_size:
        raise DMManagerError("gas DM block size does not match layout.gas_block")
    if int(getattr(layout, "total_size")) != liq_size + if_size + gas_size:
        raise DMManagerError("layout block sizes do not sum to layout.total_size")
    if int(total_size) != int(getattr(layout, "total_size")):
        raise DMManagerError("DMComposite global size does not match layout.total_size")


def build_iteration_ownership(dm_mgr: DMManager) -> CellOwnership:
    """Build the owned-cell view used by residual/Jacobian assembly."""

    return CellOwnership(
        owned_liq_cells=np.asarray(dm_mgr.liq_owned_cells, dtype=np.int64).copy(),
        owned_gas_cells=np.asarray(dm_mgr.gas_owned_cells, dtype=np.int64).copy(),
        interface_owner_active=bool(dm_mgr.rank == dm_mgr.interface_insert_owner_rank),
    )


def validate_dm_manager(dm_mgr: DMManager, layout: object) -> None:
    """Validate block sizes, ownership metadata, and mapping consistency."""

    if dm_mgr.size <= 0:
        raise DMManagerError("communicator size must be >= 1")
    if dm_mgr.rank < 0 or dm_mgr.rank >= dm_mgr.size:
        raise DMManagerError("rank must satisfy 0 <= rank < size")
    if dm_mgr.interface_owner_rank < 0 or dm_mgr.interface_owner_rank >= dm_mgr.size:
        raise DMManagerError("interface_owner_rank must satisfy 0 <= owner < size")
    if dm_mgr.interface_insert_owner_rank < 0 or dm_mgr.interface_insert_owner_rank >= dm_mgr.size:
        raise DMManagerError("interface_insert_owner_rank must satisfy 0 <= owner < size")
    if dm_mgr.interface_dm_kind != "dmredundant":
        raise DMManagerError("interface_dm_kind must equal 'dmredundant' on the formal mainline")
    if not dm_mgr.interface_dm_replicated:
        raise DMManagerError("dmredundant interface DM must report replicated semantics")
    if dm_mgr.interface_visibility_mode != "redundant_all_ranks":
        raise DMManagerError("interface_visibility_mode must equal 'redundant_all_ranks'")
    if dm_mgr.interface_n_local_expected <= 0:
        raise DMManagerError("interface_n_local_expected must be > 0")
    if dm_mgr.interface_n_local_expected != dm_mgr.n_if_unknowns:
        raise DMManagerError("interface_n_local_expected must match n_if_unknowns")
    if dm_mgr.interface_n_global != dm_mgr.n_if_unknowns:
        raise DMManagerError("interface_n_global must match n_if_unknowns")

    total_size = int(dm_mgr.global_vec_template.getSize())
    _validate_layout_matches_dm_blocks(
        layout=layout,
        n_liq_cells=dm_mgr.n_liq_cells,
        liq_dof=dm_mgr.liq_dof,
        n_if_unknowns=dm_mgr.n_if_unknowns,
        n_gas_cells=dm_mgr.n_gas_cells,
        gas_dof=dm_mgr.gas_dof,
        total_size=total_size,
    )

    if dm_mgr.ownership_ranges.shape != (dm_mgr.size, 2):
        raise DMManagerError("ownership_ranges must have shape (size, 2)")
    if dm_mgr.ownership_range[0] < 0 or dm_mgr.ownership_range[1] < dm_mgr.ownership_range[0]:
        raise DMManagerError("ownership_range must be a valid half-open interval")
    if int(dm_mgr.ownership_ranges[0, 0]) != 0:
        raise DMManagerError("ownership_ranges must start at global row 0")
    if int(dm_mgr.ownership_ranges[-1, 1]) != total_size:
        raise DMManagerError("ownership_ranges must end at the composite global size")
    if not np.all(dm_mgr.ownership_ranges[1:, 0] == dm_mgr.ownership_ranges[:-1, 1]):
        raise DMManagerError("ownership_ranges must be contiguous across ranks")
    if tuple(int(v) for v in dm_mgr.ownership_ranges[dm_mgr.rank]) != tuple(int(v) for v in dm_mgr.ownership_range):
        raise DMManagerError("ownership_ranges[rank] must equal ownership_range for the local rank")

    liq_owned = np.asarray(dm_mgr.liq_owned_cells, dtype=np.int64)
    gas_owned = np.asarray(dm_mgr.gas_owned_cells, dtype=np.int64)
    if liq_owned.ndim != 1 or gas_owned.ndim != 1:
        raise DMManagerError("owned cell arrays must be 1D")
    if liq_owned.size > 0 and (np.any(liq_owned < 0) or np.any(liq_owned >= dm_mgr.n_liq_cells)):
        raise DMManagerError("liq_owned_cells contains out-of-range cell indices")
    if gas_owned.size > 0 and (np.any(gas_owned < 0) or np.any(gas_owned >= dm_mgr.n_gas_cells)):
        raise DMManagerError("gas_owned_cells contains out-of-range cell indices")

    _validate_inverse_permutation_pair(
        dm_mgr.layout_to_petsc,
        dm_mgr.petsc_to_layout,
        total_size=total_size,
    )


def build_dm_manager(
    *,
    layout: object,
    PETSc: object | None = None,
    comm: object | None = None,
    interface_owner_rank: int = 0,
) -> DMManager:
    """Build the PETSc DMComposite and all distributed metadata for one layout."""

    petsc = _get_petsc_provider(PETSc)
    communicator = _get_comm(petsc, comm)
    rank, size = _read_rank_size(communicator)
    if int(interface_owner_rank) < 0 or int(interface_owner_rank) >= int(size):
        raise DMManagerError("interface_owner_rank must satisfy 0 <= owner < communicator size")

    dm_liq = _build_liq_dmda(
        PETSc=petsc,
        comm=communicator,
        n_cells=int(getattr(layout, "n_liq_cells")),
        dof=int(getattr(layout, "liq_cell_width")),
    )
    dm_if, interface_dm_kind, interface_dm_replicated = _build_interface_dm(
        PETSc=petsc,
        comm=communicator,
        n_if_unknowns=int(getattr(layout, "n_if_unknowns")),
        owner_rank=int(interface_owner_rank),
        comm_size=int(size),
    )
    dm_gas = _build_gas_dmda(
        PETSc=petsc,
        comm=communicator,
        n_cells=int(getattr(layout, "n_gas_cells")),
        dof=int(getattr(layout, "gas_cell_width")),
    )
    dm_composite = _compose_dm(
        PETSc=petsc,
        comm=communicator,
        dm_liq=dm_liq,
        dm_if=dm_if,
        dm_gas=dm_gas,
    )

    create_global_vec = getattr(dm_composite, "createGlobalVec", None)
    if not callable(create_global_vec):
        raise DMManagerError("DMComposite does not expose createGlobalVec")
    global_vec_template = create_global_vec()

    liq_owned, liq_corners, liq_ghost = _extract_dmda_cell_ranges(dm_liq)
    gas_owned, gas_corners, gas_ghost = _extract_dmda_cell_ranges(dm_gas)
    ownership_range, ownership_ranges = _extract_global_ownership_ranges(global_vec_template, communicator)
    layout_to_petsc, petsc_to_layout = _build_layout_petsc_mapping(
        layout=layout,
        dm_liq=dm_liq,
        dm_if=dm_if,
        dm_gas=dm_gas,
        dm_composite=dm_composite,
        global_vec_template=global_vec_template,
        comm=communicator,
    )
    own = CellOwnership(
        owned_liq_cells=liq_owned.copy(),
        owned_gas_cells=gas_owned.copy(),
        interface_owner_active=bool(rank == int(interface_owner_rank)),
    )
    dm_mgr = DMManager(
        PETSc=petsc,
        comm=communicator,
        rank=int(rank),
        size=int(size),
        dm_liq=dm_liq,
        dm_if=dm_if,
        dm_gas=dm_gas,
        dm_composite=dm_composite,
        global_vec_template=global_vec_template,
        interface_owner_rank=int(interface_owner_rank),
        interface_insert_owner_rank=int(interface_owner_rank),
        interface_dm_kind=str(interface_dm_kind),
        interface_dm_replicated=bool(interface_dm_replicated),
        interface_visibility_mode="redundant_all_ranks",
        interface_n_local_expected=int(getattr(layout, "n_if_unknowns")),
        interface_n_global=int(getattr(layout, "n_if_unknowns")),
        n_liq_cells=int(getattr(layout, "n_liq_cells")),
        n_gas_cells=int(getattr(layout, "n_gas_cells")),
        n_if_unknowns=int(getattr(layout, "n_if_unknowns")),
        liq_dof=int(getattr(layout, "liq_cell_width")),
        gas_dof=int(getattr(layout, "gas_cell_width")),
        liq_owned_cells=liq_owned,
        gas_owned_cells=gas_owned,
        liq_corners=liq_corners,
        gas_corners=gas_corners,
        liq_ghost_corners=liq_ghost,
        gas_ghost_corners=gas_ghost,
        ownership_range=ownership_range,
        ownership_ranges=ownership_ranges,
        layout_to_petsc=layout_to_petsc,
        petsc_to_layout=petsc_to_layout,
        residual_ownership=own,
        jacobian_ownership=own,
    )
    validate_dm_manager(dm_mgr, layout)
    return dm_mgr


def build_parallel_handles(dm_mgr: DMManager) -> dict[str, object]:
    """Export solver-facing parallel metadata using existing key contracts."""

    mapping_mode = (
        "identity_permutation"
        if np.array_equal(dm_mgr.layout_to_petsc, np.arange(int(dm_mgr.global_vec_template.getSize()), dtype=np.int64))
        else "explicit_permutation"
    )
    return {
        "PETSc": dm_mgr.PETSc,
        "comm": dm_mgr.comm,
        "rank": dm_mgr.rank,
        "size": dm_mgr.size,
        "dm_manager": dm_mgr,
        "dm_composite": dm_mgr.dm_composite,
        "dm": dm_mgr.dm_composite,
        "global_vec_template": dm_mgr.global_vec_template,
        "ownership_range": dm_mgr.ownership_range,
        "ownership_ranges": dm_mgr.ownership_ranges,
        "layout_to_petsc": dm_mgr.layout_to_petsc,
        "petsc_to_layout": dm_mgr.petsc_to_layout,
        "interface_owner_rank": dm_mgr.interface_owner_rank,
        "interface_owner_active": bool(dm_mgr.rank == dm_mgr.interface_insert_owner_rank),
        "interface_insert_owner_rank": dm_mgr.interface_insert_owner_rank,
        "interface_dm_kind": dm_mgr.interface_dm_kind,
        "interface_dm_replicated": dm_mgr.interface_dm_replicated,
        "interface_visibility_mode": dm_mgr.interface_visibility_mode,
        "interface_n_local_expected": dm_mgr.interface_n_local_expected,
        "interface_n_global": dm_mgr.interface_n_global,
        "n_if_unknowns": dm_mgr.n_if_unknowns,
        "layout_mapping_mode": mapping_mode,
    }


__all__ = [
    "CellOwnership",
    "DMManager",
    "DMManagerError",
    "build_dm_manager",
    "build_iteration_ownership",
    "build_parallel_handles",
    "validate_dm_manager",
]
