from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def _as_scalar(data: np.lib.npyio.NpzFile, key: str, default: object = "") -> object:
    if key not in data.files:
        return default
    value = data[key]
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    if np.isscalar(value):
        return value.item() if hasattr(value, "item") else value
    return default


def _as_array(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray | None:
    if key not in data.files:
        return None
    return np.asarray(data[key])


def _normalize_row(row: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in row.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float):
            if np.isnan(value):
                normalized[key] = "nan"
                continue
            if np.isposinf(value):
                normalized[key] = "inf"
                continue
            if np.isneginf(value):
                normalized[key] = "-inf"
                continue
        normalized[key] = value
    return normalized


def _write_dict_rows(path: Path, rows: Iterable[dict[str, object]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(_normalize_row(row))


def _default_species_names(prefix: str, n_species: int) -> list[str]:
    return [f"{prefix}_{i}" for i in range(int(n_species))]


def _parse_species_names(value: str | None, *, prefix: str, n_species: int) -> list[str]:
    if value is None or value.strip() == "":
        return _default_species_names(prefix, n_species)
    names = [part.strip() for part in value.split(",") if part.strip()]
    if len(names) != int(n_species):
        raise ValueError(
            f"{prefix} names count mismatch: expected {n_species}, got {len(names)}"
        )
    return names


def _load_species_names_from_mapping(npz_path: Path) -> tuple[list[str] | None, list[str] | None]:
    mapping_path = npz_path.parent / "mapping.json"
    if not mapping_path.exists():
        return None, None
    try:
        payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None
    species_order = payload.get("species_order", {})
    liq = species_order.get("liquid")
    gas = species_order.get("gas_full")
    liq_names = [str(name) for name in liq] if isinstance(liq, list) else None
    gas_names = [str(name) for name in gas] if isinstance(gas, list) else None
    return liq_names, gas_names


def export_snapshot_npz_to_csv(
    npz_path: Path,
    *,
    out_dir: Path | None = None,
    yl_names: list[str] | None = None,
    yg_names: list[str] | None = None,
) -> Path:
    npz_path = Path(npz_path).resolve()
    if out_dir is None:
        out_dir = npz_path.with_suffix("")
        out_dir = out_dir.parent / f"{out_dir.name}_csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(npz_path, allow_pickle=False) as data:
        Tl = _as_array(data, "Tl")
        Tg = _as_array(data, "Tg")
        Yl = _as_array(data, "Yl")
        Yg = _as_array(data, "Yg")
        r_c = _as_array(data, "r_c")
        r_f = _as_array(data, "r_f")
        rho_l = _as_array(data, "rho_l")
        rho_g = _as_array(data, "rho_g")
        h_l = _as_array(data, "h_l")
        h_g = _as_array(data, "h_g")

        n_liq = int(_as_scalar(data, "Nl", Tl.shape[0] if Tl is not None else 0))
        n_gas = int(_as_scalar(data, "Ng", Tg.shape[0] if Tg is not None else 0))
        iface_f = int(_as_scalar(data, "iface_f", n_liq))

        mapped_yl_names, mapped_yg_names = _load_species_names_from_mapping(npz_path)
        yl_headers = yl_names or mapped_yl_names or _default_species_names("Yl", 0 if Yl is None else int(Yl.shape[1]))
        yg_headers = yg_names or mapped_yg_names or _default_species_names("Yg", 0 if Yg is None else int(Yg.shape[1]))

        summary_rows = [
            {"name": "snapshot_path", "value": str(npz_path)},
            {"name": "snapshot_kind", "value": _as_scalar(data, "snapshot_kind", "")},
            {"name": "step_id", "value": _as_scalar(data, "step_id", "")},
            {"name": "t", "value": _as_scalar(data, "t", "")},
            {"name": "Ts", "value": _as_scalar(data, "Ts", "")},
            {"name": "Rd", "value": _as_scalar(data, "Rd", "")},
            {"name": "mpp", "value": _as_scalar(data, "mpp", "")},
            {"name": "Nl", "value": n_liq},
            {"name": "Ng", "value": n_gas},
            {"name": "iface_f", "value": iface_f},
            {"name": "layout_total_size", "value": _as_scalar(data, "layout_total_size", "")},
            {"name": "liquid_species_order", "value": ",".join(yl_headers)},
            {"name": "gas_species_order", "value": ",".join(yg_headers)},
        ]
        _write_dict_rows(out_dir / "summary.csv", summary_rows, fieldnames=["name", "value"])

        liquid_rows: list[dict[str, object]] = []
        if Tl is not None:
            for i in range(int(Tl.shape[0])):
                row: dict[str, object] = {
                    "liquid_cell": i,
                    "global_cell": i,
                    "r_c": "" if r_c is None else float(r_c[i]),
                    "Tl": float(Tl[i]),
                    "rho_l": "" if rho_l is None else float(rho_l[i]),
                    "h_l": "" if h_l is None else float(h_l[i]),
                }
                if Yl is not None:
                    for col, name in enumerate(yl_headers):
                        row[name] = float(Yl[i, col])
                liquid_rows.append(row)
        liquid_fields = ["liquid_cell", "global_cell", "r_c", "Tl", "rho_l", "h_l", *yl_headers]
        _write_dict_rows(out_dir / "liquid_cells.csv", liquid_rows, fieldnames=liquid_fields)

        gas_rows: list[dict[str, object]] = []
        if Tg is not None:
            for j in range(int(Tg.shape[0])):
                global_cell = n_liq + j
                row = {
                    "gas_cell": j,
                    "global_cell": global_cell,
                    "r_c": "" if r_c is None else float(r_c[global_cell]),
                    "Tg": float(Tg[j]),
                    "rho_g": "" if rho_g is None else float(rho_g[j]),
                    "h_g": "" if h_g is None else float(h_g[j]),
                }
                if Yg is not None:
                    for col, name in enumerate(yg_headers):
                        row[name] = float(Yg[j, col])
                gas_rows.append(row)
        gas_fields = ["gas_cell", "global_cell", "r_c", "Tg", "rho_g", "h_g", *yg_headers]
        _write_dict_rows(out_dir / "gas_cells.csv", gas_rows, fieldnames=gas_fields)

        face_rows: list[dict[str, object]] = []
        if r_f is not None:
            for i in range(int(r_f.shape[0])):
                face_rows.append(
                    {
                        "face": i,
                        "r_f": float(r_f[i]),
                        "is_interface_face": bool(i == iface_f),
                    }
                )
        _write_dict_rows(out_dir / "faces.csv", face_rows, fieldnames=["face", "r_f", "is_interface_face"])

    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export paper_v1 snapshot NPZ data to human-readable CSV tables.")
    parser.add_argument("npz_path", type=Path, help="Path to a snapshot NPZ file, for example initial_state_t0.npz")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write CSV files into. Default: <npz_stem>_csv next to the NPZ.",
    )
    parser.add_argument(
        "--yl-names",
        type=str,
        default=None,
        help="Comma-separated liquid species column names. Default: Yl_0,Yl_1,...",
    )
    parser.add_argument(
        "--yg-names",
        type=str,
        default=None,
        help="Comma-separated gas species column names. Default: Yg_0,Yg_1,...",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    with np.load(args.npz_path, allow_pickle=False) as data:
        yl = _as_array(data, "Yl")
        yg = _as_array(data, "Yg")
        mapped_yl_names, mapped_yg_names = _load_species_names_from_mapping(args.npz_path.resolve())
        yl_names = _parse_species_names(
            args.yl_names if args.yl_names is not None else (",".join(mapped_yl_names) if mapped_yl_names else None),
            prefix="Yl",
            n_species=0 if yl is None else int(yl.shape[1]),
        )
        yg_names = _parse_species_names(
            args.yg_names if args.yg_names is not None else (",".join(mapped_yg_names) if mapped_yg_names else None),
            prefix="Yg",
            n_species=0 if yg is None else int(yg.shape[1]),
        )
    out_dir = export_snapshot_npz_to_csv(
        args.npz_path,
        out_dir=args.out_dir,
        yl_names=yl_names,
        yg_names=yg_names,
    )
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
