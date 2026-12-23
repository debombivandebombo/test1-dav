"""Lanzador de la aplicación didáctica VNA + RIS 40x40."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mpl_cache"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aplicación didáctica para visualizar señales VNA, configuración RIS y mapa de calor."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--demo",
        action="store_true",
        help="Arranca en modo simulación acoplado a la escena RIS (por defecto).",
    )
    mode_group.add_argument(
        "--vna",
        action="store_true",
        help="Intenta conectar directamente con el VNA Keysight del laboratorio.",
    )
    parser.add_argument(
        "--vna-resource",
        type=str,
        default="",
        help="Dirección VISA opcional del VNA Keysight (ej. TCPIP0::LABTOP::hislip0::INSTR).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Ejecuta verificación sin ventana visible usando backend Agg.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="",
        help="Directorio opcional para guardar vistas PNG durante --self-test.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import matplotlib

    if args.self_test:
        matplotlib.use("Agg")
    else:
        matplotlib.use("TkAgg")

    from vna_ris_lab import VNARISLabApp

    demo_mode = not args.vna
    app = VNARISLabApp(
        demo_mode=demo_mode,
        headless=args.self_test,
        vna_resource=args.vna_resource,
    )

    if args.self_test:
        info_wmmse = app.apply_ris_configuration(algorithm="wmmse_mm", force_local_only=True)
        info_overlay = app.apply_ris_configuration(algorithm="overlay", force_local_only=True)
        info_laya = app.apply_ris_configuration(algorithm="laya_ris", force_local_only=True)
        app.load_preset_scene("2ue_asym")
        print(
            f"[SELF-TEST] wmmse_mm={info_wmmse['latency_ms']:.1f}ms | "
            f"overlay={info_overlay['latency_ms']:.1f}ms | "
            f"laya_ris={info_laya['latency_ms']:.1f}ms | "
            f"titles=({app.ax_dl.get_title()}, {app.ax_ul.get_title()})"
        )
        if args.snapshot_dir:
            saved = app.save_diagnostic_snapshots(Path(args.snapshot_dir))
            print(f"[SELF-TEST] Capturas guardadas: {[str(p) for p in saved]}")
        app.on_close()
        return 0

    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
