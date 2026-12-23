"""Cargador ligero (lazy) del último checkpoint Laya-Lite FSPL expuesto como 'Laya-RIS'."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
AGENTIC_RIS_ROOT = WORKSPACE_ROOT / "agentic-ris"
AGENTIC_RIS_SRC = AGENTIC_RIS_ROOT / "src"
SURPRISE_SRC = WORKSPACE_ROOT / "surpRISe" / "src"

DEFAULT_LAYA_LITE_DIR = (
    AGENTIC_RIS_ROOT / "laya_ris_experiments" / "range20_fspl" / "laya_lite_fspl_prot"
)
FALLBACK_LAYA_LITE_DIR = (
    AGENTIC_RIS_ROOT / "laya_ris_experiments" / "range20_fspl" / "laya_lite_fspl"
)


class LayaRISRunner:
    """Ejecuta inferencia rápida con el último modelo LayaV6LiteModel (4 capas) en marco boresight 'y'."""

    def __init__(self, exp_dir: Optional[Path] = None, device: str = "auto") -> None:
        for p in (AGENTIC_RIS_SRC, SURPRISE_SRC):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

        import torch
        import yaml

        from laya_ris.config import deep_update, load_config
        from laya_ris.observations.sensing import true_rtt_ns
        from laya_ris.observations.text import TextFormatter, to_structured
        from laya_ris.ris_policy.geometry import RISGeometry
        from laya_ris.ris_policy.set_policy_v6_lite import LayaV6LiteModel
        from laya_ris.scenarios.geometry import vec_to_dir
        from laya_ris.scenarios.schema import (
            Observation,
            PhysicalScenario,
            RISConfig as LayaRISConfig,
            UE,
            UEObservation,
        )
        from laya_ris.training.data import Item

        self._torch = torch
        self._true_rtt_ns = true_rtt_ns
        self._to_structured = to_structured
        self._vec_to_dir = vec_to_dir
        self._RISGeometry = RISGeometry
        self._LayaRISConfig = LayaRISConfig
        self._Observation = Observation
        self._PhysicalScenario = PhysicalScenario
        self._UE = UE
        self._UEObservation = UEObservation
        self._Item = Item
        self._synced_freq_hz: Optional[float] = None

        target_dir = Path(exp_dir) if exp_dir is not None else DEFAULT_LAYA_LITE_DIR
        if not (target_dir / "checkpoint_best.pt").exists():
            if (FALLBACK_LAYA_LITE_DIR / "checkpoint_best.pt").exists():
                target_dir = FALLBACK_LAYA_LITE_DIR
            else:
                raise FileNotFoundError(
                    f"No se encontró checkpoint_best.pt de Laya-RIS en {target_dir}"
                )
        self.exp_dir = target_dir

        cfg = load_config()
        fspl_yaml = AGENTIC_RIS_ROOT / "configs" / "experiments" / "reward_fspl.yaml"
        if fspl_yaml.exists():
            cfg = deep_update(copy.deepcopy(cfg), yaml.safe_load(fspl_yaml.read_text(encoding="utf-8")))

        # Snapshot offline de HuggingFace si existe
        snapshot_dir = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--convaiinnovations--laya"
            / "snapshots"
            / "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"
        )
        if snapshot_dir.exists():
            cfg["laya_backbone"]["model_id"] = str(snapshot_dir)

        # Leer hiperparámetros exactos del entrenamiento desde config.json
        run_args: Dict[str, Any] = {}
        cfg_json_path = self.exp_dir / "config.json"
        if cfg_json_path.exists():
            with open(cfg_json_path, "r", encoding="utf-8") as f:
                run_args = json.load(f).get("args", {})

        reader_cand = self.exp_dir / "reader_lite.pt"
        reader_path = str(reader_cand) if reader_cand.exists() else None

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        vram_gb = 0.0
        if self.device == "cuda" and torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

        self.ris_schema_cfg = LayaRISConfig.from_dict(cfg["scenarios"]["ris"])
        self.model = LayaV6LiteModel(
            cfg=cfg,
            ris_cfg=self.ris_schema_cfg,
            encoder=str(run_args.get("encoder", "laya")),
            reader_path=reader_path,
            prune_layers=int(run_args.get("prune_layers", 4)),
            lora_rank=int(run_args.get("lora_rank", 16)),
            use_decision_layers=False,
            hidden=192,
            basis_rank=int(run_args.get("basis_rank", 64)),
            max_residual=float(run_args.get("max_residual", 1.5)),
            device=self.device,
        )

        ckpt = torch.load(
            self.exp_dir / "checkpoint_best.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.model.load_trainable_state(ckpt["state"])
        self.model.eval()
        self.model.prepare_fast_inference(
            use_cuda_graph=False,
            offload_embeddings=(self.device == "cuda" and vram_gb < 6.0),
        )

        self.formatter = TextFormatter({
            "template_version": "v1",
            "randomize_ue_order": False,
            "paraphrase": False,
        })

        # Warmup único para estabilizar kernels
        self.predict_mask(
            tx_pos=(0.0, 1.1, 0.0),
            ue_positions=[(-0.5, 1.6, 0.0)],
            weights=[1.0],
            freq_hz=28.0e9,
            boresight="y",
        )

    @staticmethod
    def _to_laya_frame(coords: np.ndarray, boresight: str = "y") -> np.ndarray:
        """Convierte coordenadas del laboratorio (boresight +Y) al marco canónico (+Z)."""
        arr = np.asarray(coords, dtype=float)
        b = boresight.lower().strip()
        if b == "y":
            if arr.ndim == 1:
                return np.array([-arr[0], arr[2], arr[1]], dtype=float)
            return np.stack([-arr[:, 0], arr[:, 2], arr[:, 1]], axis=-1)
        if b == "x":
            if arr.ndim == 1:
                return np.array([arr[1], arr[2], arr[0]], dtype=float)
            return np.stack([arr[:, 1], arr[:, 2], arr[:, 0]], axis=-1)
        return arr.copy()

    def _sync_lab_geometry(self, freq_hz: float) -> None:
        """Sincroniza la geometría interna de Laya-RIS con la RIS del laboratorio (delta = lambda/2)."""
        f_hz = float(freq_hz)
        if self._synced_freq_hz is not None and abs(f_hz - self._synced_freq_hz) < 1.0:
            return
        lam = 299792458.0 / f_hz
        lab_cfg = self._LayaRISConfig(
            nrow=self.ris_schema_cfg.nrow,
            ncol=self.ris_schema_cfg.ncol,
            fc=f_hz,
            delta_h=lam / 2.0,
            delta_v=lam / 2.0,
            dx=0.47 * lam,
            dy=0.47 * lam,
            phase_states={0: 0.0, 1: float(np.pi)},
            att_states={0: 1.0, 1: 1.0},
            radiation_factor=1.0,
        )
        self.ris_schema_cfg = lab_cfg
        self.model.policy.geom = self._RISGeometry(lab_cfg).to(self.device)
        self._synced_freq_hz = f_hz

    def predict_mask(
        self,
        tx_pos: Sequence[float],
        ue_positions: Sequence[Sequence[float]],
        weights: Optional[Sequence[float]] = None,
        freq_hz: float = 28.0e9,
        boresight: str = "y",
    ) -> Dict[str, Any]:
        """Infiere la máscara 40x40 (0/1) con Laya-RIS."""
        self._sync_lab_geometry(freq_hz)
        tx_lab = np.asarray(tx_pos, dtype=float).reshape(3)
        ue_lab = np.asarray(ue_positions, dtype=float).reshape(-1, 3)
        k_ues = ue_lab.shape[0]

        tx_laya = self._to_laya_frame(tx_lab, boresight=boresight)
        ue_laya = self._to_laya_frame(ue_lab, boresight=boresight)

        w_list = list(weights) if weights is not None else [1.0] * k_ues
        max_w = max(w_list) if w_list else 1.0
        min_w = min(w_list) if w_list else 1.0

        ues_scen = []
        for k in range(k_ues):
            is_high = (k_ues > 1) and (max_w - min_w > 0.12) and (w_list[k] >= max_w - 1e-6)
            prio = "high" if is_high else "normal"
            w_val = 2.0 if is_high else 1.0
            ues_scen.append(
                self._UE(uid=k, position=ue_laya[k].tolist(), priority=prio, weight=w_val)
            )

        scenario = self._PhysicalScenario(
            scenario_id="vna_ris_lab",
            family_id="manual",
            split="inference",
            ris=self.ris_schema_cfg,
            tx_position=tx_laya.tolist(),
            tx_gain_dbi=15.7,
            rx_gain_dbi=0.0,
            ues=ues_scen,
            protected=[],
        )

        inc_az, inc_el, tx_r = self._vec_to_dir(tx_laya)
        ue_obs_list = []
        for k, u in enumerate(ues_scen):
            az, el, _ = self._vec_to_dir(ue_laya[k])
            rtt = self._true_rtt_ns(scenario, ue_laya[k])
            ue_obs_list.append(
                self._UEObservation(
                    uid=k,
                    priority=u.priority,
                    az_deg=float(az),
                    el_deg=float(el),
                    aoa_sigma_deg=1.0,
                    rtt_ns=float(rtt),
                    rtt_sigma_ns=0.5,
                )
            )

        obs = self._Observation(
            scenario_id="vna_ris_lab",
            fc_ghz=float(freq_hz) / 1e9,
            nrow=self.ris_schema_cfg.nrow,
            ncol=self.ris_schema_cfg.ncol,
            incident_az_deg=float(inc_az),
            incident_el_deg=float(inc_el),
            incident_sigma_deg=1.0,
            tx_range_m=float(tx_r),
            ues=ue_obs_list,
            protected=[],
            rtt_bias_ns=0.0,
        )

        text, order = self.formatter.render_ordered(obs, paraphrase=False)
        structured = self._to_structured(obs, order)
        item = self._Item(scenario=scenario, obs=obs, text=text, structured=structured, order=order)

        if self.device == "cuda":
            self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self._torch.inference_mode():
            mask_flat = np.asarray(self.model.act_mask(item), dtype=int)
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mask_2d = mask_flat.reshape(self.ris_schema_cfg.nrow, self.ris_schema_cfg.ncol)
        return {
            "mask": mask_2d,
            "latency_ms": elapsed_ms,
            "device": self.device,
        }
