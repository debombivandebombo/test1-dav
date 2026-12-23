"""Motor físico RIS 40x40 (boresight Y), baselines clásicos verificados y Laya-RIS."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Permitir importar ris_beamforming_controller desde test1-dav
_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from ris_beamforming_controller import (
    RISConfig,
    RISCoordinateController,
    RISServerController,
)

C_LIGHT = 299792458.0
DEFAULT_RIS_IP = "192.168.100.3"
DEFAULT_RIS_PORT = 17000
DEFAULT_FREQ_GHZ = 28.0
DEFAULT_TX_POS = (0.0, 1.1, 0.0)
DEFAULT_UE1_POS = (-0.50, 1.40, 0.0)
DEFAULT_UE2_POS = (0.75, 1.85, 0.0)

HEATMAP_X_RANGE = (-3.5, 3.5)
HEATMAP_Y_RANGE = (0.25, 4.5)
HEATMAP_NX = 64
HEATMAP_NY = 64

MAX_USERS = 2

# Catálogo exacto de algoritmos disponibles en la práctica
ALGORITHM_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("wmmse_mm", "WMMSE-MM (1-2 UEs)"),
    ("overlay", "Superposición Física (1-2 UEs)"),
    ("1d_search", "surpRISe: 1D Search (1 UE)"),
    ("direct_disc", "surpRISe: Direct Disc (1 UE)"),
    ("laya_ris", "Laya-RIS (1-2 UEs)"),
)

PRESET_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("uniform_0", "Todo 0 (0°)"),
    ("uniform_1", "Todo 1 (180°)"),
    ("checkerboard", "Ajedrez"),
    ("random", "Aleatorio"),
)

VALID_ALGORITHMS = {k for k, _ in ALGORITHM_CHOICES} | {k for k, _ in PRESET_CHOICES}
SURPRISE_1UE_ALGORITHMS = {"1d_search", "direct_disc"}


def polar_to_cart_xy(
    angle_deg: float,
    distance_m: float,
    z_m: float = 0.0,
) -> Tuple[float, float, float]:
    """Convierte (ángulo azimut en grados, distancia en metros) con elevación nula a [X, Y, Z].

    Convenio boresight +Y:
      - angle_deg = 0° apunta directamente hacia +Y (X = 0, Y = r)
      - angle_deg > 0° hacia +X (derecha), angle_deg < 0° hacia -X (izquierda)
    """
    r = max(float(distance_m), 0.15)
    rad = np.deg2rad(float(angle_deg))
    x = float(r * np.sin(rad))
    y = float(r * np.cos(rad))
    return (x, y, float(z_m))


def cart_to_polar_xy(x: float, y: float) -> Tuple[float, float]:
    """Convierte coordenadas [X, Y] en plano horizontal (boresight +Y) a (ángulo_deg, distancia_m)."""
    x_f = float(x)
    y_f = max(float(y), 1e-6)
    r = float(np.hypot(x_f, y_f))
    ang_deg = float(np.rad2deg(np.arctan2(x_f, y_f)))
    return (ang_deg, r)


def sample_random_asymmetric_2ues(
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Genera una configuración aleatoria asimétrica de 2 UEs dentro del margen válido de la RIS."""
    gen = rng if rng is not None else np.random.default_rng()

    for _ in range(120):
        az1 = float(gen.uniform(-48.0, 48.0))
        az2 = float(gen.uniform(-48.0, 48.0))
        # Separación angular clara y no simétrica respecto al eje 0°
        if abs(az1 - az2) < 22.0:
            continue
        if abs(az1 + az2) < 10.0:
            continue

        r1 = float(gen.uniform(1.35, 3.65))
        r2 = float(gen.uniform(1.35, 3.65))
        if abs(r1 - r2) < 0.45:
            continue

        x1, y1, _ = polar_to_cart_xy(az1, r1, 0.0)
        x2, y2, _ = polar_to_cart_xy(az2, r2, 0.0)
        if not (
            HEATMAP_X_RANGE[0] + 0.35 <= x1 <= HEATMAP_X_RANGE[1] - 0.35
            and HEATMAP_X_RANGE[0] + 0.35 <= x2 <= HEATMAP_X_RANGE[1] - 0.35
            and 0.65 <= y1 <= HEATMAP_Y_RANGE[1] - 0.35
            and 0.65 <= y2 <= HEATMAP_Y_RANGE[1] - 0.35
        ):
            continue

        w1 = float(np.round(gen.uniform(0.35, 0.65), 2))
        return {
            "ue1_angle_deg": round(az1, 1),
            "ue1_dist_m": round(r1, 2),
            "ue2_angle_deg": round(az2, 1),
            "ue2_dist_m": round(r2, 2),
            "weight_share": w1,
        }

    # Respaldo determinista si el muestreo no convergiera
    return {
        "ue1_angle_deg": -34.0,
        "ue1_dist_m": 2.15,
        "ue2_angle_deg": 21.0,
        "ue2_dist_m": 3.05,
        "weight_share": 0.60,
    }


class RISLabEngine:
    """Gestiona geometría RIS 40x40, algoritmos verificados, Laya-RIS, mapa 2D y UDP opcional."""

    def __init__(
        self,
        server_ip: str = DEFAULT_RIS_IP,
        server_port: int = DEFAULT_RIS_PORT,
        freq_hz: float = DEFAULT_FREQ_GHZ * 1e9,
        tx_pos: Sequence[float] = DEFAULT_TX_POS,
        ris_nx: int = 40,
        ris_ny: int = 40,
        boresight: str = "y",
        grid_nx: int = HEATMAP_NX,
        grid_ny: int = HEATMAP_NY,
        x_range: Tuple[float, float] = HEATMAP_X_RANGE,
        y_range: Tuple[float, float] = HEATMAP_Y_RANGE,
        z_plane: float = 0.0,
    ) -> None:
        self.server_ip = str(server_ip).strip()
        self.server_port = int(server_port)
        self.boresight = str(boresight).lower().strip() or "y"
        self.ris_nx = int(ris_nx)
        self.ris_ny = int(ris_ny)

        self.controller = RISCoordinateController(
            server_ip=self.server_ip,
            server_port=self.server_port,
            freq_hz=float(freq_hz),
            ris_nx=self.ris_nx,
            ris_ny=self.ris_ny,
            ris_bits=1,
            tx_pos=tx_pos,
            ris_pos=(0.0, 0.0, 0.0),
            boresight=self.boresight,
            optimizer="1d_search",
            polarization_mode="vh",
        )
        self.server_ctrl = RISServerController(ip=self.server_ip, port=self.server_port)
        self._udp_connected = False
        self._laya_runner = None
        self._laya_lock = threading.Lock()

        # Configuración de malla 2D en plano horizontal X-Y (boresight Y)
        self.grid_nx = int(grid_nx)
        self.grid_ny = int(grid_ny)
        self.x_range = (float(x_range[0]), float(x_range[1]))
        self.y_range = (float(y_range[0]), float(y_range[1]))
        self.z_plane = float(z_plane)

        self.gx = np.linspace(self.x_range[0], self.x_range[1], self.grid_nx)
        self.gy = np.linspace(self.y_range[0], self.y_range[1], self.grid_ny)
        self._grid_cache_key: Optional[Tuple[Any, ...]] = None
        self._A_grid: Optional[np.ndarray] = None
        self._p_ref_grid: Optional[np.ndarray] = None

        self._offsets_16 = np.exp(-1j * np.linspace(0.0, np.pi, 16, endpoint=False))
        self._offsets_36 = np.exp(-1j * np.linspace(0.0, np.pi, 36, endpoint=False))
        self._rng = np.random.default_rng()

        self._ensure_grid_cache()

    @property
    def tx_pos(self) -> np.ndarray:
        return self.controller.tx_pos.copy()

    @property
    def freq_hz(self) -> float:
        return float(self.controller.freq_hz)

    @property
    def is_udp_connected(self) -> bool:
        return self._udp_connected

    @property
    def is_laya_loaded(self) -> bool:
        return self._laya_runner is not None

    def set_endpoint(self, server_ip: str, server_port: int) -> None:
        new_ip = str(server_ip).strip() or DEFAULT_RIS_IP
        new_port = int(server_port)
        if (new_ip, new_port) != (self.server_ip, self.server_port):
            self._udp_connected = False
        self.server_ip = new_ip
        self.server_port = new_port
        self.controller.set_endpoint(new_ip, new_port)
        self.server_ctrl.addr = (new_ip, new_port)

    def update_scene(
        self,
        tx_pos: Optional[Sequence[float]] = None,
        freq_hz: Optional[float] = None,
        z_plane: Optional[float] = None,
    ) -> None:
        """Actualiza TX, frecuencia o plano Z del mapa de calor, recalculando caché si cambia."""
        self.controller.set_scene_parameters(
            tx_pos=tx_pos,
            freq_hz=freq_hz,
            boresight=self.boresight,
        )
        if z_plane is not None:
            self.z_plane = float(z_plane)
        self._ensure_grid_cache()

    def _validate_ue_positions(
        self,
        ue_positions: Sequence[Sequence[float]],
        weights: Optional[Sequence[float]] = None,
        allow_empty: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(ue_positions) == 0:
            if allow_empty:
                return np.empty((0, 3), dtype=float), np.empty((0,), dtype=float)
            raise ValueError("Debe especificarse al menos 1 usuario activo (UE 1 o UE 2).")

        arr = np.asarray(ue_positions, dtype=float)
        if arr.ndim == 1:
            if arr.size != 3:
                raise ValueError("Cada usuario debe tener coordenadas [x, y, z].")
            arr = arr.reshape(1, 3)
        elif arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("Formato de posiciones UE inválido: se esperaba (K, 3).")

        k_ues = arr.shape[0]
        if k_ues > MAX_USERS:
            raise ValueError(
                f"Se permiten como máximo {MAX_USERS} usuarios además del TX (recibidos: {k_ues})."
            )

        if weights is None:
            w = np.ones(k_ues, dtype=float)
        else:
            w = np.asarray(weights, dtype=float).reshape(-1)
            if w.size != k_ues:
                raise ValueError(
                    f"El número de pesos ({w.size}) no coincide con el número de usuarios ({k_ues})."
                )
            w = np.maximum(w, 0.05)
        w = w / np.sum(w) * float(k_ues)
        return arr, w

    def _ensure_grid_cache(self) -> None:
        tx_tuple = tuple(np.round(self.controller.tx_pos, 6).tolist())
        key = (tx_tuple, round(self.controller.freq_hz, 1), round(self.z_plane, 6), self.grid_nx, self.grid_ny)
        if self._grid_cache_key == key and self._A_grid is not None and self._p_ref_grid is not None:
            return

        xx, yy = np.meshgrid(self.gx, self.gy)
        pts = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, self.z_plane)], axis=1)

        elem_coords = self.controller.elem_coords
        normal = self.controller.normal_vec
        k0 = self.controller.k0
        sqrt_g_rx = np.sqrt(10.0 ** (self.controller.rx_gain_dbi / 10.0))
        area_factor = np.sqrt(self.controller.dx * self.controller.dy) / (4.0 * np.pi)
        g_tx = self.controller.G_channel[:, 0]

        n_pts = pts.shape[0]
        n_elem = elem_coords.shape[0]
        c_mat = np.empty((n_pts, n_elem), dtype=np.complex64)
        p_ref = np.empty(n_pts, dtype=np.float32)

        chunk = 512
        for start in range(0, n_pts, chunk):
            stop = min(start + chunk, n_pts)
            p_blk = pts[start:stop]
            vec = p_blk[:, None, :] - elem_coords[None, :, :]
            d = np.linalg.norm(vec, axis=2)
            d_safe = np.maximum(d, 1e-6)
            dot_n = vec @ normal
            cos_rx = np.clip(np.abs(dot_n) / d_safe, 1e-6, 1.0)
            front = np.where(dot_n >= 0.0, 1.0, 0.0)
            h_rx = (sqrt_g_rx * area_factor * np.sqrt(cos_rx) * front / d_safe) * np.exp(-1j * k0 * d_safe)
            c_blk = h_rx * g_tx[None, :]
            c_mat[start:stop] = c_blk.astype(np.complex64)
            p_ref[start:stop] = np.maximum(np.sum(np.abs(c_blk), axis=1) ** 2, 1e-30).astype(np.float32)

        self._A_grid = c_mat
        self._p_ref_grid = p_ref.reshape(self.grid_ny, self.grid_nx)
        self._grid_cache_key = key

    def _cascaded_channel(self, ue_arr: np.ndarray) -> np.ndarray:
        """Retorna matriz C de shape (K, N) tal que H_eff = C @ gamma, con gamma in {+1, -1}."""
        h_r = self.controller._compute_ris_to_rx_channel(ue_arr)
        g_tx = self.controller.G_channel[:, 0:1]
        return (h_r * g_tx).T

    def _quantize_best_offset(
        self,
        cont_vec: np.ndarray,
        c_mat: np.ndarray,
        weights: np.ndarray,
        offsets: np.ndarray,
    ) -> np.ndarray:
        p_refs = np.maximum(np.sum(np.abs(c_mat), axis=1) ** 2, 1e-30)
        bits_cand = np.where((cont_vec[None, :] * offsets[:, None]).real >= 0.0, 0, 1).astype(np.int8)
        gamma_cand = np.where(bits_cand == 0, 1.0, -1.0)
        h_cand = gamma_cand @ c_mat.T
        p_cand = self.controller.p_tx_w * (np.abs(h_cand) ** 2)
        snr = p_cand / self.controller.sigma2_w
        wsr = np.sum(weights[None, :] * np.log2(1.0 + snr), axis=1)
        if c_mat.shape[0] == 2:
            s_cand = (np.abs(h_cand) ** 2) / p_refs[None, :]
            min_bonus = 0.08 * np.min(10.0 * np.log10(np.maximum(s_cand, 1e-9)), axis=1)
            scores = wsr + min_bonus
        else:
            scores = wsr
        best_idx = int(np.argmax(scores))
        return bits_cand[best_idx].astype(int)

    def _compute_wmmse_mm(
        self,
        c_mat: np.ndarray,
        weights: np.ndarray,
        max_iter: int = 50,
    ) -> np.ndarray:
        a_mat = c_mat.conj().T
        p_tx = self.controller.p_tx_w
        sigma2 = self.controller.sigma2_w

        theta = np.exp(1j * np.angle(a_mat @ weights))
        prev_wsr = -1.0
        for _ in range(max_iter):
            h_eff = c_mat @ theta
            snr = (p_tx * (np.abs(h_eff) ** 2)) / sigma2
            wsr = float(np.sum(weights * np.log2(1.0 + snr)))
            if prev_wsr >= 0.0 and abs(wsr - prev_wsr) < 1e-6:
                break
            prev_wsr = wsr

            rx_sig = np.sqrt(p_tx) * h_eff
            u = rx_sig / (np.abs(rx_sig) ** 2 + sigma2)
            mse = np.maximum(1.0 - np.real(u.conj() * rx_sig), 1e-12)
            rho = weights / mse

            w_u = rho * (np.abs(u) ** 2) * p_tx
            b_mat = a_mat * np.sqrt(w_u)[None, :]
            v_vec = a_mat @ (rho * u.conj() * np.sqrt(p_tx))

            gram_k = b_mat.conj().T @ b_mat
            gram_k = 0.5 * (gram_k + gram_k.conj().T)
            lam_max = float(np.max(np.linalg.eigvalsh(gram_k)))
            for _ in range(25):
                u_theta = b_mat @ (b_mat.conj().T @ theta)
                z = (lam_max * theta - u_theta) + v_vec
                theta = np.exp(1j * np.angle(z))

        mask_1d = self._quantize_best_offset(theta.conj(), c_mat, weights, self._offsets_16)
        return mask_1d.reshape(self.ris_ny, self.ris_nx)

    def _compute_overlay(self, c_mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
        c_norm = c_mat / np.maximum(np.abs(c_mat), 1e-18)
        comb = np.sum(weights[:, None] * np.conj(c_norm), axis=0)
        mask_1d = self._quantize_best_offset(comb.conj(), c_mat, weights, self._offsets_36)
        return mask_1d.reshape(self.ris_ny, self.ris_nx)

    def _compute_preset(self, preset: str) -> np.ndarray:
        if preset == "uniform_0":
            return np.zeros((self.ris_ny, self.ris_nx), dtype=int)
        if preset == "uniform_1":
            return np.ones((self.ris_ny, self.ris_nx), dtype=int)
        if preset == "checkerboard":
            rr, cc = np.indices((self.ris_ny, self.ris_nx))
            return ((rr + cc) % 2).astype(int)
        if preset == "random":
            return self._rng.integers(0, 2, size=(self.ris_ny, self.ris_nx), dtype=int)
        raise ValueError(f"Preset RIS desconocido: {preset}")

    def _get_laya_runner(self):
        with self._laya_lock:
            if self._laya_runner is None:
                from .laya_runner import LayaRISRunner

                self._laya_runner = LayaRISRunner()
            return self._laya_runner

    def preload_laya(self) -> None:
        """Carga e inicializa Laya-RIS (seguro para llamar desde un hilo en segundo plano)."""
        self._get_laya_runner()

    def compute_configuration(
        self,
        algorithm: str,
        ue_positions: Sequence[Sequence[float]],
        weights: Optional[Sequence[float]] = None,
        ue_uids: Optional[Sequence[int]] = None,
        send_udp: bool = False,
        ensure_on: bool = True,
    ) -> Dict[str, Any]:
        """Calcula una matriz 40x40 (0/1) con el algoritmo seleccionado y opcionalmente la envía por UDP."""
        alg = str(algorithm).strip().lower()
        if alg not in VALID_ALGORITHMS:
            raise ValueError(f"Algoritmo no reconocido: {algorithm}")

        is_preset = alg in {k for k, _ in PRESET_CHOICES}
        ue_arr, w_arr = self._validate_ue_positions(ue_positions, weights, allow_empty=is_preset)
        k_ues = ue_arr.shape[0]
        note = ""
        latency_override: Optional[float] = None

        t0 = time.perf_counter()
        if is_preset:
            mask = self._compute_preset(alg)
        elif alg == "laya_ris":
            runner = self._get_laya_runner()
            res = runner.predict_mask(
                tx_pos=self.controller.tx_pos,
                ue_positions=ue_arr,
                weights=w_arr.tolist(),
                freq_hz=self.controller.freq_hz,
                boresight=self.boresight,
            )
            mask = np.asarray(res["mask"], dtype=int)
            latency_override = float(res["latency_ms"])
            note = f"Laya-RIS ejecutado en {res['device'].upper()} ({latency_override:.1f} ms)."
        elif alg in SURPRISE_1UE_ALGORITHMS:
            res = self.controller.compute_states_for_coordinates(
                rx_coords=ue_arr[0],
                optimizer=alg,
                boresight=self.boresight,
                polarization_mode="vh",
            )
            mask = np.asarray(res["estados_40x40"], dtype=int)
            if k_ues > 1:
                first_uid = ue_uids[0] if (ue_uids and len(ue_uids) >= 1) else 1
                note = f"{alg} optimiza para 1 UE: enfocado en UE {first_uid}."
        else:
            c_mat = self._cascaded_channel(ue_arr)
            if alg == "wmmse_mm":
                mask = self._compute_wmmse_mm(c_mat, w_arr)
            elif alg == "overlay":
                mask = self._compute_overlay(c_mat, w_arr)
            else:
                raise ValueError(f"Algoritmo no implementado: {alg}")

        latency_ms = latency_override if latency_override is not None else (time.perf_counter() - t0) * 1000.0
        ris_cfg = RISConfig(state_matrix_v=mask, state_matrix_h=mask.copy())
        udp_sent = False
        udp_error = ""

        if send_udp:
            try:
                self.server_ctrl.addr = (self.server_ip, self.server_port)
                if ensure_on and not self._udp_connected:
                    self.server_ctrl.connect()
                    self._udp_connected = True
                self.server_ctrl.apply_config(ris_cfg)
                udp_sent = True
            except OSError as exc:
                udp_error = str(exc)

        ue_metrics = self.evaluate_ues(mask, ue_arr, ue_uids=ue_uids) if k_ues > 0 else []
        frac_1 = float(np.mean(mask))
        return {
            "algorithm": alg,
            "mask": mask,
            "ris_config": ris_cfg,
            "latency_ms": latency_ms,
            "pct_state_1": frac_1 * 100.0,
            "ue_metrics": ue_metrics,
            "udp_sent": udp_sent,
            "udp_error": udp_error,
            "note": note,
        }

    def evaluate_heatmap(self, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evalúa el mapa 2D completo (NY, NX) en dB: (S_norm_dB, |H|^2_dB)."""
        self._ensure_grid_cache()
        m_flat = np.asarray(mask, dtype=int).reshape(-1)
        if m_flat.size != self.ris_ny * self.ris_nx:
            raise ValueError(f"La máscara debe tener {self.ris_ny * self.ris_nx} elementos.")
        gamma = np.where(m_flat == 0, 1.0, -1.0).astype(np.complex64)
        h_grid = (self._A_grid @ gamma).reshape(self.grid_ny, self.grid_nx)
        p_abs = np.abs(h_grid) ** 2
        s_norm = p_abs / self._p_ref_grid
        s_norm_db = 10.0 * np.log10(np.maximum(s_norm, 1e-6))
        p_abs_db = 10.0 * np.log10(np.maximum(p_abs, 1e-18))
        return s_norm_db, p_abs_db

    def evaluate_ues(
        self,
        mask: np.ndarray,
        ue_positions: Sequence[Sequence[float]],
        ue_uids: Optional[Sequence[int]] = None,
    ) -> List[Dict[str, float]]:
        """Evalúa ganancia normalizada, |H|^2, distancia total TX->RIS->UE y retardo."""
        if len(ue_positions) == 0:
            return []
        ue_arr, _ = self._validate_ue_positions(ue_positions)
        c_mat = self._cascaded_channel(ue_arr)
        gamma = np.where(np.asarray(mask, dtype=int).reshape(-1) == 0, 1.0, -1.0)
        d_tx_center = float(np.linalg.norm(self.controller.tx_pos - self.controller.ris_pos))

        metrics: List[Dict[str, float]] = []
        for idx in range(ue_arr.shape[0]):
            c_k = c_mat[idx]
            h_eff = np.dot(c_k, gamma)
            p_ref = max(float(np.sum(np.abs(c_k)) ** 2), 1e-30)
            p_abs = float(np.abs(h_eff) ** 2)
            s_lin = p_abs / p_ref
            d_rx_center = float(np.linalg.norm(ue_arr[idx] - self.controller.ris_pos))
            d_total = d_tx_center + d_rx_center
            uid = int(ue_uids[idx]) if (ue_uids and idx < len(ue_uids)) else (idx + 1)
            metrics.append({
                "uid": float(uid),
                "s_norm_db": float(10.0 * np.log10(max(s_lin, 1e-9))),
                "p_abs_db": float(10.0 * np.log10(max(p_abs, 1e-18))),
                "p_rx_dbm": float(
                    10.0 * np.log10(max(self.controller.p_tx_w * p_abs, 1e-20) / 1e-3)
                ),
                "d_total_m": d_total,
                "delay_ns": d_total / C_LIGHT * 1e9,
            })
        return metrics

    def turn_on(self) -> Tuple[bool, str]:
        try:
            self.server_ctrl.addr = (self.server_ip, self.server_port)
            self.server_ctrl.connect()
            self._udp_connected = True
            return True, f"RIS ON enviado a {self.server_ip}:{self.server_port}"
        except OSError as exc:
            return False, f"Error UDP al encender RIS: {exc}"

    def turn_off(self) -> Tuple[bool, str]:
        try:
            self.server_ctrl.addr = (self.server_ip, self.server_port)
            self.server_ctrl.disconnect()
            self._udp_connected = False
            return True, f"RIS OFF enviado a {self.server_ip}:{self.server_port}"
        except OSError as exc:
            return False, f"Error UDP al apagar RIS: {exc}"
