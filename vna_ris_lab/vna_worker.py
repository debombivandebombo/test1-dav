"""Adquisición en segundo plano para VNA Keysight o modo DEMO interactivo físico."""

from __future__ import annotations

import threading
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from mcg_lab_vna_control import connect_vna
except ImportError:
    connect_vna = None

try:
    from mcg_lab_vna_control.drivers.keysight_streamline import STREAMLINEVNA
except ImportError:
    STREAMLINEVNA = None

SPARAM_LIST = ["S21", "S31", "S41", "S12", "S13", "S14"]
TRACE_LIST = [1, 2, 3, 4, 5, 6]

F_START = 15.0e9
F_STOP = 30.0e9
POINTS_REAL = 3001
POINTS_DEMO = 1501
IFBW = 10e3
POW_DBM_LIST = [-15, 0, 0, 0]
C_LIGHT = 299792458.0

DOMAIN_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("freq_ghz", "Frecuencia (GHz)"),
    ("td_ns", "Time Domain - Tiempo (ns)"),
    ("td_m", "Time Domain - Distancia (m)"),
)

WINDOW_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("hann", "Hann"),
    ("hamming", "Hamming"),
    ("blackman", "Blackman"),
    ("rect", "Rectangular"),
)


def has_vna_driver() -> bool:
    """Indica si el driver real del VNA está disponible en este entorno Python."""
    return (connect_vna is not None) or (STREAMLINEVNA is not None)


def _open_keysight_vna(resource_str: str = ""):
    """Conecta al VNA Keysight Streamline usando recurso explícito o autodetección + fallback HiSLIP."""
    res_clean = str(resource_str or "").strip()
    if res_clean:
        if STREAMLINEVNA is None:
            raise RuntimeError("No se pudo importar STREAMLINEVNA desde mcg_lab_vna_control.")
        vna = STREAMLINEVNA(resource_str=res_clean)
        vna.open()
        return vna

    first_err: Optional[Exception] = None
    if connect_vna is not None:
        try:
            return connect_vna(brand="keysight")
        except Exception as exc:
            first_err = exc

    # Fallback: buscar recursos HiSLIP en PyVISA (p. ej. TCPIP0::LABTOP::hislip0::INSTR)
    if STREAMLINEVNA is not None:
        try:
            import pyvisa

            resources = pyvisa.ResourceManager().list_resources()
        except Exception:
            resources = ()

        hislip_candidates = [r for r in resources if "hislip" in str(r).lower()]
        for cand in hislip_candidates:
            vna = STREAMLINEVNA(resource_str=str(cand))
            try:
                vna.open()
                return vna
            except Exception:
                try:
                    vna.close()
                except Exception:
                    pass

    if first_err is not None:
        raise first_err
    raise RuntimeError("No se encontró ningún VNA Keysight Streamline disponible en PyVISA.")


def compute_window(n_points: int, window_name: str) -> np.ndarray:
    """Genera una ventana normalizada por ganancia coherente."""
    w_name = str(window_name).lower().strip()
    if w_name == "hann":
        w = np.hanning(n_points)
    elif w_name == "hamming":
        w = np.hamming(n_points)
    elif w_name == "blackman":
        w = np.blackman(n_points)
    else:
        w = np.ones(n_points, dtype=float)
    mean_val = float(np.mean(w))
    return w / mean_val if mean_val > 0.0 else w


def transform_sparams(
    freqs_ghz: np.ndarray,
    sparams: np.ndarray,
    domain: str = "freq_ghz",
    window_name: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """Convierte parámetros S complejos a (eje_x, magnitud_dB) en frecuencia o dominio del tiempo."""
    dom = str(domain).lower().strip()
    if dom == "freq_ghz":
        mag_db = 20.0 * np.log10(np.abs(sparams) + 1e-12)
        return freqs_ghz, mag_db

    n_pts = len(freqs_ghz)
    if n_pts > 1:
        df_hz = float(freqs_ghz[1] - freqs_ghz[0]) * 1e9
    else:
        df_hz = (F_STOP - F_START) / max(POINTS_DEMO - 1, 1)

    t_max_sec = 1.0 / max(df_hz, 1.0)
    t_sec = np.linspace(0.0, t_max_sec * (1.0 - 1.0 / max(n_pts, 1)), n_pts)
    win = compute_window(n_pts, window_name)
    impulse = np.fft.ifft(sparams * win[None, :], axis=1)
    mag_db = 20.0 * np.log10(np.abs(impulse) + 1e-12)

    if dom == "td_ns":
        return t_sec * 1e9, mag_db
    return t_sec * C_LIGHT, mag_db


def get_full_x_range(freqs_ghz: Optional[np.ndarray], domain: str) -> Tuple[float, float]:
    """Devuelve los límites completos (min, max) del eje X para el dominio seleccionado."""
    if domain == "freq_ghz":
        if freqs_ghz is not None and len(freqs_ghz) > 1:
            return float(freqs_ghz[0]), float(freqs_ghz[-1])
        return F_START / 1e9, F_STOP / 1e9

    if freqs_ghz is not None and len(freqs_ghz) > 1:
        n_pts = len(freqs_ghz)
        df_hz = float(freqs_ghz[1] - freqs_ghz[0]) * 1e9
    else:
        n_pts = POINTS_DEMO
        df_hz = (F_STOP - F_START) / max(POINTS_DEMO - 1, 1)

    t_max_sec = (n_pts - 1) / (n_pts * max(df_hz, 1.0))
    if domain == "td_ns":
        return 0.0, float(t_max_sec * 1e9)
    return 0.0, float(t_max_sec * C_LIGHT)


class VNAWorker:
    """Hilo daemon que adquiere barridos (VNA real o DEMO sintético acoplado a la escena RIS)."""

    def __init__(self, demo_mode: bool = True, vna_resource: str = "") -> None:
        self.demo_mode = bool(demo_mode)
        self.vna_resource = str(vna_resource or "").strip()
        self._running = False
        self._paused = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_frame: Optional[Dict[str, Any]] = None
        self._status_msg = "Listo"
        self._error_msg = ""
        self._connected_label = "DEMO" if self.demo_mode else "DESCONECTADO"

        # Estado de la escena física usado en modo DEMO para reflejar la RIS en las trazas
        self._demo_scene: Dict[str, Any] = {
            "freq_ghz": 28.0,
            "ue_metrics": [
                {"uid": 1.0, "s_norm_db": -6.0, "p_abs_db": -68.0, "d_total_m": 2.6},
            ],
        }
        self._vna = None

    def start(self, demo_mode: Optional[bool] = None, vna_resource: Optional[str] = None) -> None:
        if demo_mode is not None:
            self.demo_mode = bool(demo_mode)
        if vna_resource is not None:
            self.vna_resource = str(vna_resource).strip()
        self.stop()
        self._running = True
        self._paused = False
        self._error_msg = ""
        self._thread = threading.Thread(target=self._run_loop, name="VNAWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            if self._paused:
                self._status_msg = "Adquisición en pausa"
            else:
                self._status_msg = (
                    "Modo DEMO activo (acoplado al mapa RIS)"
                    if self.demo_mode
                    else "Monitorizando VNA Keysight"
                )

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def update_demo_scene(
        self,
        ue_metrics: List[Dict[str, float]],
        freq_ghz: float = 28.0,
    ) -> None:
        """Actualiza los parámetros físicos de UE 1 / UE 2 reflejados en el barrido DEMO."""
        with self._lock:
            self._demo_scene = {
                "freq_ghz": float(freq_ghz),
                "ue_metrics": [dict(m) for m in ue_metrics[:2]],
            }

    def poll_latest(self) -> Tuple[Optional[Dict[str, Any]], str, str, str]:
        """Devuelve y consume el último frame junto con (status, error, modo_label)."""
        with self._lock:
            frame = self._latest_frame
            self._latest_frame = None
            return frame, self._status_msg, self._error_msg, self._connected_label

    def _run_loop(self) -> None:
        if self.demo_mode:
            self._run_demo()
        else:
            self._run_hardware()

    def _run_hardware(self) -> None:
        if not has_vna_driver():
            with self._lock:
                self._error_msg = (
                    "El driver 'mcg_lab_vna_control' no está instalado en este entorno Python. "
                    "Usa el modo DEMO o ejecuta en el PC del laboratorio."
                )
                self._status_msg = "Driver VNA no disponible"
                self._connected_label = "SIN DRIVER"
                self._running = False
            return

        try:
            with self._lock:
                self._status_msg = "Conectando al VNA Keysight..."
                self._connected_label = "CONECTANDO"
            vna = _open_keysight_vna(self.vna_resource)
            self._vna = vna
            vna.pseudo_preset()
            vna.configure_multiple_sparams(
                sparam_list=SPARAM_LIST,
                f_start=F_START,
                f_stop=F_STOP,
                points=POINTS_REAL,
                ifbw=IFBW,
                pow_dbm_list=POW_DBM_LIST,
            )
            vna.calibration_on()
            vna.set_sweeps(sweeps=1)
            vna.unset_average()
            freqs_ghz = vna.get_freq_vector() / 1e9
            vna.auto_scale_all()

            with self._lock:
                self._status_msg = "Monitorizando VNA Keysight en tiempo real"
                self._connected_label = "KEYSIGHT VNA"

            while self._running:
                if self.is_paused():
                    time.sleep(0.05)
                    continue
                sparams = vna.measure_multiple_traces_sparams(trace_list=TRACE_LIST)
                ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                with self._lock:
                    self._latest_frame = {
                        "freqs_ghz": freqs_ghz,
                        "sparams": np.asarray(sparams, dtype=np.complex64),
                        "timestamp": ts,
                        "demo": False,
                    }
                time.sleep(0.02)

            vna.run_cont()
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self._error_msg = str(exc)
                self._status_msg = "Error de comunicación VNA"
                self._connected_label = "ERROR"
                self._running = False
        finally:
            self._vna = None

    def _run_demo(self) -> None:
        freqs_hz = np.linspace(F_START, F_STOP, POINTS_DEMO)
        freqs_ghz = freqs_hz / 1e9
        rng = np.random.default_rng(7)
        with self._lock:
            self._status_msg = "Modo DEMO activo (acoplado al mapa RIS)"
            self._connected_label = "DEMO"

        tick = 0
        while self._running:
            if self.is_paused():
                time.sleep(0.05)
                continue

            tick += 1
            with self._lock:
                scene = self._demo_scene
                f_ris_ghz = float(scene.get("freq_ghz", 28.0))
                ue_metrics = list(scene.get("ue_metrics", []))

            # Envolvente suave de respuesta en frecuencia de la RIS centrada en f_ris
            # (fuera de banda decae ligeramente para mostrar el comportamiento selectivo)
            ris_bw_ghz = 3.2
            detune = (freqs_ghz - f_ris_ghz) / ris_bw_ghz
            ris_envelope = 0.25 + 0.75 * np.exp(-0.5 * detune * detune)

            sparams = np.zeros((6, POINTS_DEMO), dtype=np.complex64)
            shimmer = 0.35 * np.sin(tick * 0.18)

            by_uid = {int(round(m.get("uid", i + 1))): m for i, m in enumerate(ue_metrics)}

            # Canal UE 1 -> índices 0 (S21 DL) y 3 (S12 UL)
            if 1 in by_uid:
                m1 = by_uid[1]
                s1_db = float(np.clip(m1.get("s_norm_db", -20.0), -38.0, 0.0))
                d1_m = float(np.clip(m1.get("d_total_m", 2.6), 0.5, 11.0))
                amp1_base = 10.0 ** ((-34.0 + s1_db + shimmer) / 20.0)
                tau1 = d1_m / C_LIGHT
                echo1 = 0.14 * amp1_base * np.exp(-1j * 2.0 * np.pi * freqs_hz * ((d1_m + 1.65) / C_LIGHT))
                leak1 = 10.0 ** (-68.0 / 20.0) * np.exp(-1j * 2.0 * np.pi * freqs_hz * (0.85 / C_LIGHT))
                sig1 = (amp1_base * ris_envelope) * np.exp(-1j * 2.0 * np.pi * freqs_hz * tau1) + echo1 + leak1
            else:
                sig1 = 10.0 ** (-78.0 / 20.0) * np.exp(-1j * 2.0 * np.pi * freqs_hz * (0.65 / C_LIGHT))

            noise_dl1 = rng.normal(0.0, 7e-5, POINTS_DEMO) + 1j * rng.normal(0.0, 7e-5, POINTS_DEMO)
            noise_ul1 = rng.normal(0.0, 7e-5, POINTS_DEMO) + 1j * rng.normal(0.0, 7e-5, POINTS_DEMO)
            sparams[0, :] = sig1 + noise_dl1
            # Reciprocidad con leve asimetría de hardware
            sparams[3, :] = (sig1 * 0.96 * np.exp(1j * 0.08)) + noise_ul1

            # Canal UE 2 -> índices 1 (S31 DL) y 4 (S13 UL)
            if 2 in by_uid:
                m2 = by_uid[2]
                s2_db = float(np.clip(m2.get("s_norm_db", -24.0), -38.0, 0.0))
                d2_m = float(np.clip(m2.get("d_total_m", 3.1), 0.5, 11.0))
                amp2_base = 10.0 ** ((-34.5 + s2_db - 0.3 * shimmer) / 20.0)
                tau2 = d2_m / C_LIGHT
                echo2 = 0.15 * amp2_base * np.exp(-1j * 2.0 * np.pi * freqs_hz * ((d2_m + 1.4) / C_LIGHT))
                leak2 = 10.0 ** (-69.0 / 20.0) * np.exp(-1j * 2.0 * np.pi * freqs_hz * (0.95 / C_LIGHT))
                sig2 = (amp2_base * ris_envelope) * np.exp(-1j * 2.0 * np.pi * freqs_hz * tau2) + echo2 + leak2
            else:
                # Sin UE 2 activo: solo piso de fuga/ruido de puerto terminado
                sig2 = 10.0 ** (-78.0 / 20.0) * np.exp(-1j * 2.0 * np.pi * freqs_hz * (0.7 / C_LIGHT))

            noise_dl2 = rng.normal(0.0, 7e-5, POINTS_DEMO) + 1j * rng.normal(0.0, 7e-5, POINTS_DEMO)
            noise_ul2 = rng.normal(0.0, 7e-5, POINTS_DEMO) + 1j * rng.normal(0.0, 7e-5, POINTS_DEMO)
            sparams[1, :] = sig2 + noise_dl2
            sparams[4, :] = (sig2 * 0.95 * np.exp(-1j * 0.05)) + noise_ul2

            # Canal auxiliar / referencia -> índices 2 (S41 DL) y 5 (S14 UL)
            amp_aux = 10.0 ** ((-56.0 + 0.4 * np.cos(tick * 0.11)) / 20.0)
            tau_aux = 4.6 / C_LIGHT
            sig_aux = amp_aux * np.exp(-1j * 2.0 * np.pi * freqs_hz * tau_aux)
            noise_dl3 = rng.normal(0.0, 6e-5, POINTS_DEMO) + 1j * rng.normal(0.0, 6e-5, POINTS_DEMO)
            noise_ul3 = rng.normal(0.0, 6e-5, POINTS_DEMO) + 1j * rng.normal(0.0, 6e-5, POINTS_DEMO)
            sparams[2, :] = sig_aux + noise_dl3
            sparams[5, :] = (sig_aux * 0.98) + noise_ul3

            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            with self._lock:
                self._latest_frame = {
                    "freqs_ghz": freqs_ghz,
                    "sparams": sparams,
                    "timestamp": ts,
                    "demo": True,
                }
            time.sleep(0.07)
