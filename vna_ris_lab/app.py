"""Interfaz gráfica didáctica para visualizar señales del VNA, configuración RIS y mapa de calor."""

from __future__ import annotations

import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from .ris_engine import (
    ALGORITHM_CHOICES,
    DEFAULT_FREQ_GHZ,
    DEFAULT_RIS_IP,
    DEFAULT_RIS_PORT,
    DEFAULT_TX_POS,
    DEFAULT_UE1_POS,
    DEFAULT_UE2_POS,
    HEATMAP_X_RANGE,
    HEATMAP_Y_RANGE,
    PRESET_CHOICES,
    RISLabEngine,
    SURPRISE_1UE_ALGORITHMS,
    cart_to_polar_xy,
    polar_to_cart_xy,
    sample_random_asymmetric_2ues,
)
from .theme import (
    ACCENT_CYAN,
    BG_CARD,
    BG_PANEL,
    BG_PLOT,
    BG_ROOT,
    BORDER,
    DL_COLORS,
    FG_MUTED,
    FG_PRIMARY,
    TX_COLOR,
    UE1_COLOR,
    UE2_COLOR,
    UL_COLORS,
    apply_dark_ttk_theme,
    style_dark_axes,
    style_dark_legend,
)
from .vna_worker import (
    DOMAIN_CHOICES,
    F_START,
    F_STOP,
    SPARAM_LIST,
    VNAWorker,
    WINDOW_CHOICES,
    get_full_x_range,
    has_vna_driver,
    transform_sparams,
)

# Colormap discreto de alto contraste para la máscara 1-bit de la RIS (0° vs 180°)
RIS_MASK_CMAP = ListedColormap(["#1E3A8A", "#F97316"])


class DarkNavigationToolbar(NavigationToolbar2Tk):
    """Barra de herramientas compacta de Matplotlib para zoom/pan en las gráficas VNA."""

    toolitems = (
        ("Home", "Restaurar vista original", "home", "home"),
        ("Back", "Vista anterior", "back", "back"),
        ("Forward", "Vista siguiente", "forward", "forward"),
        ("Pan", "Desplazar ejes (clic izq) / escalar (clic der)", "move", "pan"),
        ("Zoom", "Zoom por rectángulo", "zoom_to_rect", "zoom"),
        ("Save", "Guardar gráfica PNG", "filesave", "save_figure"),
    )

    def __init__(self, canvas, window, on_view_change=None) -> None:
        self._on_view_change = on_view_change
        super().__init__(canvas, window, pack_toolbar=False)
        self._apply_dark_style()

    def _apply_dark_style(self) -> None:
        self.configure(bg=BG_CARD)
        for child in self.winfo_children():
            cls = child.winfo_class()
            try:
                if cls in ("Button", "Checkbutton"):
                    child.configure(
                        bg="#CBD5E1",
                        activebackground=ACCENT_CYAN,
                        relief="flat",
                        bd=0,
                        highlightthickness=0,
                    )
                elif cls == "Label":
                    child.configure(bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8))
                else:
                    child.configure(bg=BG_CARD)
            except tk.TclError:
                pass

    def _notify_change(self) -> None:
        if callable(self._on_view_change):
            self._on_view_change()

    def home(self, *args) -> None:
        super().home(*args)
        self._notify_change()

    def back(self, *args) -> None:
        super().back(*args)
        self._notify_change()

    def forward(self, *args) -> None:
        super().forward(*args)
        self._notify_change()

    def release_zoom(self, event) -> None:
        super().release_zoom(event)
        self._notify_change()

    def release_pan(self, event) -> None:
        super().release_pan(event)
        self._notify_change()


class VNARISLabApp(tk.Tk):
    """Ventana principal de la práctica interactiva VNA + RIS (TX + máx. 2 usuarios)."""

    def __init__(
        self,
        demo_mode: bool = True,
        headless: bool = False,
        vna_resource: str = "",
    ) -> None:
        super().__init__()
        self._headless = bool(headless)
        self._vna_resource = str(vna_resource or "").strip()
        if self._headless:
            self.withdraw()

        self.title("Laboratorio VNA + RIS 40x40 | Práctica Interactiva")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        win_w = min(1440, max(980, sw - 40))
        win_h = min(840, max(620, sh - 80))
        self.geometry(f"{win_w}x{win_h}")
        self.minsize(960, 600)
        self.configure(bg=BG_ROOT)
        apply_dark_ttk_theme(self)

        # Estado de negocio
        self.engine = RISLabEngine(
            server_ip=DEFAULT_RIS_IP,
            server_port=DEFAULT_RIS_PORT,
            freq_hz=DEFAULT_FREQ_GHZ * 1e9,
            tx_pos=DEFAULT_TX_POS,
            boresight="y",
        )
        self.worker = VNAWorker(demo_mode=demo_mode, vna_resource=self._vna_resource)

        self._closing = False
        self._after_id: Optional[str] = None
        self._last_mask: np.ndarray = np.zeros((40, 40), dtype=int)
        self._last_ris_info: Dict[str, Any] = {}
        self._last_s_norm_db: Optional[np.ndarray] = None
        self._last_p_abs_db: Optional[np.ndarray] = None
        self._last_freqs_ghz: Optional[np.ndarray] = None
        self._last_sparams: Optional[np.ndarray] = None
        self._last_x_vec: Optional[np.ndarray] = None
        self._last_mag_db: Optional[np.ndarray] = None
        self._last_error_shown = ""
        self._suppress_auto_apply = False
        self._laya_loading = False
        self._laya_load_done = False
        self._laya_load_error = ""
        self._laya_pending_apply = False
        self._laya_anim_tick = 0
        self._laya_state_lock = threading.Lock()

        self.domain_x_limits: Dict[str, List[float]] = {
            "freq_ghz": [F_START / 1e9, F_STOP / 1e9],
            "td_ns": [0.0, 40.0],
            "td_m": [0.0, 10.0],
        }
        self._updating_axis_vars = False
        self._current_domain = "freq_ghz"
        self._pinned_marker: Optional[Dict[str, Any]] = None

        self._alg_label_to_key = {label: key for key, label in ALGORITHM_CHOICES}
        self._alg_key_to_label = {key: label for key, label in ALGORITHM_CHOICES}
        self._dom_label_to_key = {label: key for key, label in DOMAIN_CHOICES}
        self._win_label_to_key = {label: key for key, label in WINDOW_CHOICES}

        self._init_variables()
        self._build_layout()
        self._init_figures()

        # Aplicar configuración inicial con WMMSE-MM (rápida en arranque)
        self.apply_ris_configuration(algorithm="wmmse_mm", force_local_only=True)

        if not self._headless:
            self.worker.start(demo_mode=demo_mode)
            self._schedule_poll()
            self.protocol("WM_DELETE_WINDOW", self.on_close)
        else:
            self._generate_headless_vna_frame()

    def _init_variables(self) -> None:
        self.var_send_udp = tk.BooleanVar(value=False)
        self.var_ris_ip = tk.StringVar(value=DEFAULT_RIS_IP)
        self.var_ris_port = tk.StringVar(value=str(DEFAULT_RIS_PORT))

        self.var_tx_x = tk.StringVar(value=f"{DEFAULT_TX_POS[0]:.2f}")
        self.var_tx_y = tk.StringVar(value=f"{DEFAULT_TX_POS[1]:.2f}")
        self.var_tx_z = tk.StringVar(value=f"{DEFAULT_TX_POS[2]:.2f}")

        ang1, dist1 = cart_to_polar_xy(DEFAULT_UE1_POS[0], DEFAULT_UE1_POS[1])
        ang2, dist2 = cart_to_polar_xy(DEFAULT_UE2_POS[0], DEFAULT_UE2_POS[1])

        self.var_ue1_enabled = tk.BooleanVar(value=True)
        self.var_ue1_angle = tk.StringVar(value=f"{ang1:.1f}")
        self.var_ue1_dist = tk.StringVar(value=f"{dist1:.2f}")

        self.var_ue2_enabled = tk.BooleanVar(value=True)
        self.var_ue2_angle = tk.StringVar(value=f"{ang2:.1f}")
        self.var_ue2_dist = tk.StringVar(value=f"{dist2:.2f}")

        self.var_weight_share = tk.DoubleVar(value=0.50)
        self.var_freq_ghz = tk.StringVar(value=f"{DEFAULT_FREQ_GHZ:.2f}")

        self.var_algorithm = tk.StringVar(value=self._alg_key_to_label["wmmse_mm"])
        self.var_auto_apply = tk.BooleanVar(value=True)
        self.var_heatmap_mode = tk.StringVar(value="S_norm")

        self.var_domain = tk.StringVar(value=DOMAIN_CHOICES[0][1])
        self.var_window = tk.StringVar(value=WINDOW_CHOICES[0][1])
        self.var_xmin = tk.StringVar(value=f"{F_START / 1e9:.2f}")
        self.var_xmax = tk.StringVar(value=f"{F_STOP / 1e9:.2f}")
        self.var_ymin = tk.StringVar(value="-85.0")
        self.var_ymax = tk.StringVar(value="-25.0")
        self.var_auto_y = tk.BooleanVar(value=False)

        self.var_show_ue1 = tk.BooleanVar(value=True)
        self.var_show_ue2 = tk.BooleanVar(value=True)
        self.var_show_aux = tk.BooleanVar(value=False)
        self.var_vna_marker = tk.BooleanVar(value=True)

        self.var_mode_badge = tk.StringVar(value="DEMO" if self.worker.demo_mode else "VNA")
        self.var_status = tk.StringVar(value="Listo. Haz clic en el mapa para mover UE 1 o UE 2.")
        self.var_udp_status = tk.StringVar(value="UDP desactivado (solo simulación local)")
        self.var_alg_note = tk.StringVar(value="WMMSE-MM activo para optimizar 1 o 2 usuarios.")
        self.var_ris_meta = tk.StringVar(value="0°: 50.0% | 180°: 50.0% | -- ms")
        self.var_hm_metrics = tk.StringVar(value="UE 1: -- dB | UE 2: -- dB")
        self.var_vna_stamp = tk.StringVar(value="Esperando barrido...")

    # =========================================================================
    # CONSTRUCCIÓN DEL LAYOUT
    # =========================================================================
    def _build_layout(self) -> None:
        header = ttk.Frame(self, style="Panel.TFrame", padding=(12, 6))
        header.pack(fill="x", side="top")

        title_box = ttk.Frame(header, style="Panel.TFrame")
        title_box.pack(side="left", fill="y")
        ttk.Label(
            title_box,
            text="Laboratorio Interactivo VNA + RIS 40x40",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            title_box,
            text="TX + máx. 2 usuarios (θ, r, elevación 0°) | WMMSE, Superposición, surpRISe y Laya-RIS",
            style="Subtitle.TLabel",
        ).pack(anchor="w")

        top_actions = ttk.Frame(header, style="Panel.TFrame")
        top_actions.pack(side="right", fill="y")

        self.lbl_badge = ttk.Label(
            top_actions,
            textvariable=self.var_mode_badge,
            style="BadgeDemo.TLabel" if self.worker.demo_mode else "BadgeLive.TLabel",
            padding=(10, 4),
        )
        self.lbl_badge.pack(side="left", padx=(0, 8))

        self.btn_demo = ttk.Button(
            top_actions, text="Modo Demo", style="Secondary.TButton", command=self._switch_to_demo
        )
        self.btn_demo.pack(side="left", padx=2)

        self.btn_vna = ttk.Button(
            top_actions, text="Conectar VNA", style="Primary.TButton", command=self._switch_to_vna
        )
        self.btn_vna.pack(side="left", padx=2)

        self.btn_pause = ttk.Button(
            top_actions, text="Pausar", style="Secondary.TButton", command=self._toggle_pause
        )
        self.btn_pause.pack(side="left", padx=(2, 8))

        ttk.Separator(top_actions, orient="vertical").pack(side="left", fill="y", padx=6, pady=2)

        ttk.Checkbutton(
            top_actions,
            text="UDP RIS",
            variable=self.var_send_udp,
            command=self._on_udp_toggle,
        ).pack(side="left", padx=(4, 4))

        ent_ip = ttk.Entry(top_actions, textvariable=self.var_ris_ip, width=14)
        ent_ip.pack(side="left", padx=2)
        ent_ip.bind("<Return>", lambda _e: self._sync_endpoint())

        ent_port = ttk.Entry(top_actions, textvariable=self.var_ris_port, width=6)
        ent_port.pack(side="left", padx=(0, 4))
        ent_port.bind("<Return>", lambda _e: self._sync_endpoint())

        ttk.Button(
            top_actions, text="ON", style="Success.TButton", width=4, command=self._on_ris_on
        ).pack(side="left", padx=1)
        ttk.Button(
            top_actions, text="OFF", style="Danger.TButton", width=4, command=self._on_ris_off
        ).pack(side="left", padx=1)

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", side="top")

        body = ttk.Frame(self, style="TFrame", padding=(10, 6))
        body.pack(fill="both", expand=True, side="top")

        # Panel lateral izquierdo con scroll vertical
        left_outer = ttk.Frame(body, style="TFrame", width=348)
        left_outer.pack(side="left", fill="y", padx=(0, 10))
        left_outer.pack_propagate(False)

        self._left_canvas = tk.Canvas(
            left_outer, bg=BG_ROOT, highlightthickness=0, borderwidth=0
        )
        left_scroll = ttk.Scrollbar(
            left_outer, orient="vertical", command=self._left_canvas.yview
        )
        self._left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side="right", fill="y")
        self._left_canvas.pack(side="left", fill="both", expand=True)

        left_inner = ttk.Frame(self._left_canvas, style="TFrame")
        self._left_canvas_win = self._left_canvas.create_window(
            (0, 0), window=left_inner, anchor="nw"
        )

        def _on_left_inner_cfg(_event) -> None:
            self._left_canvas.configure(scrollregion=self._left_canvas.bbox("all"))

        def _on_left_canvas_cfg(event) -> None:
            self._left_canvas.itemconfigure(self._left_canvas_win, width=event.width)

        def _on_left_wheel(event) -> None:
            if event.delta:
                self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        left_inner.bind("<Configure>", _on_left_inner_cfg)
        self._left_canvas.bind("<Configure>", _on_left_canvas_cfg)
        self._left_canvas.bind("<Enter>", lambda _e: self._left_canvas.bind_all("<MouseWheel>", _on_left_wheel))
        self._left_canvas.bind("<Leave>", lambda _e: self._left_canvas.unbind_all("<MouseWheel>"))

        self._build_left_controls(left_inner)

        right_col = ttk.Frame(body, style="TFrame")
        right_col.pack(side="left", fill="both", expand=True)
        self._build_right_workspace(right_col)

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", side="bottom")
        status_bar = ttk.Frame(self, style="Panel.TFrame", padding=(12, 4))
        status_bar.pack(fill="x", side="bottom")
        ttk.Label(status_bar, textvariable=self.var_status, style="Muted.TLabel").pack(side="left")
        ttk.Label(status_bar, textvariable=self.var_vna_stamp, style="Metric.TLabel").pack(side="right")

    def _build_left_controls(self, parent: ttk.Frame) -> None:
        # 1. Escenario: TX (X, Y, Z) + Usuarios (casilla individual + ángulo y distancia, elevación 0)
        lf_scene = ttk.Labelframe(parent, text="Entorno (TX + 2 Usuarios)", padding=(10, 7))
        lf_scene.pack(fill="x", pady=(0, 7))

        # TX [X, Y, Z]
        tx_hdr = ttk.Frame(lf_scene, style="Panel.TFrame")
        tx_hdr.pack(fill="x", pady=(0, 1))
        ttk.Label(tx_hdr, text="Transmisor", width=10, style="Muted.TLabel").pack(side="left")
        ttk.Label(tx_hdr, text="X [m]", width=7, style="Muted.TLabel").pack(side="left", expand=True)
        ttk.Label(tx_hdr, text="Y [m]", width=7, style="Muted.TLabel").pack(side="left", expand=True)
        ttk.Label(tx_hdr, text="Z [m]", width=7, style="Muted.TLabel").pack(side="left", expand=True)

        tx_row = ttk.Frame(lf_scene, style="Panel.TFrame")
        tx_row.pack(fill="x", pady=(0, 6))
        tx_tag = ttk.Frame(tx_row, style="Panel.TFrame", width=66)
        tx_tag.pack(side="left")
        dot_tx = tk.Canvas(tx_tag, width=10, height=10, bg=BG_PANEL, highlightthickness=0)
        dot_tx.create_oval(1, 1, 9, 9, fill=TX_COLOR, outline="")
        dot_tx.pack(side="left", padx=(0, 5))
        ttk.Label(tx_tag, text="TX").pack(side="left")

        for var, (lo, hi) in (
            (self.var_tx_x, (-3.5, 3.5)),
            (self.var_tx_y, (0.25, 4.5)),
            (self.var_tx_z, (-1.5, 2.0)),
        ):
            sb = ttk.Spinbox(
                tx_row,
                from_=lo,
                to=hi,
                increment=0.10,
                textvariable=var,
                width=6,
                command=self._on_scene_param_changed,
            )
            sb.pack(side="left", expand=True, fill="x", padx=2)
            sb.bind("<Return>", lambda _e: self._on_scene_param_changed())

        # Usuarios en polares (θ [°], r [m], elevación Z = 0 m) con casilla por usuario
        ue_hdr = ttk.Frame(lf_scene, style="Panel.TFrame")
        ue_hdr.pack(fill="x", pady=(2, 2))
        ttk.Label(ue_hdr, text="Usuario (Z=0)", width=13, style="Muted.TLabel").pack(side="left")
        ttk.Label(ue_hdr, text="Ángulo θ [°]", style="Muted.TLabel").pack(side="left", expand=True)
        ttk.Label(ue_hdr, text="Dist. r [m]", style="Muted.TLabel").pack(side="left", expand=True)

        self.ue1_spinboxes = self._build_polar_user_row(
            lf_scene,
            "UE 1",
            UE1_COLOR,
            self.var_ue1_enabled,
            self.var_ue1_angle,
            self.var_ue1_dist,
            self._on_user_toggle,
        )
        self.ue2_spinboxes = self._build_polar_user_row(
            lf_scene,
            "UE 2",
            UE2_COLOR,
            self.var_ue2_enabled,
            self.var_ue2_angle,
            self.var_ue2_dist,
            self._on_user_toggle,
        )

        # Balance de prioridad UE 1 / UE 2
        w_row = ttk.Frame(lf_scene, style="Panel.TFrame")
        w_row.pack(fill="x", pady=(6, 2))
        ttk.Label(w_row, text="Prioridad UE1/UE2:", style="Muted.TLabel").pack(side="left")
        self.lbl_weight_info = ttk.Label(w_row, text="50% / 50%", style="Metric.TLabel")
        self.lbl_weight_info.pack(side="right")

        self.scale_weight = ttk.Scale(
            lf_scene,
            from_=0.20,
            to=0.80,
            variable=self.var_weight_share,
            command=self._on_weight_changed,
        )
        self.scale_weight.pack(fill="x", pady=(0, 5))

        # Frecuencia RIS
        freq_row = ttk.Frame(lf_scene, style="Panel.TFrame")
        freq_row.pack(fill="x", pady=(2, 6))
        ttk.Label(freq_row, text="Frecuencia RIS [GHz]:").pack(side="left")
        sp_freq = ttk.Spinbox(
            freq_row,
            from_=15.0,
            to=30.0,
            increment=0.5,
            textvariable=self.var_freq_ghz,
            width=8,
            command=self._on_scene_param_changed,
        )
        sp_freq.pack(side="right")
        sp_freq.bind("<Return>", lambda _e: self._on_scene_param_changed())

        # Escenarios rápidos (2 UEs Asim. es aleatorio en cada pulsación)
        scen_btns = ttk.Frame(lf_scene, style="Panel.TFrame")
        scen_btns.pack(fill="x")
        ttk.Button(
            scen_btns, text="1 UE Centro", style="Secondary.TButton", command=lambda: self.load_preset_scene("1ue_center")
        ).pack(side="left", expand=True, fill="x", padx=(0, 2))
        ttk.Button(
            scen_btns, text="2 UEs Sim.", style="Secondary.TButton", command=lambda: self.load_preset_scene("2ue_sym")
        ).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(
            scen_btns, text="2 UEs Asim.", style="Secondary.TButton", command=lambda: self.load_preset_scene("2ue_asym")
        ).pack(side="left", expand=True, fill="x", padx=(2, 0))

        # 2. Configuración RIS (WMMSE, Superposición, surpRISe 1D/Direct Disc, Laya-RIS)
        lf_ris = ttk.Labelframe(parent, text="Configuración RIS 40x40", padding=(10, 7))
        lf_ris.pack(fill="x", pady=(0, 7))

        ttk.Label(lf_ris, text="Algoritmo:", style="Muted.TLabel").pack(anchor="w")
        self.combo_alg = ttk.Combobox(
            lf_ris,
            textvariable=self.var_algorithm,
            values=[label for _, label in ALGORITHM_CHOICES],
            state="readonly",
        )
        self.combo_alg.pack(fill="x", pady=(2, 5))
        self.combo_alg.bind("<<ComboboxSelected>>", lambda _e: self._on_algorithm_changed())

        ttk.Checkbutton(
            lf_ris,
            text="Auto-aplicar al mover o cambiar",
            variable=self.var_auto_apply,
        ).pack(anchor="w", pady=(0, 5))

        ttk.Button(
            lf_ris,
            text="Aplicar Configuración RIS",
            style="Primary.TButton",
            command=lambda: self.apply_ris_configuration(),
        ).pack(fill="x", pady=(0, 5))

        ttk.Label(lf_ris, text="Patrones de referencia:", style="Muted.TLabel").pack(anchor="w", pady=(0, 2))
        preset_grid = ttk.Frame(lf_ris, style="Panel.TFrame")
        preset_grid.pack(fill="x")
        for idx, (pkey, plabel) in enumerate(PRESET_CHOICES):
            r, c = divmod(idx, 2)
            btn = ttk.Button(
                preset_grid,
                text=plabel,
                style="Secondary.TButton",
                command=lambda k=pkey: self.apply_ris_configuration(algorithm=k),
            )
            btn.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 2, 2 if c == 0 else 0), pady=2)
        preset_grid.columnconfigure(0, weight=1)
        preset_grid.columnconfigure(1, weight=1)

        ttk.Label(
            lf_ris,
            textvariable=self.var_alg_note,
            style="Muted.TLabel",
            wraplength=290,
            justify="left",
        ).pack(anchor="w", pady=(5, 0))

        # 3. Visualización VNA
        lf_vna = ttk.Labelframe(parent, text="Visualización VNA", padding=(10, 7))
        lf_vna.pack(fill="x", pady=(0, 7))

        ttk.Label(lf_vna, text="Dominio:", style="Muted.TLabel").pack(anchor="w")
        self.combo_domain = ttk.Combobox(
            lf_vna,
            textvariable=self.var_domain,
            values=[label for _, label in DOMAIN_CHOICES],
            state="readonly",
        )
        self.combo_domain.pack(fill="x", pady=(2, 5))
        self.combo_domain.bind("<<ComboboxSelected>>", lambda _e: self._on_domain_changed())

        win_row = ttk.Frame(lf_vna, style="Panel.TFrame")
        win_row.pack(fill="x", pady=(0, 5))
        ttk.Label(win_row, text="Ventana IFFT:", style="Muted.TLabel").pack(side="left")
        self.combo_window = ttk.Combobox(
            win_row,
            textvariable=self.var_window,
            values=[label for _, label in WINDOW_CHOICES],
            state="readonly",
            width=14,
        )
        self.combo_window.pack(side="right")
        self.combo_window.bind("<<ComboboxSelected>>", lambda _e: self._refresh_vna_plots())

        xr = ttk.Frame(lf_vna, style="Panel.TFrame")
        xr.pack(fill="x", pady=2)
        ttk.Label(xr, text="Eje X:", width=6, style="Muted.TLabel").pack(side="left")
        ent_xmin = ttk.Entry(xr, textvariable=self.var_xmin, width=7)
        ent_xmin.pack(side="left", padx=2)
        ent_xmin.bind("<Return>", lambda _e: self._apply_x_limits())
        ttk.Label(xr, text="a", style="Muted.TLabel").pack(side="left")
        ent_xmax = ttk.Entry(xr, textvariable=self.var_xmax, width=7)
        ent_xmax.pack(side="left", padx=2)
        ent_xmax.bind("<Return>", lambda _e: self._apply_x_limits())
        ttk.Button(xr, text="Todo", style="Secondary.TButton", width=5, command=self._reset_x_limits).pack(side="right")

        yr = ttk.Frame(lf_vna, style="Panel.TFrame")
        yr.pack(fill="x", pady=2)
        ttk.Label(yr, text="Eje Y:", width=6, style="Muted.TLabel").pack(side="left")
        ent_ymin = ttk.Entry(yr, textvariable=self.var_ymin, width=7)
        ent_ymin.pack(side="left", padx=2)
        ent_ymin.bind("<Return>", lambda _e: self._apply_y_limits())
        ttk.Label(yr, text="a", style="Muted.TLabel").pack(side="left")
        ent_ymax = ttk.Entry(yr, textvariable=self.var_ymax, width=7)
        ent_ymax.pack(side="left", padx=2)
        ent_ymax.bind("<Return>", lambda _e: self._apply_y_limits())
        ttk.Button(yr, text="Auto", style="Secondary.TButton", width=5, command=self.autoscale_y).pack(side="right")

        ttk.Checkbutton(
            lf_vna,
            text="Auto-Y continuo",
            variable=self.var_auto_y,
        ).pack(anchor="w", pady=(3, 4))

        tr_row = ttk.Frame(lf_vna, style="Panel.TFrame")
        tr_row.pack(fill="x")
        ttk.Checkbutton(tr_row, text="UE 1 (S21 / S12)", variable=self.var_show_ue1, command=self._update_trace_visibility).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(tr_row, text="UE 2 (S31 / S13)", variable=self.var_show_ue2, command=self._update_trace_visibility).pack(side="left")

        tip = ttk.Frame(parent, style="Card.TFrame", padding=(9, 6))
        tip.pack(fill="x", pady=(0, 7))
        ttk.Label(
            tip,
            text="Interacción:\n• Mapa: clic izq. mueve UE 1 | clic der. mueve UE 2\n• Gráficas VNA: rueda o barra de zoom/pan para ajustar ejes.",
            style="Muted.TLabel",
            background=BG_CARD,
            wraplength=296,
            justify="left",
        ).pack(anchor="w")

        # 4. Ventana de Estado / Mensajes (RIS y VNA)
        lf_log = ttk.Labelframe(parent, text="Estado / Mensajes (RIS y VNA)", padding=(8, 6))
        lf_log.pack(fill="x", pady=(0, 8))

        self.txt_status_log = tk.Text(
            lf_log,
            height=5,
            bg=BG_PLOT,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief="flat",
            font=("Consolas", 8),
            wrap="word",
            state="disabled",
        )
        self.txt_status_log.pack(fill="x", expand=True)
        self._append_status_log("Listo. Marca 'UDP RIS' arriba a la derecha para enviar a la RIS.")

    def _build_polar_user_row(
        self,
        parent: tk.Misc,
        label: str,
        color: str,
        var_enabled: tk.BooleanVar,
        var_angle: tk.StringVar,
        var_dist: tk.StringVar,
        toggle_cb,
    ) -> List[ttk.Spinbox]:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)

        tag_box = ttk.Frame(row, style="Panel.TFrame", width=92)
        tag_box.pack(side="left")
        ttk.Checkbutton(tag_box, variable=var_enabled, command=toggle_cb).pack(side="left")
        dot = tk.Canvas(tag_box, width=10, height=10, bg=BG_PANEL, highlightthickness=0)
        dot.create_oval(1, 1, 9, 9, fill=color, outline="")
        dot.pack(side="left", padx=(2, 4))
        ttk.Label(tag_box, text=label, width=5).pack(side="left")

        sb_ang = ttk.Spinbox(
            row,
            from_=-65.0,
            to=65.0,
            increment=2.0,
            textvariable=var_angle,
            width=8,
            command=self._on_scene_param_changed,
        )
        sb_ang.pack(side="left", expand=True, fill="x", padx=2)
        sb_ang.bind("<Return>", lambda _e: self._on_scene_param_changed())

        sb_dist = ttk.Spinbox(
            row,
            from_=0.50,
            to=4.50,
            increment=0.10,
            textvariable=var_dist,
            width=8,
            command=self._on_scene_param_changed,
        )
        sb_dist.pack(side="left", expand=True, fill="x", padx=2)
        sb_dist.bind("<Return>", lambda _e: self._on_scene_param_changed())
        return [sb_ang, sb_dist]

    def _build_right_workspace(self, parent: ttk.Frame) -> None:
        # Más altura para las señales del VNA (60%) y paneles RIS/heatmap más compactos (40%)
        parent.rowconfigure(0, weight=40)
        parent.rowconfigure(1, weight=60)
        parent.columnconfigure(0, weight=1)

        top_row = ttk.Frame(parent, style="TFrame")
        top_row.grid(row=0, column=0, sticky="nsew", pady=(0, 7))
        top_row.rowconfigure(0, weight=1)
        top_row.columnconfigure(0, weight=64)
        top_row.columnconfigure(1, weight=36)

        # Tarjeta Mapa de Calor
        self.hm_card = ttk.Frame(top_row, style="Card.TFrame", padding=(8, 5))
        self.hm_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        hm_hdr = ttk.Frame(self.hm_card, style="Card.TFrame")
        hm_hdr.pack(fill="x", pady=(0, 2))
        ttk.Label(
            hm_hdr,
            text="Mapa de Calor 2D de la RIS (Plano X-Y, boresight +Y)",
            font=("Segoe UI", 9, "bold"),
            foreground=FG_PRIMARY,
            background=BG_CARD,
        ).pack(side="left")

        mode_box = ttk.Frame(hm_hdr, style="Card.TFrame")
        mode_box.pack(side="right")
        ttk.Button(
            mode_box, text="S_norm [dB]", style="Secondary.TButton", command=lambda: self._set_heatmap_mode("S_norm")
        ).pack(side="left", padx=2)
        ttk.Button(
            mode_box, text="|H|² [dB]", style="Secondary.TButton", command=lambda: self._set_heatmap_mode("P_abs")
        ).pack(side="left", padx=2)

        self.hm_plot_host = ttk.Frame(self.hm_card, style="Card.TFrame")
        self.hm_plot_host.pack(fill="both", expand=True)

        hm_ftr = ttk.Frame(self.hm_card, style="Card.TFrame")
        hm_ftr.pack(fill="x", pady=(1, 0))
        ttk.Label(
            hm_ftr,
            textvariable=self.var_hm_metrics,
            style="Metric.TLabel",
            background=BG_CARD,
        ).pack(side="left")

        # Tarjeta Matriz RIS 40x40
        self.ris_card = ttk.Frame(top_row, style="Card.TFrame", padding=(8, 5))
        self.ris_card.grid(row=0, column=1, sticky="nsew")

        ris_hdr = ttk.Frame(self.ris_card, style="Card.TFrame")
        ris_hdr.pack(fill="x", pady=(0, 2))
        ttk.Label(
            ris_hdr,
            text="Configuración Actual RIS 40x40",
            font=("Segoe UI", 9, "bold"),
            foreground=FG_PRIMARY,
            background=BG_CARD,
        ).pack(side="left")

        self.ris_plot_host = ttk.Frame(self.ris_card, style="Card.TFrame")
        self.ris_plot_host.pack(fill="both", expand=True)

        ris_ftr = ttk.Frame(self.ris_card, style="Card.TFrame")
        ris_ftr.pack(fill="x", pady=(1, 0))
        ttk.Label(
            ris_ftr,
            textvariable=self.var_ris_meta,
            style="Metric.TLabel",
            background=BG_CARD,
        ).pack(side="left")

        # Fila inferior (más alta): Señales del VNA con barra de zoom/pan
        self.vna_card = ttk.Frame(parent, style="Card.TFrame", padding=(8, 5))
        self.vna_card.grid(row=1, column=0, sticky="nsew")

        vna_hdr = ttk.Frame(self.vna_card, style="Card.TFrame")
        vna_hdr.pack(fill="x", pady=(0, 2))
        ttk.Label(
            vna_hdr,
            text="Señales del VNA en Tiempo Real",
            font=("Segoe UI", 9, "bold"),
            foreground=FG_PRIMARY,
            background=BG_CARD,
        ).pack(side="left")

        marker_box = ttk.Frame(vna_hdr, style="Card.TFrame")
        marker_box.pack(side="right")
        ttk.Checkbutton(
            marker_box,
            text="Marcador (clic izq: fijar | der: quitar)",
            variable=self.var_vna_marker,
            command=self._on_marker_toggle,
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            marker_box,
            text="Quitar M1",
            style="Secondary.TButton",
            command=self._clear_vna_marker,
        ).pack(side="left")

        self.vna_plot_host = ttk.Frame(self.vna_card, style="Card.TFrame")
        self.vna_plot_host.pack(fill="both", expand=True)

        self.vna_toolbar_host = ttk.Frame(self.vna_card, style="Card.TFrame")
        self.vna_toolbar_host.pack(fill="x", pady=(2, 0))

    # =========================================================================
    # INICIALIZACIÓN DE FIGURAS MATPLOTLIB
    # =========================================================================
    def _attach_canvas(self, fig: Figure, host: ttk.Frame) -> Any:
        if self._headless:
            return FigureCanvasAgg(fig)
        canvas = FigureCanvasTkAgg(fig, master=host)
        canvas.get_tk_widget().configure(bg=BG_CARD, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return canvas

    def _init_figures(self) -> None:
        # 1. Figura Mapa de Calor 2D (compacta para dejar más altura al VNA)
        self.fig_hm = Figure(figsize=(6.2, 2.75), dpi=100, facecolor=BG_CARD)
        self.fig_hm.subplots_adjust(left=0.09, right=0.89, top=0.94, bottom=0.17)
        self.ax_hm = self.fig_hm.add_subplot(111)
        style_dark_axes(
            self.ax_hm,
            xlabel="Posición Lateral X [m]  (Clic izq: UE 1 | Clic der: UE 2)",
            ylabel="Distancia Frontal Y [m]",
            grid_alpha=0.18,
        )

        self.im_hm = self.ax_hm.imshow(
            np.full((self.engine.grid_ny, self.engine.grid_nx), -25.0),
            extent=[HEATMAP_X_RANGE[0], HEATMAP_X_RANGE[1], HEATMAP_Y_RANGE[0], HEATMAP_Y_RANGE[1]],
            origin="lower",
            aspect="auto",
            cmap="inferno",
            interpolation="bilinear",
            vmin=-25.0,
            vmax=0.0,
            zorder=1,
        )
        self.cbar_hm = self.fig_hm.colorbar(self.im_hm, ax=self.ax_hm, pad=0.02, fraction=0.046)
        self.cbar_hm.set_label("S_norm(x,y) [dB]", color=FG_PRIMARY, fontsize=8.0, fontweight="bold")
        self.cbar_hm.ax.tick_params(colors="#CBD5E1", labelsize=7.5)
        self.cbar_hm.outline.set_edgecolor(BORDER)

        self.ax_hm.axhspan(0.0, HEATMAP_Y_RANGE[0], color="#020617", alpha=0.95, zorder=0)
        ris_rect = Rectangle(
            (-0.58, 0.0), 1.16, 0.17, facecolor=ACCENT_CYAN, edgecolor="white", lw=1.4, zorder=7
        )
        self.ax_hm.add_patch(ris_rect)
        ris_arrow = FancyArrowPatch(
            (0.0, 0.17), (0.0, 0.48), arrowstyle="-|>", mutation_scale=11, color=ACCENT_CYAN, lw=1.8, zorder=7
        )
        self.ax_hm.add_patch(ris_arrow)
        self.ax_hm.text(
            0.0, 0.085, "RIS 40x40", color="#020617", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=8
        )

        tx = self.engine.tx_pos
        self.sc_tx = self.ax_hm.scatter(
            [tx[0]], [tx[1]], marker="^", s=125, color=TX_COLOR, edgecolor="#020617", lw=1.1, label="TX", zorder=8
        )
        self.sc_ue1 = self.ax_hm.scatter(
            [DEFAULT_UE1_POS[0]], [DEFAULT_UE1_POS[1]], marker="s", s=135, color=UE1_COLOR, edgecolor="white", lw=1.6, label="UE 1", zorder=9
        )
        self.sc_ue2 = self.ax_hm.scatter(
            [DEFAULT_UE2_POS[0]], [DEFAULT_UE2_POS[1]], marker="D", s=120, color=UE2_COLOR, edgecolor="white", lw=1.5, label="UE 2", zorder=9
        )
        self.ax_hm.set_xlim(*HEATMAP_X_RANGE)
        self.ax_hm.set_ylim(0.0, HEATMAP_Y_RANGE[1])
        self.ax_hm.set_xticks(np.arange(-3.5, 3.6, 0.5))
        self.ax_hm.set_yticks(np.arange(0.0, 4.6, 0.5))
        self.ax_hm.set_axisbelow(False)
        self.ax_hm.grid(True, which="major", color="white", linestyle=":", linewidth=0.75, alpha=0.38, zorder=4)
        leg_hm = self.ax_hm.legend(loc="upper right", fontsize=7.5, frameon=True, ncol=3)
        style_dark_legend(leg_hm)

        self.canvas_hm = self._attach_canvas(self.fig_hm, self.hm_plot_host)
        if not self._headless:
            self.canvas_hm.mpl_connect("button_press_event", self._on_heatmap_click)

        # 2. Figura Configuración RIS 40x40 (compacta)
        self.fig_ris = Figure(figsize=(3.3, 2.75), dpi=100, facecolor=BG_CARD)
        self.fig_ris.subplots_adjust(left=0.14, right=0.95, top=0.88, bottom=0.20)
        self.ax_ris = self.fig_ris.add_subplot(111)
        style_dark_axes(
            self.ax_ris,
            xlabel="Columna RIS (0 - 39)",
            ylabel="Fila RIS (0 - 39)",
            grid_alpha=0.0,
        )
        self.im_ris = self.ax_ris.imshow(
            self._last_mask,
            cmap=RIS_MASK_CMAP,
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="equal",
        )
        self.ris_title = self.ax_ris.set_title(
            "Matriz de estados (1 bit)", color=FG_PRIMARY, fontsize=8.5, fontweight="bold", pad=4
        )
        legend_handles = [
            Patch(facecolor="#1E3A8A", edgecolor="white", linewidth=0.6, label="0° (0)"),
            Patch(facecolor="#F97316", edgecolor="white", linewidth=0.6, label="180° (1)"),
        ]
        leg_ris = self.ax_ris.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            fontsize=7.5,
            frameon=True,
        )
        style_dark_legend(leg_ris)
        self.canvas_ris = self._attach_canvas(self.fig_ris, self.ris_plot_host)

        # 3. Figura Señales VNA (más alta, títulos solo "Downlink" y "Uplink", zoom y pan)
        self.fig_vna = Figure(figsize=(10.8, 4.3), dpi=100, facecolor=BG_CARD)
        self.fig_vna.subplots_adjust(left=0.06, right=0.985, top=0.91, bottom=0.14, wspace=0.14)

        self.ax_dl = self.fig_vna.add_subplot(121)
        self.ax_ul = self.fig_vna.add_subplot(122)

        style_dark_axes(
            self.ax_dl,
            title="Downlink",
            xlabel="Frecuencia [GHz]",
            ylabel="Magnitud [dB]",
            grid_alpha=0.28,
        )
        style_dark_axes(
            self.ax_ul,
            title="Uplink",
            xlabel="Frecuencia [GHz]",
            ylabel="Magnitud [dB]",
            grid_alpha=0.28,
        )

        self.vna_lines: Dict[int, Any] = {}
        (self.vna_lines[0],) = self.ax_dl.plot([], [], color=DL_COLORS[0], lw=1.45, label="S21 (UE1)", alpha=0.95)
        (self.vna_lines[1],) = self.ax_dl.plot([], [], color=DL_COLORS[1], lw=1.45, label="S31 (UE2)", alpha=0.95)
        (self.vna_lines[3],) = self.ax_ul.plot([], [], color=UL_COLORS[0], lw=1.45, label="S12 (UE1)", alpha=0.95)
        (self.vna_lines[4],) = self.ax_ul.plot([], [], color=UL_COLORS[1], lw=1.45, label="S13 (UE2)", alpha=0.95)

        style_dark_legend(self.ax_dl.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True))
        style_dark_legend(self.ax_ul.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True))

        self.ax_dl.set_xlim(F_START / 1e9, F_STOP / 1e9)
        self.ax_ul.set_xlim(F_START / 1e9, F_STOP / 1e9)
        self.ax_dl.set_ylim(-85.0, -25.0)
        self.ax_ul.set_ylim(-85.0, -25.0)

        # Artistas de marcador dinámico (hover) y marcador fijado (M1) por subplot
        self._vna_marker_artists: Dict[str, Dict[str, Any]] = {}
        for key, ax in (("dl", self.ax_dl), ("ul", self.ax_ul)):
            vline = ax.axvline(0.0, color=ACCENT_CYAN, ls="--", lw=0.9, alpha=0.65, visible=False, zorder=8)
            (h_pt,) = ax.plot([], [], marker="o", ms=6, color=ACCENT_CYAN, mec="white", mew=1.0, visible=False, zorder=9)
            h_ann = ax.annotate(
                "",
                xy=(0.0, 0.0),
                xytext=(10, 12),
                textcoords="offset points",
                color=FG_PRIMARY,
                fontsize=7.8,
                fontfamily="Consolas",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0F172A", edgecolor=ACCENT_CYAN, alpha=0.93),
                visible=False,
                zorder=10,
            )
            (p_pt,) = ax.plot([], [], marker="D", ms=7, color="#F59E0B", mec="white", mew=1.2, visible=False, zorder=11)
            p_ann = ax.annotate(
                "",
                xy=(0.0, 0.0),
                xytext=(10, -26),
                textcoords="offset points",
                color=FG_PRIMARY,
                fontsize=8.0,
                fontweight="bold",
                fontfamily="Consolas",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#1E293B", edgecolor="#F59E0B", alpha=0.95),
                arrowprops=dict(arrowstyle="-", color="#F59E0B", lw=1.0),
                visible=False,
                zorder=12,
            )
            self._vna_marker_artists[key] = {
                "ax": ax,
                "vline": vline,
                "hover_pt": h_pt,
                "hover_ann": h_ann,
                "pin_pt": p_pt,
                "pin_ann": p_ann,
            }

        self.canvas_vna = self._attach_canvas(self.fig_vna, self.vna_plot_host)
        self.vna_toolbar = None
        if not self._headless:
            self.vna_toolbar = DarkNavigationToolbar(
                self.canvas_vna,
                self.vna_toolbar_host,
                on_view_change=self._sync_axis_vars_from_plots,
            )
            self.vna_toolbar.update()
            self.vna_toolbar.pack(side="left", fill="x", expand=True)
            self.canvas_vna.mpl_connect("scroll_event", self._on_vna_scroll_zoom)
            self.canvas_vna.mpl_connect("motion_notify_event", self._on_vna_mouse_move)
            self.canvas_vna.mpl_connect("button_press_event", self._on_vna_mouse_click)
            self.canvas_vna.mpl_connect("axes_leave_event", self._on_vna_axes_leave)

        self._update_trace_visibility()

    # =========================================================================
    # LECTURA SEGURA DE PARÁMETROS DE UI
    # =========================================================================
    @staticmethod
    def _parse_float(var: tk.StringVar, fallback: float) -> float:
        try:
            val = float(var.get().strip().replace(",", "."))
            return val if np.isfinite(val) else fallback
        except (tk.TclError, ValueError):
            return fallback

    def _get_tx_pos(self) -> Tuple[float, float, float]:
        tx = self.engine.tx_pos
        return (
            self._parse_float(self.var_tx_x, float(tx[0])),
            self._parse_float(self.var_tx_y, float(tx[1])),
            self._parse_float(self.var_tx_z, float(tx[2])),
        )

    def _get_freq_ghz(self) -> float:
        f = self._parse_float(self.var_freq_ghz, self.engine.freq_hz / 1e9)
        return float(np.clip(f, 1.0, 100.0))

    def _get_active_users(
        self,
    ) -> Tuple[List[Tuple[float, float, float]], List[float], List[int]]:
        """Devuelve (posiciones_3D, pesos, uids) de los usuarios activos (0, 1 o 2) con elevación Z=0."""
        ues: List[Tuple[float, float, float]] = []
        uids: List[int] = []

        if self.var_ue1_enabled.get():
            ang1 = float(np.clip(self._parse_float(self.var_ue1_angle, -20.0), -80.0, 80.0))
            dist1 = float(np.clip(self._parse_float(self.var_ue1_dist, 1.50), 0.25, 10.0))
            ues.append(polar_to_cart_xy(ang1, dist1, z_m=0.0))
            uids.append(1)

        if self.var_ue2_enabled.get():
            ang2 = float(np.clip(self._parse_float(self.var_ue2_angle, 22.0), -80.0, 80.0))
            dist2 = float(np.clip(self._parse_float(self.var_ue2_dist, 2.00), 0.25, 10.0))
            ues.append(polar_to_cart_xy(ang2, dist2, z_m=0.0))
            uids.append(2)

        if len(ues) == 2:
            w1 = float(np.clip(self.var_weight_share.get(), 0.2, 0.8))
            weights = [w1, 1.0 - w1]
        elif len(ues) == 1:
            weights = [1.0]
        else:
            weights = []
        return ues, weights, uids

    def _current_alg_key(self) -> str:
        return self._alg_label_to_key.get(self.var_algorithm.get(), "wmmse_mm")

    # =========================================================================
    # INTERACCIÓN Y CONTROL DE ESCENARIO / RIS
    # =========================================================================
    def _sync_endpoint(self) -> None:
        ip = self.var_ris_ip.get().strip() or DEFAULT_RIS_IP
        try:
            port = int(self.var_ris_port.get().strip())
        except ValueError:
            port = DEFAULT_RIS_PORT
            self.var_ris_port.set(str(port))
        self.engine.set_endpoint(ip, port)

    def _append_status_log(self, msg: str) -> None:
        """Añade un mensaje con hora a la caja 'Estado / Mensajes' de la barra izquierda."""
        if not hasattr(self, "txt_status_log") or self.txt_status_log is None:
            return
        ts = datetime.now().strftime("%H:%M:%S")
        try:
            self.txt_status_log.configure(state="normal")
            self.txt_status_log.insert("end", f"[{ts}] {msg}\n")
            lines = int(self.txt_status_log.index("end-1c").split(".")[0])
            if lines > 40:
                self.txt_status_log.delete("1.0", f"{lines - 40}.0")
            self.txt_status_log.see("end")
            self.txt_status_log.configure(state="disabled")
        except tk.TclError:
            pass

    def _set_status(self, msg: str, log: bool = True) -> None:
        self.var_status.set(msg)
        if log:
            self._append_status_log(msg)

    def _on_udp_toggle(self) -> None:
        self._sync_endpoint()
        if self.var_send_udp.get():
            msg = f"UDP activo -> {self.engine.server_ip}:{self.engine.server_port}"
            self._set_status(msg)
            self.var_udp_status.set(msg)
        else:
            msg = "UDP desactivado (solo simulación local)"
            self._set_status(msg)
            self.var_udp_status.set(msg)

    def _on_ris_on(self) -> None:
        self._sync_endpoint()
        _, msg = self.engine.turn_on()
        self._set_status(msg)
        self.var_udp_status.set(msg)

    def _on_ris_off(self) -> None:
        self._sync_endpoint()
        _, msg = self.engine.turn_off()
        self._set_status(msg)
        self.var_udp_status.set(msg)

    def _on_user_toggle(self) -> None:
        u1_on = self.var_ue1_enabled.get()
        u2_on = self.var_ue2_enabled.get()

        for sb in self.ue1_spinboxes:
            sb.configure(state="normal" if u1_on else "disabled")
        for sb in self.ue2_spinboxes:
            sb.configure(state="normal" if u2_on else "disabled")
        self.scale_weight.configure(state="normal" if (u1_on and u2_on) else "disabled")

        self._update_trace_visibility()
        if not u1_on and not u2_on:
            self.worker.update_demo_scene([], freq_ghz=self._get_freq_ghz())
            self.var_alg_note.set("Sin usuarios activos. Activa UE 1 o UE 2 para beamforming.")
            self._refresh_heatmap_and_markers(precomputed_metrics=[])
            return

        if self.var_auto_apply.get() and not self._suppress_auto_apply:
            self.apply_ris_configuration()
        else:
            self._refresh_heatmap_and_markers()

    def _on_weight_changed(self, _value: str) -> None:
        w1 = int(round(self.var_weight_share.get() * 100))
        self.lbl_weight_info.configure(text=f"{w1}% / {100 - w1}%")
        if (
            self.var_auto_apply.get()
            and not self._suppress_auto_apply
            and self.var_ue1_enabled.get()
            and self.var_ue2_enabled.get()
        ):
            self.apply_ris_configuration()

    def _on_scene_param_changed(self) -> None:
        if self._suppress_auto_apply:
            return
        if self.var_auto_apply.get():
            self.apply_ris_configuration()
        else:
            tx = self._get_tx_pos()
            f_ghz = self._get_freq_ghz()
            self.engine.update_scene(tx_pos=tx, freq_hz=f_ghz * 1e9)
            self._refresh_heatmap_and_markers()

    def _on_algorithm_changed(self) -> None:
        if self.var_auto_apply.get() and not self._suppress_auto_apply:
            self.apply_ris_configuration()

    def _on_heatmap_click(self, event) -> None:
        if event.inaxes != self.ax_hm or event.xdata is None or event.ydata is None:
            return
        x = float(np.clip(event.xdata, HEATMAP_X_RANGE[0] + 0.05, HEATMAP_X_RANGE[1] - 0.05))
        y = float(np.clip(event.ydata, HEATMAP_Y_RANGE[0] + 0.05, HEATMAP_Y_RANGE[1] - 0.05))
        ang_deg, dist_m = cart_to_polar_xy(x, y)

        if event.button == 1:
            if not self.var_ue1_enabled.get():
                self.var_status.set("Activa la casilla de UE 1 para colocarlo con clic izquierdo.")
                return
            self.var_ue1_angle.set(f"{ang_deg:.1f}")
            self.var_ue1_dist.set(f"{dist_m:.2f}")
            self.var_status.set(f"UE 1 movido a θ={ang_deg:+.1f}°, r={dist_m:.2f} m (X={x:+.2f}, Y={y:.2f} m)")
        elif event.button == 3:
            if not self.var_ue2_enabled.get():
                self.var_status.set("Activa la casilla de UE 2 para colocarlo con clic derecho.")
                return
            self.var_ue2_angle.set(f"{ang_deg:.1f}")
            self.var_ue2_dist.set(f"{dist_m:.2f}")
            self.var_status.set(f"UE 2 movido a θ={ang_deg:+.1f}°, r={dist_m:.2f} m (X={x:+.2f}, Y={y:.2f} m)")
        else:
            return

        if self.var_auto_apply.get():
            self.apply_ris_configuration()
        else:
            self._refresh_heatmap_and_markers()

    def load_preset_scene(self, preset_name: str) -> None:
        self._suppress_auto_apply = True
        try:
            self.var_tx_x.set("0.00")
            self.var_tx_y.set("1.10")
            self.var_tx_z.set("0.00")
            if preset_name == "1ue_center":
                self.var_ue1_enabled.set(True)
                self.var_ue2_enabled.set(False)
                self.var_ue1_angle.set("0.0")
                self.var_ue1_dist.set("2.10")
                self.var_algorithm.set(self._alg_key_to_label["1d_search"])
            elif preset_name == "2ue_sym":
                self.var_ue1_enabled.set(True)
                self.var_ue2_enabled.set(True)
                self.var_ue1_angle.set("-28.0")
                self.var_ue1_dist.set("2.40")
                self.var_ue2_angle.set("28.0")
                self.var_ue2_dist.set("2.40")
                self.var_weight_share.set(0.50)
                self.lbl_weight_info.configure(text="50% / 50%")
                if self._current_alg_key() in SURPRISE_1UE_ALGORITHMS:
                    self.var_algorithm.set(self._alg_key_to_label["wmmse_mm"])
            elif preset_name == "2ue_asym":
                sample = sample_random_asymmetric_2ues()
                self.var_ue1_enabled.set(True)
                self.var_ue2_enabled.set(True)
                self.var_ue1_angle.set(f"{sample['ue1_angle_deg']:.1f}")
                self.var_ue1_dist.set(f"{sample['ue1_dist_m']:.2f}")
                self.var_ue2_angle.set(f"{sample['ue2_angle_deg']:.1f}")
                self.var_ue2_dist.set(f"{sample['ue2_dist_m']:.2f}")
                w1 = float(sample["weight_share"])
                self.var_weight_share.set(w1)
                w1_pct = int(round(w1 * 100))
                self.lbl_weight_info.configure(text=f"{w1_pct}% / {100 - w1_pct}%")
                if self._current_alg_key() in SURPRISE_1UE_ALGORITHMS:
                    self.var_algorithm.set(self._alg_key_to_label["wmmse_mm"])
            self._on_user_toggle()
        finally:
            self._suppress_auto_apply = False

        self.apply_ris_configuration()

    def apply_ris_configuration(
        self,
        algorithm: Optional[str] = None,
        force_local_only: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Calcula y aplica la configuración 40x40 de la RIS y actualiza el mapa de calor."""
        self._sync_endpoint()
        tx = self._get_tx_pos()
        f_ghz = self._get_freq_ghz()
        self.engine.update_scene(tx_pos=tx, freq_hz=f_ghz * 1e9)

        ues, weights, uids = self._get_active_users()
        alg_key = algorithm or self._current_alg_key()
        is_preset = alg_key in {k for k, _ in PRESET_CHOICES}

        if len(ues) == 0 and not is_preset:
            self.var_alg_note.set("Sin usuarios activos. Activa UE 1 o UE 2 para optimizar la RIS.")
            self.var_status.set("Activa al menos un usuario (UE 1 o UE 2) o elige un patrón de referencia.")
            self.worker.update_demo_scene([], freq_ghz=f_ghz)
            self._refresh_heatmap_and_markers(precomputed_metrics=[])
            return None

        if alg_key == "laya_ris" and not self.engine.is_laya_loaded:
            if self._headless:
                self.engine.preload_laya()
            else:
                self._start_laya_async_load()
                return None

        send_udp = (not force_local_only) and self.var_send_udp.get()

        try:
            info = self.engine.compute_configuration(
                algorithm=alg_key,
                ue_positions=ues,
                weights=weights,
                ue_uids=uids,
                send_udp=send_udp,
            )
        except Exception as exc:
            self.var_status.set(f"Error al calcular {alg_key}: {exc}")
            self.var_alg_note.set(f"Error en {alg_key}: {exc}")
            return None

        self._last_ris_info = info
        self._last_mask = info["mask"]

        self.worker.update_demo_scene(info["ue_metrics"], freq_ghz=f_ghz)

        self.im_ris.set_data(self._last_mask)
        pct1 = info["pct_state_1"]
        pct0 = 100.0 - pct1
        disp_alg = "Laya-RIS" if alg_key == "laya_ris" else alg_key
        self.ris_title.set_text(f"RIS 40x40 · {disp_alg} ({info['latency_ms']:.1f} ms)")
        self.var_ris_meta.set(f"0°: {pct0:.1f}%  |  180°: {pct1:.1f}%  |  {info['latency_ms']:.1f} ms")
        self.canvas_ris.draw_idle()

        if info["note"]:
            self.var_alg_note.set(info["note"])
        elif is_preset:
            self.var_alg_note.set(f"Patrón de referencia aplicado: {alg_key}.")
        else:
            self.var_alg_note.set(
                f"Algoritmo activo: {disp_alg} ({len(ues)} UE{'s' if len(ues) > 1 else ''})."
            )

        s_norm_db, p_abs_db = self.engine.evaluate_heatmap(self._last_mask)
        self._last_s_norm_db = s_norm_db
        self._last_p_abs_db = p_abs_db
        self._refresh_heatmap_and_markers(precomputed_metrics=info["ue_metrics"])

        if info["udp_error"]:
            msg = f"Error UDP: {info['udp_error']}"
            self._set_status(f"Máscara aplicada en simulación ({msg})")
            self.var_udp_status.set(msg)
        elif info["udp_sent"]:
            msg = f"[{disp_alg}] Enviada a {self.engine.server_ip}:{self.engine.server_port} ({info['latency_ms']:.1f} ms)"
            self._set_status(msg)
            self.var_udp_status.set(msg)
        else:
            self._set_status(
                f"[{disp_alg}] Calculada en {info['latency_ms']:.1f} ms (f = {f_ghz:.2f} GHz, {len(ues)} UE{'s' if len(ues) != 1 else ''})"
            )
        return info

    def _set_heatmap_mode(self, mode: str) -> None:
        self.var_heatmap_mode.set(mode)
        self._refresh_heatmap_and_markers()

    def _refresh_heatmap_and_markers(
        self,
        precomputed_metrics: Optional[List[Dict[str, float]]] = None,
    ) -> None:
        if self._last_s_norm_db is None or self._last_p_abs_db is None:
            return

        mode = self.var_heatmap_mode.get()
        if mode == "P_abs":
            peak = float(np.max(self._last_p_abs_db))
            self.im_hm.set_data(self._last_p_abs_db)
            self.im_hm.set_clim(peak - 28.0, peak + 0.5)
            self.cbar_hm.set_label("|H(x,y)|² [dB]", color=FG_PRIMARY, fontsize=8.0, fontweight="bold")
        else:
            self.im_hm.set_data(self._last_s_norm_db)
            self.im_hm.set_clim(-25.0, 0.0)
            self.cbar_hm.set_label("S_norm(x,y) [dB]", color=FG_PRIMARY, fontsize=8.0, fontweight="bold")

        tx = self.engine.tx_pos
        ues, _, uids = self._get_active_users()
        pos_by_uid = {uid: pos for uid, pos in zip(uids, ues)}

        self.sc_tx.set_offsets(np.array([[tx[0], tx[1]]]))
        if 1 in pos_by_uid:
            p1 = pos_by_uid[1]
            self.sc_ue1.set_offsets(np.array([[p1[0], p1[1]]]))
            self.sc_ue1.set_visible(True)
        else:
            self.sc_ue1.set_offsets(np.empty((0, 2)))
            self.sc_ue1.set_visible(False)

        if 2 in pos_by_uid:
            p2 = pos_by_uid[2]
            self.sc_ue2.set_offsets(np.array([[p2[0], p2[1]]]))
            self.sc_ue2.set_visible(True)
        else:
            self.sc_ue2.set_offsets(np.empty((0, 2)))
            self.sc_ue2.set_visible(False)

        if precomputed_metrics is not None:
            metrics = precomputed_metrics
        else:
            metrics = self.engine.evaluate_ues(self._last_mask, ues, ue_uids=uids) if ues else []

        by_uid = {int(round(m["uid"])): m for m in metrics}
        parts = []
        if 1 in by_uid:
            m1 = by_uid[1]
            parts.append(f"UE 1: {m1['s_norm_db']:+.1f} dB ({m1['d_total_m']:.2f} m)")
        else:
            parts.append("UE 1: inactivo")
        if 2 in by_uid:
            m2 = by_uid[2]
            parts.append(f"UE 2: {m2['s_norm_db']:+.1f} dB ({m2['d_total_m']:.2f} m)")
        else:
            parts.append("UE 2: inactivo")
        self.var_hm_metrics.set("   |   ".join(parts))

        self.canvas_hm.draw_idle()

    # =========================================================================
    # CONTROL DEL VNA, MARCADORES, ZOOM INTERACTIVO Y GRÁFICAS EN TIEMPO REAL
    # =========================================================================
    def _format_vna_x(self, x_val: float) -> str:
        if self._current_domain == "freq_ghz":
            return f"{x_val:.3f} GHz"
        if self._current_domain == "td_ns":
            return f"{x_val:.2f} ns"
        return f"{x_val:.2f} m"

    def _find_nearest_vna_point(
        self,
        ax_key: str,
        xdata: float,
        ydata: float,
    ) -> Optional[Tuple[int, float, float]]:
        """Devuelve (trace_idx, x_snap, y_snap) del punto visualmente más cercano al cursor en 2D."""
        if self._last_x_vec is None or self._last_mag_db is None or len(self._last_x_vec) == 0:
            return None
        trace_indices = (0, 1) if ax_key == "dl" else (3, 4)
        visible = [i for i in trace_indices if i in self.vna_lines and self.vna_lines[i].get_visible()]
        if not visible:
            return None

        ax = self._vna_marker_artists[ax_key]["ax"]
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        x_span = max(abs(xmax - xmin), 1e-9)
        y_span = max(abs(ymax - ymin), 1e-9)

        lo_x, hi_x = (min(xmin, xmax), max(xmin, xmax))
        in_view = np.flatnonzero((self._last_x_vec >= lo_x) & (self._last_x_vec <= hi_x))
        if in_view.size == 0:
            in_view = np.arange(len(self._last_x_vec))

        x_sub = self._last_x_vec[in_view]
        dx = (x_sub - float(xdata)) / x_span
        dx2 = dx * dx

        best_d2 = float("inf")
        best_tr = visible[0]
        best_idx = int(in_view[0])
        for tr in visible:
            y_sub = self._last_mag_db[tr, in_view]
            dy = (y_sub - float(ydata)) / y_span
            d2 = dx2 + dy * dy
            local_min = int(np.argmin(d2))
            val = float(d2[local_min])
            if val < best_d2:
                best_d2 = val
                best_tr = tr
                best_idx = int(in_view[local_min])

        return best_tr, float(self._last_x_vec[best_idx]), float(self._last_mag_db[best_tr, best_idx])

    @staticmethod
    def _set_smart_callout_offset(ax, ann, x_val: float, y_val: float, pinned: bool = False) -> None:
        """Orienta el bocadillo hacia el interior de la gráfica para que no se corte en los bordes."""
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        x_frac = (x_val - xmin) / max(xmax - xmin, 1e-9)
        y_frac = (y_val - ymin) / max(ymax - ymin, 1e-9)
        dx = -115 if x_frac > 0.70 else 10
        if pinned:
            dy = -34 if y_frac > 0.35 else 16
        else:
            dy = -26 if y_frac > 0.78 else 12
        ann.set_position((dx, dy))

    def _hide_hover_markers(self, redraw: bool = True) -> None:
        changed = False
        for art in self._vna_marker_artists.values():
            for name in ("vline", "hover_pt", "hover_ann"):
                if art[name].get_visible():
                    art[name].set_visible(False)
                    changed = True
        if changed and redraw:
            self.canvas_vna.draw_idle()

    def _on_marker_toggle(self) -> None:
        if not self.var_vna_marker.get():
            self._hide_hover_markers(redraw=False)
            self._clear_vna_marker()
        else:
            self.var_status.set("Marcador VNA activado: apunta con el ratón y haz clic izquierdo para fijar M1.")

    def _clear_vna_marker(self) -> None:
        self._pinned_marker = None
        for art in self._vna_marker_artists.values():
            art["pin_pt"].set_visible(False)
            art["pin_ann"].set_visible(False)
        self.canvas_vna.draw_idle()

    def _render_pinned_marker(self) -> None:
        if self._pinned_marker is None or self._last_x_vec is None or self._last_mag_db is None:
            return
        ax_key = self._pinned_marker["ax_key"]
        tr_idx = int(self._pinned_marker["trace_idx"])
        x_target = float(self._pinned_marker["x_val"])

        for key, art in self._vna_marker_artists.items():
            if key != ax_key:
                art["pin_pt"].set_visible(False)
                art["pin_ann"].set_visible(False)

        art = self._vna_marker_artists[ax_key]
        if tr_idx not in self.vna_lines or not self.vna_lines[tr_idx].get_visible():
            art["pin_pt"].set_visible(False)
            art["pin_ann"].set_visible(False)
            return

        idx = int(np.argmin(np.abs(self._last_x_vec - x_target)))
        x_snap = float(self._last_x_vec[idx])
        y_snap = float(self._last_mag_db[tr_idx, idx])
        sp_name = SPARAM_LIST[tr_idx]

        art["pin_pt"].set_data([x_snap], [y_snap])
        art["pin_pt"].set_visible(True)
        art["pin_ann"].xy = (x_snap, y_snap)
        art["pin_ann"].set_text(f"M1 · {sp_name}\n{self._format_vna_x(x_snap)} | {y_snap:.1f} dB")
        self._set_smart_callout_offset(art["ax"], art["pin_ann"], x_snap, y_snap, pinned=True)
        art["pin_ann"].set_visible(True)

    def _on_vna_mouse_move(self, event) -> None:
        if not self.var_vna_marker.get():
            return
        if self.vna_toolbar is not None and self.vna_toolbar.mode:
            self._hide_hover_markers(redraw=True)
            return
        if event.inaxes not in (self.ax_dl, self.ax_ul) or event.xdata is None or event.ydata is None:
            self._hide_hover_markers(redraw=True)
            return

        ax_key = "dl" if event.inaxes == self.ax_dl else "ul"
        other_key = "ul" if ax_key == "dl" else "dl"
        for name in ("vline", "hover_pt", "hover_ann"):
            self._vna_marker_artists[other_key][name].set_visible(False)

        hit = self._find_nearest_vna_point(ax_key, float(event.xdata), float(event.ydata))
        if hit is None:
            self._hide_hover_markers(redraw=True)
            return

        tr_idx, x_snap, y_snap = hit
        sp_name = SPARAM_LIST[tr_idx]
        art = self._vna_marker_artists[ax_key]
        art["vline"].set_xdata([x_snap, x_snap])
        art["vline"].set_visible(True)
        art["hover_pt"].set_data([x_snap], [y_snap])
        art["hover_pt"].set_visible(True)
        art["hover_ann"].xy = (x_snap, y_snap)
        art["hover_ann"].set_text(f"{sp_name}: {self._format_vna_x(x_snap)} | {y_snap:.1f} dB")
        self._set_smart_callout_offset(art["ax"], art["hover_ann"], x_snap, y_snap, pinned=False)
        art["hover_ann"].set_visible(True)
        self.canvas_vna.draw_idle()

    def _on_vna_mouse_click(self, event) -> None:
        if not self.var_vna_marker.get():
            return
        if self.vna_toolbar is not None and self.vna_toolbar.mode:
            return
        if event.inaxes not in (self.ax_dl, self.ax_ul) or event.xdata is None or event.ydata is None:
            return

        if event.button == 3:
            self._clear_vna_marker()
            self.var_status.set("Marcador M1 eliminado.")
            return
        if event.button != 1:
            return

        ax_key = "dl" if event.inaxes == self.ax_dl else "ul"
        hit = self._find_nearest_vna_point(ax_key, float(event.xdata), float(event.ydata))
        if hit is None:
            return

        tr_idx, x_snap, y_snap = hit
        self._pinned_marker = {"ax_key": ax_key, "trace_idx": tr_idx, "x_val": x_snap}
        self._render_pinned_marker()
        self.canvas_vna.draw_idle()
        self.var_status.set(
            f"Marcador M1 fijado en {SPARAM_LIST[tr_idx]}: {self._format_vna_x(x_snap)} | {y_snap:.1f} dB"
        )

    def _on_vna_axes_leave(self, _event) -> None:
        self._hide_hover_markers(redraw=True)

    def _on_vna_scroll_zoom(self, event) -> None:
        """Zoom suave con la rueda del ratón sobre las gráficas de Downlink o Uplink."""
        if event.inaxes not in (self.ax_dl, self.ax_ul):
            return
        if event.xdata is None or event.ydata is None:
            return

        ax = event.inaxes
        scale = 0.82 if event.button == "up" else 1.22

        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()
        xdata, ydata = float(event.xdata), float(event.ydata)

        new_xmin = xdata - (xdata - cur_xlim[0]) * scale
        new_xmax = xdata + (cur_xlim[1] - xdata) * scale
        new_ymin = ydata - (ydata - cur_ylim[0]) * scale
        new_ymax = ydata + (cur_ylim[1] - ydata) * scale

        if new_xmax > new_xmin and new_ymax > new_ymin:
            self.var_auto_y.set(False)
            ax.set_xlim(new_xmin, new_xmax)
            ax.set_ylim(new_ymin, new_ymax)
            self._sync_axis_vars_from_plots(source_ax=ax)
            self.canvas_vna.draw_idle()

    def _sync_axis_vars_from_plots(self, source_ax=None) -> None:
        """Sincroniza las casillas X/Y del panel lateral tras un zoom o pan interactivo."""
        ax = source_ax if source_ax is not None else self.ax_dl
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        self._updating_axis_vars = True
        try:
            self.var_xmin.set(f"{xmin:.2f}")
            self.var_xmax.set(f"{xmax:.2f}")
            self.var_ymin.set(f"{ymin:.1f}")
            self.var_ymax.set(f"{ymax:.1f}")
            self.domain_x_limits[self._current_domain] = [float(xmin), float(xmax)]
        finally:
            self._updating_axis_vars = False

    def _switch_to_demo(self) -> None:
        self.worker.start(demo_mode=True)
        self.btn_pause.configure(text="Pausar")
        self.var_mode_badge.set("DEMO")
        self.lbl_badge.configure(style="BadgeDemo.TLabel")
        self._set_status("Modo DEMO activo (señales sintéticas acopladas al mapa RIS).")

    def _switch_to_vna(self) -> None:
        if not has_vna_driver():
            messagebox.showinfo(
                "Driver VNA no encontrado",
                "El paquete 'mcg_lab_vna_control' no está instalado en este entorno.\n\n"
                "En el ordenador del laboratorio con el VNA Keysight conectado, "
                "abre esta misma aplicación con el entorno que tenga instalado el driver "
                "y pulsa 'Conectar VNA'. Mientras tanto puedes usar el Modo Demo.",
            )
            return
        self.worker.start(demo_mode=False, vna_resource=self._vna_resource)
        self.btn_pause.configure(text="Pausar")
        self.var_mode_badge.set("VNA")
        self.lbl_badge.configure(style="BadgeLive.TLabel")

    def _toggle_pause(self) -> None:
        new_paused = not self.worker.is_paused()
        self.worker.set_paused(new_paused)
        self.btn_pause.configure(text="Reanudar" if new_paused else "Pausar")
        if new_paused:
            self.lbl_badge.configure(style="BadgePaused.TLabel")
        else:
            self.lbl_badge.configure(style="BadgeDemo.TLabel" if self.worker.demo_mode else "BadgeLive.TLabel")

    def _on_domain_changed(self) -> None:
        self.domain_x_limits[self._current_domain] = [
            self._parse_float(self.var_xmin, 0.0),
            self._parse_float(self.var_xmax, 30.0),
        ]
        new_dom = self._dom_label_to_key.get(self.var_domain.get(), "freq_ghz")
        self._current_domain = new_dom

        if new_dom == "freq_ghz":
            xlabel = "Frecuencia [GHz]"
        elif new_dom == "td_ns":
            xlabel = "Tiempo de Propagación [ns] (IFFT)"
        else:
            xlabel = "Distancia de Propagación [m] (IFFT)"

        self.ax_dl.set_xlabel(xlabel, color=FG_PRIMARY, fontsize=8.5)
        self.ax_ul.set_xlabel(xlabel, color=FG_PRIMARY, fontsize=8.5)

        full_min, full_max = get_full_x_range(self._last_freqs_ghz, new_dom)
        saved_min, saved_max = self.domain_x_limits.get(new_dom, [full_min, full_max])
        saved_min = max(0.0, min(saved_min, full_max))
        saved_max = max(saved_min + 0.1, min(saved_max, full_max))

        self._updating_axis_vars = True
        self.var_xmin.set(f"{saved_min:.2f}")
        self.var_xmax.set(f"{saved_max:.2f}")
        self._updating_axis_vars = False

        self._apply_x_limits()
        self._clear_vna_marker()
        self._refresh_vna_plots()
        if self._last_mag_db is not None:
            self.autoscale_y()

    def _reset_x_limits(self) -> None:
        lo, hi = get_full_x_range(self._last_freqs_ghz, self._current_domain)
        self._updating_axis_vars = True
        self.var_xmin.set(f"{lo:.2f}")
        self.var_xmax.set(f"{hi:.2f}")
        self._updating_axis_vars = False
        self._apply_x_limits()

    def _apply_x_limits(self) -> None:
        if self._updating_axis_vars:
            return
        xmin = self._parse_float(self.var_xmin, 0.0)
        xmax = self._parse_float(self.var_xmax, 30.0)
        if xmin < xmax:
            self.domain_x_limits[self._current_domain] = [xmin, xmax]
            self.ax_dl.set_xlim(xmin, xmax)
            self.ax_ul.set_xlim(xmin, xmax)
            self.canvas_vna.draw_idle()

    def _apply_y_limits(self) -> None:
        if self._updating_axis_vars:
            return
        ymin = self._parse_float(self.var_ymin, -85.0)
        ymax = self._parse_float(self.var_ymax, -25.0)
        if ymin < ymax:
            self.var_auto_y.set(False)
            self.ax_dl.set_ylim(ymin, ymax)
            self.ax_ul.set_ylim(ymin, ymax)
            self.canvas_vna.draw_idle()

    def _update_trace_visibility(self) -> None:
        show_u1 = self.var_show_ue1.get()
        show_u2 = self.var_show_ue2.get()
        self.vna_lines[0].set_visible(show_u1)
        self.vna_lines[1].set_visible(show_u2)
        self.vna_lines[3].set_visible(show_u1)
        self.vna_lines[4].set_visible(show_u2)
        self.canvas_vna.draw_idle()

    def autoscale_y(self) -> None:
        if self._last_x_vec is None or self._last_mag_db is None:
            return
        xmin = self._parse_float(self.var_xmin, float(self._last_x_vec[0]))
        xmax = self._parse_float(self.var_xmax, float(self._last_x_vec[-1]))
        mask = (self._last_x_vec >= xmin) & (self._last_x_vec <= xmax)
        if not np.any(mask):
            mask = np.ones_like(self._last_x_vec, dtype=bool)

        visible_idx = [i for i, ln in self.vna_lines.items() if ln.get_visible()]
        if not visible_idx:
            return
        data = self._last_mag_db[visible_idx][:, mask]
        lo = float(np.floor(np.min(data) - 4.0))
        hi = float(np.ceil(np.max(data) + 4.0))
        if hi <= lo:
            hi = lo + 10.0

        self._updating_axis_vars = True
        self.var_ymin.set(f"{lo:.1f}")
        self.var_ymax.set(f"{hi:.1f}")
        self._updating_axis_vars = False
        self.ax_dl.set_ylim(lo, hi)
        self.ax_ul.set_ylim(lo, hi)
        self.canvas_vna.draw_idle()

    def _refresh_vna_plots(self) -> None:
        if self._last_freqs_ghz is None or self._last_sparams is None:
            return
        win_key = self._win_label_to_key.get(self.var_window.get(), "hann")
        x_vec, mag_db = transform_sparams(
            self._last_freqs_ghz,
            self._last_sparams,
            domain=self._current_domain,
            window_name=win_key,
        )
        self._last_x_vec = x_vec
        self._last_mag_db = mag_db
        for i, ln in self.vna_lines.items():
            ln.set_data(x_vec, mag_db[i, :])

        self._render_pinned_marker()

        if self.var_auto_y.get():
            self.autoscale_y()
        else:
            self.canvas_vna.draw_idle()

    def _generate_headless_vna_frame(self) -> None:
        self.worker.start(demo_mode=True)
        import time

        deadline = time.time() + 1.5
        while time.time() < deadline:
            frame, _, _, _ = self.worker.poll_latest()
            if frame is not None:
                self._last_freqs_ghz = frame["freqs_ghz"]
                self._last_sparams = frame["sparams"]
                self._refresh_vna_plots()
                self.autoscale_y()
                self.var_vna_stamp.set(f"Self-test | {frame['timestamp']}")
                break
            time.sleep(0.03)
        self.worker.stop()

    def _schedule_poll(self) -> None:
        if self._closing:
            return
        self._after_id = self.after(65, self._poll_vna)

    def _start_laya_async_load(self) -> None:
        """Carga Laya-RIS en un hilo en segundo plano sin congelar la interfaz Tkinter."""
        with self._laya_state_lock:
            self._laya_pending_apply = True
            if self._laya_loading:
                return
            self._laya_loading = True
            self._laya_load_done = False
            self._laya_load_error = ""

        self.var_status.set("Cargando Laya-RIS en segundo plano (solo la primera vez)...")
        self.var_alg_note.set("Cargando Laya-RIS en segundo plano... La interfaz sigue activa.")

        def _loader() -> None:
            err = ""
            try:
                self.engine.preload_laya()
            except Exception as exc:
                err = str(exc)
            with self._laya_state_lock:
                self._laya_loading = False
                self._laya_load_done = True
                self._laya_load_error = err

        threading.Thread(target=_loader, name="LayaRISLoader", daemon=True).start()

    def _check_laya_loader(self) -> None:
        """Actualiza el estado de carga asíncrona de Laya-RIS desde el hilo principal."""
        with self._laya_state_lock:
            loading = self._laya_loading
            done = self._laya_load_done
            err = self._laya_load_error
            pending = self._laya_pending_apply
            if done:
                self._laya_load_done = False
                self._laya_pending_apply = False

        if loading:
            self._laya_anim_tick = (self._laya_anim_tick + 1) % 12
            dots = "." * ((self._laya_anim_tick // 3) + 1)
            self.var_status.set(f"Cargando Laya-RIS en segundo plano (solo la primera vez){dots}")
            return

        if done:
            if err:
                self.var_status.set(f"Error al cargar Laya-RIS: {err}")
                self.var_alg_note.set(f"Error al cargar Laya-RIS: {err}")
            elif pending and self._current_alg_key() == "laya_ris":
                self.apply_ris_configuration(algorithm="laya_ris")
            else:
                self.var_status.set("Laya-RIS cargado y listo.")

    def _poll_vna(self) -> None:
        if self._closing:
            return
        self._check_laya_loader()
        frame, _status_msg, err_msg, mode_label = self.worker.poll_latest()
        if mode_label and not self.worker.is_paused():
            self.var_mode_badge.set(mode_label)
            if mode_label == "DEMO":
                self.lbl_badge.configure(style="BadgeDemo.TLabel")
            elif mode_label == "KEYSIGHT VNA":
                self.lbl_badge.configure(style="BadgeLive.TLabel")
            else:
                self.lbl_badge.configure(style="BadgePaused.TLabel")

        if err_msg and err_msg != self._last_error_shown:
            self._last_error_shown = err_msg
            self._set_status(f"Error VNA: {err_msg}")
            if not self._headless:
                messagebox.showerror("Error de conexión con el VNA", err_msg)

        if frame is not None:
            self._last_freqs_ghz = frame["freqs_ghz"]
            self._last_sparams = frame["sparams"]
            self._refresh_vna_plots()
            src = "DEMO" if frame.get("demo") else "VNA"
            self.var_vna_stamp.set(f"{src} | 4 trazas | {frame['timestamp']}")

        self._schedule_poll()

    def save_diagnostic_snapshots(self, out_dir: Path) -> List[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = [
            out_dir / "heatmap_preview.png",
            out_dir / "ris_mask_preview.png",
            out_dir / "vna_signals_preview.png",
        ]
        self.fig_hm.savefig(paths[0], facecolor=BG_CARD, dpi=110)
        self.fig_ris.savefig(paths[1], facecolor=BG_CARD, dpi=110)
        self.fig_vna.savefig(paths[2], facecolor=BG_CARD, dpi=110)
        return paths

    def on_close(self) -> None:
        self._closing = True
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
        self.worker.stop()
        self.destroy()
