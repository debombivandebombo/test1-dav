"""Dark RF laboratory theme helpers for Tkinter (ttk) and Matplotlib."""

import tkinter as tk
from tkinter import ttk

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
BG_ROOT = "#0B1120"
BG_PANEL = "#111827"
BG_CARD = "#1E293B"
BG_PLOT = "#0F172A"
BORDER = "#334155"

FG_PRIMARY = "#F8FAFC"
FG_MUTED = "#94A3B8"
FG_TICK = "#CBD5E1"

ACCENT_CYAN = "#38BDF8"
ACCENT_EMERALD = "#10B981"
ACCENT_VIOLET = "#C084FC"
ACCENT_AMBER = "#F59E0B"
ACCENT_ROSE = "#FB7185"

UE1_COLOR = "#10B981"
UE2_COLOR = "#C084FC"
TX_COLOR = "#22D3EE"
AUX_COLOR = "#F59E0B"

DL_COLORS = ("#10B981", "#C084FC", "#F59E0B")
UL_COLORS = ("#34D399", "#E879F9", "#FBBF24")

FONT_FAMILY = "Segoe UI"
FONT_MONO = "Consolas"


def apply_dark_ttk_theme(root: tk.Misc) -> ttk.Style:
    """Apply the dark RF laboratory theme to a Tk root or container widget."""
    style = ttk.Style(root)
    style.theme_use("clam")

    try:
        root.configure(bg=BG_ROOT)
    except tk.TclError:
        pass

    # Base defaults
    style.configure(
        ".",
        background=BG_ROOT,
        foreground=FG_PRIMARY,
        fieldbackground=BG_CARD,
        bordercolor=BORDER,
        darkcolor=BG_ROOT,
        lightcolor=BG_CARD,
        troughcolor=BG_PLOT,
        selectbackground=ACCENT_CYAN,
        selectforeground=BG_ROOT,
        insertcolor=FG_PRIMARY,
        font=(FONT_FAMILY, 9),
    )

    # Combobox popdown listbox options on Tk/Windows
    try:
        root.option_add("*TCombobox*Listbox.background", BG_CARD)
        root.option_add("*TCombobox*Listbox.foreground", FG_PRIMARY)
        root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_CYAN)
        root.option_add("*TCombobox*Listbox.selectForeground", BG_ROOT)
        root.option_add("*TCombobox*Listbox.font", (FONT_FAMILY, 9))
    except tk.TclError:
        pass

    # Frames
    style.configure("TFrame", background=BG_ROOT)
    style.configure("Panel.TFrame", background=BG_PANEL)
    style.configure("Card.TFrame", background=BG_CARD, relief="flat")

    # LabelFrames
    style.configure(
        "TLabelframe",
        background=BG_PANEL,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
        relief="solid",
        borderwidth=1,
        padding=(8, 6),
    )
    style.configure(
        "TLabelframe.Label",
        background=BG_PANEL,
        foreground=ACCENT_CYAN,
        font=(FONT_FAMILY, 9, "bold"),
    )

    # Labels
    style.configure(
        "TLabel",
        background=BG_PANEL,
        foreground=FG_PRIMARY,
        font=(FONT_FAMILY, 9),
    )
    style.configure(
        "Title.TLabel",
        background=BG_PANEL,
        foreground=FG_PRIMARY,
        font=(FONT_FAMILY, 13, "bold"),
    )
    style.configure(
        "Subtitle.TLabel",
        background=BG_PANEL,
        foreground=FG_MUTED,
        font=(FONT_FAMILY, 9),
    )
    style.configure(
        "Muted.TLabel",
        background=BG_PANEL,
        foreground=FG_MUTED,
        font=(FONT_FAMILY, 9),
    )
    style.configure(
        "Metric.TLabel",
        background=BG_PANEL,
        foreground=ACCENT_CYAN,
        font=(FONT_MONO, 9, "bold"),
    )

    # Status badges
    style.configure(
        "BadgeDemo.TLabel",
        background="#3B2F0B",
        foreground=ACCENT_AMBER,
        font=(FONT_FAMILY, 9, "bold"),
        padding=(8, 3),
        borderwidth=1,
        relief="solid",
        bordercolor=ACCENT_AMBER,
    )
    style.configure(
        "BadgeLive.TLabel",
        background="#063729",
        foreground=ACCENT_EMERALD,
        font=(FONT_FAMILY, 9, "bold"),
        padding=(8, 3),
        borderwidth=1,
        relief="solid",
        bordercolor=ACCENT_EMERALD,
    )
    style.configure(
        "BadgePaused.TLabel",
        background="#3B1220",
        foreground=ACCENT_ROSE,
        font=(FONT_FAMILY, 9, "bold"),
        padding=(8, 3),
        borderwidth=1,
        relief="solid",
        bordercolor=ACCENT_ROSE,
    )

    # Buttons
    style.configure(
        "TButton",
        background=BG_CARD,
        foreground=FG_PRIMARY,
        bordercolor=BORDER,
        lightcolor=BG_CARD,
        darkcolor=BG_PANEL,
        focuscolor=ACCENT_CYAN,
        padding=(10, 5),
        font=(FONT_FAMILY, 9, "bold"),
        relief="flat",
    )
    style.map(
        "TButton",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", "#0F172A"),
            ("active", "#283548"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("pressed", FG_PRIMARY),
            ("active", FG_PRIMARY),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("active", ACCENT_CYAN),
            ("pressed", ACCENT_CYAN),
        ],
    )

    style.configure(
        "Primary.TButton",
        background="#0284C7",
        foreground=FG_PRIMARY,
        bordercolor=ACCENT_CYAN,
        lightcolor=ACCENT_CYAN,
        darkcolor="#0369A1",
        padding=(10, 5),
        font=(FONT_FAMILY, 9, "bold"),
        relief="flat",
    )
    style.map(
        "Primary.TButton",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", "#0369A1"),
            ("active", "#0EA5E9"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("pressed", FG_PRIMARY),
            ("active", FG_PRIMARY),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("active", "#7DD3FC"),
            ("pressed", ACCENT_CYAN),
        ],
    )

    style.configure(
        "Secondary.TButton",
        background=BG_CARD,
        foreground=FG_TICK,
        bordercolor=BORDER,
        lightcolor=BG_CARD,
        darkcolor=BG_PANEL,
        padding=(10, 5),
        font=(FONT_FAMILY, 9),
        relief="flat",
    )
    style.map(
        "Secondary.TButton",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", BG_PLOT),
            ("active", "#293548"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("pressed", FG_PRIMARY),
            ("active", FG_PRIMARY),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("active", FG_MUTED),
        ],
    )

    style.configure(
        "Danger.TButton",
        background="#9F1239",
        foreground=FG_PRIMARY,
        bordercolor=ACCENT_ROSE,
        lightcolor=ACCENT_ROSE,
        darkcolor="#881337",
        padding=(10, 5),
        font=(FONT_FAMILY, 9, "bold"),
        relief="flat",
    )
    style.map(
        "Danger.TButton",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", "#881337"),
            ("active", "#BE123C"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("pressed", FG_PRIMARY),
            ("active", FG_PRIMARY),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("active", "#FDA4AF"),
        ],
    )

    style.configure(
        "Success.TButton",
        background="#047857",
        foreground=FG_PRIMARY,
        bordercolor=ACCENT_EMERALD,
        lightcolor=ACCENT_EMERALD,
        darkcolor="#065F46",
        padding=(10, 5),
        font=(FONT_FAMILY, 9, "bold"),
        relief="flat",
    )
    style.map(
        "Success.TButton",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", "#065F46"),
            ("active", "#059669"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("pressed", FG_PRIMARY),
            ("active", FG_PRIMARY),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("active", "#6EE7B7"),
        ],
    )

    # Combobox
    style.configure(
        "TCombobox",
        fieldbackground=BG_CARD,
        background=BG_PANEL,
        foreground=FG_PRIMARY,
        arrowcolor=FG_TICK,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BG_PLOT,
        selectbackground=BG_CARD,
        selectforeground=FG_PRIMARY,
        padding=(6, 4),
    )
    style.map(
        "TCombobox",
        fieldbackground=[
            ("disabled", BG_PANEL),
            ("readonly", "active", "#283548"),
            ("readonly", BG_CARD),
            ("active", "#283548"),
        ],
        background=[
            ("disabled", BG_PANEL),
            ("pressed", BG_PLOT),
            ("active", "#283548"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("readonly", FG_PRIMARY),
            ("active", FG_PRIMARY),
        ],
        arrowcolor=[
            ("disabled", "#64748B"),
            ("active", ACCENT_CYAN),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("focus", ACCENT_CYAN),
            ("active", ACCENT_CYAN),
        ],
        selectbackground=[
            ("readonly", BG_CARD),
            ("disabled", BG_PANEL),
        ],
        selectforeground=[
            ("readonly", FG_PRIMARY),
            ("disabled", "#64748B"),
        ],
    )

    # Spinbox
    style.configure(
        "TSpinbox",
        fieldbackground=BG_CARD,
        background=BG_PANEL,
        foreground=FG_PRIMARY,
        arrowcolor=FG_TICK,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BG_PLOT,
        insertcolor=FG_PRIMARY,
        padding=(6, 4),
    )
    style.map(
        "TSpinbox",
        fieldbackground=[
            ("disabled", BG_PANEL),
            ("readonly", BG_CARD),
            ("active", "#283548"),
        ],
        background=[
            ("disabled", BG_PANEL),
            ("pressed", BG_PLOT),
            ("active", "#283548"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("readonly", FG_PRIMARY),
        ],
        arrowcolor=[
            ("disabled", "#64748B"),
            ("active", ACCENT_CYAN),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("focus", ACCENT_CYAN),
            ("active", ACCENT_CYAN),
        ],
    )

    # Entry
    style.configure(
        "TEntry",
        fieldbackground=BG_CARD,
        background=BG_CARD,
        foreground=FG_PRIMARY,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BG_PLOT,
        insertcolor=FG_PRIMARY,
        padding=(6, 4),
    )
    style.map(
        "TEntry",
        fieldbackground=[
            ("disabled", BG_PANEL),
            ("readonly", BG_PLOT),
            ("active", "#243044"),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("readonly", FG_TICK),
        ],
        bordercolor=[
            ("disabled", "#1E293B"),
            ("focus", ACCENT_CYAN),
            ("active", FG_MUTED),
        ],
    )

    # Checkbutton
    style.configure(
        "TCheckbutton",
        background=BG_PANEL,
        foreground=FG_PRIMARY,
        indicatorbackground=BG_CARD,
        indicatorcolor=BG_CARD,
        bordercolor=BORDER,
        focuscolor=ACCENT_CYAN,
        font=(FONT_FAMILY, 9),
        padding=(2, 2),
    )
    style.map(
        "TCheckbutton",
        background=[
            ("active", BG_PANEL),
            ("disabled", BG_PANEL),
            ("selected", BG_PANEL),
        ],
        foreground=[
            ("disabled", "#64748B"),
            ("active", FG_PRIMARY),
            ("selected", FG_PRIMARY),
        ],
        indicatorbackground=[
            ("disabled", BG_PLOT),
            ("selected", "active", "#0EA5E9"),
            ("selected", ACCENT_CYAN),
            ("active", "#283548"),
        ],
        indicatorcolor=[
            ("disabled", BG_PLOT),
            ("selected", ACCENT_CYAN),
            ("active", "#283548"),
        ],
    )

    # Scales
    style.configure(
        "TScale",
        background=BG_PANEL,
        troughcolor=BG_PLOT,
        bordercolor=BORDER,
        sliderlength=16,
    )
    style.configure(
        "Horizontal.TScale",
        background=BG_PANEL,
        troughcolor=BG_PLOT,
        bordercolor=BORDER,
        lightcolor=ACCENT_CYAN,
        darkcolor=BG_PLOT,
        sliderlength=16,
    )
    style.map(
        "TScale",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", "#0284C7"),
            ("active", ACCENT_CYAN),
        ],
        troughcolor=[
            ("disabled", BG_ROOT),
        ],
    )
    style.map(
        "Horizontal.TScale",
        background=[
            ("disabled", BG_PANEL),
            ("pressed", "#0284C7"),
            ("active", ACCENT_CYAN),
        ],
        troughcolor=[
            ("disabled", BG_ROOT),
        ],
    )

    # PanedWindow & Separator
    style.configure(
        "TPanedwindow",
        background=BG_ROOT,
        sashrelief="flat",
        sashwidth=5,
    )
    style.configure(
        "TSeparator",
        background=BORDER,
    )

    return style


def style_dark_axes(
    ax,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    grid_alpha: float = 0.25,
) -> None:
    """Apply consistent dark RF laboratory styling to a Matplotlib Axes."""
    ax.set_facecolor(BG_PLOT)

    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.9)

    ax.tick_params(axis="both", colors=FG_TICK, labelsize=8.5)
    ax.xaxis.label.set_color(FG_PRIMARY)
    ax.yaxis.label.set_color(FG_PRIMARY)
    ax.grid(True, color=BORDER, linestyle=":", linewidth=0.8, alpha=grid_alpha)

    if title:
        ax.set_title(
            title,
            color=FG_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
    if xlabel:
        ax.set_xlabel(xlabel, color=FG_PRIMARY, fontsize=9, labelpad=5)
    if ylabel:
        ax.set_ylabel(ylabel, color=FG_PRIMARY, fontsize=9, labelpad=5)


def style_dark_legend(legend) -> None:
    """Style a Matplotlib Legend for the dark RF laboratory theme."""
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor(BG_PLOT)
    frame.set_edgecolor(BORDER)
    frame.set_alpha(0.92)
    for text in legend.get_texts():
        text.set_color(FG_PRIMARY)
