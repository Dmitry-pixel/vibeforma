"""Settings dialog (tkinter Toplevel) — lives on the HUD main thread.

Localized through i18n (en/ru shipped). A sidebar of nine sections
(Recording / Hotkeys / Model & language / Dictionary / Snippets / History /
Statistics / Appearance / System) keeps the window compact no matter how many
settings land. The model tab switches models through a progress dialog (download ->
load -> remove old on request). Dictionary, snippets and history are local:
no cloud, no account.
"""
import contextlib
import ctypes
import gc
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import dictionary
import dictlearn
import engine_catalog
import history
import i18n
import model_catalog
import model_folders
import model_store
import onboarding
import snippets
import snippets_ui
import stats_ui
import system_recording
import update_control
import window_layout
import winfx
from config import (
    DEFAULT_MODEL,
    DEFAULTS,
    INSTALL_DIR,
    LANG_NAMES,
    LANGS,
    MAX_APP_PROFILES,
    MODEL_GB,
    MODELS,
    MODELS_DIR,
    VERSION,
    normalize_app_profiles,
)

from vibeforma import (
    STATE_LOADING,
    STATE_PROCESSING,
    STATE_RECORDING,
    STATE_UPDATING,
    api_engines,
    connect,
)

BG = "#16181D"
FG = "#D5D9E0"
DIM = "#9AA3B0"
FIELD_BG = "#22262E"
SIDE_BG = "#121419"
LINE = "#242830"
ACCENT = "#2E86DE"
ACCENT_DARK = "#1B2532"
# The active model sits in a pill in the middle of the header: one big line
# for the engine and its model, one small line for the device and language.
HEADER_MODEL_FONT = ("Segoe UI", 13, "bold")
HEADER_FACT_FONT = ("Segoe UI", 9)
PILL_BG = ACCENT_DARK
PILL_FG = "#FFFFFF"
PILL_FACT_FG = "#9CC4F0"


def engines_note(port, ids, label):
    """The recognition note for the settings tab, without Tk.

    The local API has one address (card-458); ``ids`` names the engines that
    can answer now and ``label`` maps an engine id to its human name.
    """
    names = "; ".join(label(engine_id) for engine_id in ids)
    if not names:
        return api_engines.api_base_url(port)
    return names + " - " + api_engines.api_base_url(port)


def history_row(record):
    """Table cells for one saved dictation: when, chars, app, one-line text."""
    text = str(record.get("text") or "")
    stamp = time.strftime("%Y-%m-%d %H:%M",
                          time.localtime(float(record.get("ts") or 0)))
    return (stamp, int(record.get("chars") or len(text)),
            str(record.get("app") or ""), text.replace("\n", " "))


def history_matches(record, query):
    """True when the phrase is in the text or in the application name."""
    return history.history_filters(record, query=query)

_k32 = ctypes.WinDLL("kernel32")


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,
                                         ctypes.POINTER(_PMC), ctypes.c_ulong]


def process_ram_mb():
    """Private memory of the service process (model included), MB."""
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    if _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(),
                                    ctypes.byref(pmc), pmc.cb):
        return int(pmc.PagefileUsage / (1024 * 1024))
    return 0


def phase_text(tr, p):
    """Localized model-switch phase for the inline status label."""
    ph = p.get("phase")
    if ph == "download":
        name = p.get("name", "")
        if model_folders.folder_of(name) is not None:
            # A local folder is validated and loaded, never downloaded.
            return tr("dlg.phase_folder", name=name)
        return tr("dlg.phase_download", name=name, gb=MODEL_GB.get(name, "?"))
    if ph == "load":
        return tr("dlg.phase_load", name=p.get("name", ""))
    if ph == "remove":
        return tr("dlg.phase_remove", name=p.get("name", ""))
    if ph == "done":
        text = tr("dlg.phase_done", name=p.get("name", ""))
        if p.get("cache_note"):
            text += "\n" + tr("dlg.cache_note", name=p["cache_note"])
        if p.get("local_note"):
            text += "\n" + tr("dlg.local_note", name=p["local_note"])
        return text
    if ph == "busy":
        return tr("dlg.phase_busy")
    if ph == "error":
        return tr("dlg.phase_error", detail=p.get("detail", ""))
    return "…"


def cuda_available():
    """Whether this machine's torch can run CUDA; an absent torch is no (card-407).

    The venv may hold a cpu build or no torch at all, so the probe never
    raises: the header states what runs, not what the config asked for.
    """
    with contextlib.suppress(Exception):
        import torch
        return bool(torch.cuda.is_available())
    return False


def whisper_cuda_devices():
    """How many CUDA devices CTranslate2 sees -- the runtime Whisper uses.

    Whisper does not run on torch: faster-whisper loads its model through
    CTranslate2, whose CUDA support is independent of the torch build. The
    header must ask that runtime, not torch, what Whisper will use.
    """
    with contextlib.suppress(Exception):
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    return 0


# CTranslate2's CPU kernels cover these; float16 and bfloat16 are GPU-only,
# so a CPU line never claims one of them.
CPU_COMPUTE_TYPES = frozenset({"float32", "int8", "int16", "int8_float32"})


def engine_accel_label(cfg, torch_cuda=None, cuda_devices=None):
    """The device the active engine really uses, in the header's words.

    GigaAM runs on the torch build the installer ships (a CPU build today);
    Whisper runs on CTranslate2, which may see CUDA even when torch cannot.
    A config that asks for cuda where the runtime has no device is printed
    as the CPU it will use, never as the wish (card-426).
    """
    cfg = cfg or {}
    engine = str(cfg.get("engine") or "").strip().lower()
    if engine == engine_catalog.GIGAAM:
        if torch_cuda is None:
            torch_cuda = cuda_available()
        return "CUDA" if torch_cuda else "CPU"
    if cuda_devices is None:
        cuda_devices = whisper_cuda_devices()
    wanted = str(cfg.get("device") or "").strip().lower()
    kind = str(cfg.get("compute_type") or "").strip()
    if wanted == "cuda" and cuda_devices > 0:
        return f"CUDA {kind}" if kind else "CUDA"
    if kind in CPU_COMPUTE_TYPES:
        return f"CPU {kind}"
    return "CPU"


GIGAAM_HEADER_NAMES = {
    "v4_rnnt": "GigaAM 4 \u00b7 RNNT",
    "v4_ctc": "GigaAM 4 \u00b7 CTC",
    # The third checkpoint (card-431): the header names it, never "GigaAM 4".
    "multilingual_v2_rnnt": "GigaAM Multilingual-v2 \u00b7 RNNT",
}
WHISPER_HEADER_NAMES = {
    "large-v3-turbo": "Whisper \u00b7 Large 3 Turbo",
    "large-v3": "Whisper \u00b7 Large 3",
    "medium": "Whisper \u00b7 Medium",
    "small": "Whisper \u00b7 Small",
}


def header_model_name(cfg):
    """The active model in human words for the header (card-414).

    GigaAM names its checkpoint, Whisper its catalog entry; a local folder or
    a repo id shows its own last segment, since the catalog has no blurb for
    it. An unknown engine takes the Whisper branch, exactly as
    ``engine_catalog`` falls back to Whisper for every id it does not know.
    """
    cfg = cfg or {}
    engine = str(cfg.get("engine") or "").strip().lower()
    if engine == engine_catalog.GIGAAM:
        name = str(cfg.get("gigaam_model") or "").strip()
        return GIGAAM_HEADER_NAMES.get(name, "GigaAM 4")
    name = str(cfg.get("model") or "").strip() or DEFAULT_MODEL
    if name in WHISPER_HEADER_NAMES:
        return WHISPER_HEADER_NAMES[name]
    return name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or name


def model_on_disk(name, engine=None):
    """Whether the engine's files for this model are on disk already (card-407).

    A folder value is on disk when ``model_folders.folder_problem`` finds
    nothing wrong; a catalog name when VibeForma's own copy under
    ``MODELS_DIR`` is there; a GigaAM checkpoint when its weights sit in the
    shared ``MODELS_DIR/gigaam``. The row asks the disk, never the network.
    """
    value = str(name or "").strip()
    if not value:
        return False
    if engine == engine_catalog.GIGAAM:
        try:
            import asr_gigaam
            return asr_gigaam.weights_ready(value)
        except Exception:  # noqa: BLE001 - no package, no weights
            return False
    folder = model_folders.folder_of(value)
    if folder is None:
        folder = os.path.join(MODELS_DIR, value)
    return model_folders.folder_problem(folder) is None


def model_state_key(name, engine=None):
    """The state key of one model row: on disk, or still to be downloaded."""
    return ("model.state_on_disk" if model_on_disk(name, engine)
            else "model.state_download")


# The causes the window can name on its own. A download that never finished
# keeps the wording card-408 already ships; any other reason is journal text.
SWITCH_REASON_KEYS = ("notify.model_download_failed",
                      "model.whisper_not_installed")


def switch_failed_line(tr, switch):
    """The line a failed model switch leaves in the model block (card-407).

    ``switch`` is the service's ``live["model_switch"]``: the pick, whether it
    loaded and the reason. A reason that is a shipped key is spelled out
    above the line; raw text stays in the journal, where the line points.
    """
    name = str(switch.get("name") or "")
    current = str(switch.get("current") or "")
    text = tr("model.switch_failed", name=name, current=current)
    reason = str(switch.get("reason") or "")
    if reason in SWITCH_REASON_KEYS:
        text = tr(reason, name=name) + "\n" + text
    return text


def retranscription_confidence(segments):
    """A wide pass's confidence: the mean word probability, or None.

    The history record keeps one number instead of the whole segment shape.
    A pass that returned no word readings stores None, so the entry never
    claims a certainty the engine did not give.
    """
    values = []
    for segment in segments or ():
        for word in getattr(segment, "words", None) or ():
            probability = getattr(word, "probability", None)
            if probability is not None:
                values.append(float(probability))
    if not values:
        return None
    return round(sum(values) / len(values), 4)


class Hint:
    """A short localized hint above a widget, shown while the pointer rests.

    A disabled Tk button still receives Enter and Leave, so the reason an
    action is unavailable travels with the action itself. The owner sets
    ``text``; an empty text never draws anything.
    """

    def __init__(self, widget, px):
        self.widget = widget
        self._px = px
        self.text = ""
        self._tip = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _show(self, _event=None):
        if not self.text or self._tip is not None:
            return
        try:
            self._tip = tk.Toplevel(self.widget)
            self._tip.overrideredirect(True)
            self._tip.attributes("-topmost", True)
            tk.Label(self._tip, text=self.text, font=("Segoe UI", 9),
                     fg=FG, bg=FIELD_BG, padx=self._px(6),
                     pady=self._px(3), justify="left",
                     wraplength=self._px(360)).pack()
            x = self.widget.winfo_rootx() + self._px(4)
            y = (self.widget.winfo_rooty()
                 + self.widget.winfo_height() + self._px(4))
            self._tip.geometry(f"+{x}+{y}")
        except tk.TclError:
            self._tip = None

    def _hide(self, _event=None):
        if self._tip is None:
            return
        with contextlib.suppress(tk.TclError):
            self._tip.destroy()
        self._tip = None


class _ScrollPane:
    """A tab body that scrolls instead of clipping when the window is short."""

    def __init__(self, parent, px):
        self.px = px
        self._bar_shown = False
        self.host = tk.Frame(parent, bg=BG)
        self.canvas = tk.Canvas(self.host, bg=BG, highlightthickness=0, bd=0)
        self.bar = ttk.Scrollbar(self.host, orient="vertical",
                                 style="Vibe.Vertical.TScrollbar",
                                 command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self._item = self.canvas.create_window((0, 0), window=self.inner,
                                               anchor="nw")
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner.bind("<Configure>", self._grow)
        self.canvas.bind("<Configure>", self._wide)
        self.host.bind("<Enter>", self._grab_wheel)
        self.host.bind("<Leave>", self._drop_wheel)

    def _grow(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self._sync_bar()

    def _wide(self, event):
        self.canvas.itemconfigure(self._item, width=event.width)
        self._sync_bar()

    def _sync_bar(self):
        need = self.inner.winfo_reqheight() > self.canvas.winfo_height() + 1
        if need and not self._bar_shown:
            self.bar.pack(side="right", fill="y")
            self._bar_shown = True
        elif not need and self._bar_shown:
            self.bar.pack_forget()
            self._bar_shown = False

    def _grab_wheel(self, _event):
        self.canvas.bind_all("<MouseWheel>", self._wheel)

    def _drop_wheel(self, _event):
        self.canvas.unbind_all("<MouseWheel>")

    def _wheel(self, event):
        # the list boxes and text fields keep their own wheel behaviour
        if isinstance(event.widget, (tk.Listbox, tk.Text)):
            return
        self.canvas.yview_scroll(int(-event.delta / 120), "units")


class _FillPane:
    """A section that fills the content area; its table scrolls inside."""

    def __init__(self, parent, px):
        self.host = tk.Frame(parent, bg=BG)
        self.inner = self.host


class _Toggle(tk.Canvas):
    """A switch drawn on a canvas: a pill track and a round knob."""

    TRACK_W = 40
    TRACK_H = 22
    KNOB = 16

    def __init__(self, parent, var, px):
        self.px = px
        self.var = var
        super().__init__(parent, width=px(self.TRACK_W),
                         height=px(self.TRACK_H), bg=BG,
                         highlightthickness=0, bd=0, cursor="hand2",
                         takefocus=1)
        self.bind("<Button-1>", self.invoke)
        self.bind("<space>", self.invoke)
        self.bind("<Return>", self.invoke)
        var.trace_add("write", self._sync)
        self._draw()

    def invoke(self, _event=None):
        self.var.set(not bool(self.var.get()))

    def _sync(self, *_args):
        with contextlib.suppress(tk.TclError):
            self._draw()

    def _draw(self):
        s = self.px
        on = bool(self.var.get())
        self.delete("all")
        track = ACCENT if on else "#3A4048"
        r = s(self.TRACK_H)
        self.create_oval(0, 0, r, s(self.TRACK_H), fill=track, outline="")
        self.create_oval(s(self.TRACK_W - self.TRACK_H), 0,
                         s(self.TRACK_W), s(self.TRACK_H),
                         fill=track, outline="")
        self.create_rectangle(s(self.TRACK_H / 2), 0,
                              s(self.TRACK_W - self.TRACK_H / 2),
                              s(self.TRACK_H), fill=track, outline="")
        left = s(self.TRACK_W - self.KNOB - 3) if on else s(3)
        top = s((self.TRACK_H - self.KNOB) / 2)
        self.create_oval(left, top, left + s(self.KNOB),
                         top + s(self.KNOB), fill="#F2F5F9", outline="")


class SettingsWindow:
    def __init__(self, master, svc, log, tab=None):
        self.svc = svc
        self.cfg = svc.cfg
        self.log = log
        self.master = master
        tr = lambda key, **kw: svc.tr(key, **kw)  # noqa: E731
        self.tr = tr
        self._px = lambda n: int(round(n * winfx.dpi_factor(self.win)))

        self.win = tk.Toplevel(master)
        self.win.title(self.tr("settings.title"))
        self.win.configure(bg=BG)
        self.win.resizable(True, True)
        self.win.minsize(self._px(window_layout.MIN_W),
                         self._px(window_layout.MIN_H))

        self.rows = {}   # shared by the row helpers below
        self._search_index = []   # (text, section key, label or None, fg)
        self._nav = {}
        self._shown = None
        self.snippets = snippets.normalize(self.cfg.get("snippets"))

        self._style_scrollbar()
        self._build_header()
        self._build_search()
        self.update_control = update_control.UpdateControl(
            self._header_right, svc=self.svc, tr=self.tr, px=self._px,
            version=VERSION, bg=BG, fg=FG, dim=DIM, field_bg=FIELD_BG,
            accent=ACCENT, before=self._search_row,
            row_parent=self.win)
        frames = self._create_panes()
        self._build_record_tab(frames["record"])
        self._build_keys_tab(frames["keys"])
        self._build_model_tab(frames["model"])
        self._build_dictionary_tab(frames["dictionary"])
        self.snippets_tab = snippets_ui.build_snippets_tab(
            self.win, frames["snippets"], self._px, self.tr, self.cfg,
            self._set_snippets)
        self._build_history_tab(frames["history"])
        self._refresh_stats = stats_ui.build_stats_tab(
            frames["stats"], self.tr, self._px,
            getattr(self.svc, "stats", None))
        self._build_look_tab(frames["look"])
        self._build_system_tab(frames["system"])
        self._build_footer()
        self._fit_to_content(frames)
        self._show(tab if tab in self._scrolls else "record")

        self.win.bind("<Control-f>", lambda _e: self._focus_search())
        self.win.bind("<Control-F>", lambda _e: self._focus_search())
        self.win.bind("<Control-s>", lambda _e: self._save())
        self.win.bind("<Escape>", lambda _e: self.win.destroy())
        with contextlib.suppress(Exception):
            winfx.round_native(self.win)
            winfx.dark_title(self.win)

    # -- construction steps ------------------------------------------------
    def _style_scrollbar(self):
        style = ttk.Style(self.win)
        with contextlib.suppress(tk.TclError):
            style.theme_use("clam")
        # clam draws the scrollbar from these elements; without the dark
        # border/light colors it falls back to a light native-looking track
        style.configure("Vibe.Vertical.TScrollbar", troughcolor=BG,
                        background="#3A4048", bordercolor=BG,
                        darkcolor=BG, lightcolor=BG, arrowcolor=DIM,
                        relief="flat", arrowsize=self._px(10))
        style.map("Vibe.Vertical.TScrollbar",
                  background=[("active", "#4A515C")])
        style.configure("Vibe.Treeview", background=BG, fieldbackground=BG,
                        foreground=FG, rowheight=self._px(24),
                        bordercolor=BG, lightcolor=BG, darkcolor=BG,
                        borderwidth=0, font=("Segoe UI", 9))
        style.configure("Vibe.Treeview.Heading", background=FIELD_BG,
                        foreground=DIM, relief="flat", borderwidth=0,
                        font=("Segoe UI", 9, "bold"))
        style.map("Vibe.Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", "white")])
        style.map("Vibe.Treeview.Heading",
                  background=[("active", "#2A2F38")])
        style.configure("Vibe.TCombobox", fieldbackground=FIELD_BG,
                        background=FIELD_BG, foreground=FG, arrowcolor=DIM,
                        bordercolor=BG, lightcolor=FIELD_BG,
                        darkcolor=FIELD_BG, padding=self._px(2),
                        font=("Segoe UI", 9))
        style.map("Vibe.TCombobox",
                  fieldbackground=[("readonly", FIELD_BG)],
                  foreground=[("readonly", FG)],
                  selectbackground=[("readonly", FIELD_BG)],
                  selectforeground=[("readonly", FG)])
        style.configure("Vibe.Horizontal.TProgressbar", troughcolor=FIELD_BG,
                        background=ACCENT, bordercolor=BG,
                        lightcolor=ACCENT, darkcolor=ACCENT, borderwidth=0)
        self.win.option_add("*TCombobox*Listbox.background", FIELD_BG)
        self.win.option_add("*TCombobox*Listbox.foreground", FG)
        self.win.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.win.option_add("*TCombobox*Listbox.selectForeground", "white")

    def _build_header(self):
        head = self._header = tk.Frame(self.win, bg=BG)
        head.pack(fill="x", padx=self._px(18), pady=(self._px(12), 0))
        # Three columns with equal side weights: the model pill stays in the
        # true middle whatever the width of the left and right clusters.
        head.columnconfigure(0, weight=1, uniform="sides")
        head.columnconfigure(2, weight=1, uniform="sides")
        left = tk.Frame(head, bg=BG)
        left.grid(row=0, column=0, sticky="w")
        logo = tk.Canvas(left, width=self._px(24), height=self._px(24),
                         bg=BG, highlightthickness=0)
        logo.create_oval(0, 0, self._px(24), self._px(24),
                         fill=ACCENT, outline="")
        logo.create_text(self._px(12), self._px(12), text="V",
                         fill="white", font=("Segoe UI", 9, "bold"))
        logo.pack(side="left")
        tk.Label(left, text=self.tr("settings.header"),
                 font=("Segoe UI", 12, "bold"), fg=FG, bg=BG).pack(
                     side="left", padx=(self._px(10), self._px(8)))
        tk.Label(left, text=VERSION, font=("Segoe UI", 8), fg=DIM,
                 bg=FIELD_BG, padx=self._px(6), pady=self._px(1)).pack(
                     side="left")
        pill = tk.Frame(head, bg=PILL_BG, highlightbackground=ACCENT,
                        highlightthickness=self._px(1))
        pill.grid(row=0, column=1, padx=self._px(10))
        self.header_model = tk.Label(
            pill, text=header_model_name(self.cfg), font=HEADER_MODEL_FONT,
            fg=PILL_FG, bg=PILL_BG)
        self.header_model.pack(padx=self._px(16), pady=(self._px(4), 0))
        self._header_engine = str(self.cfg.get("engine") or "")
        self._header_device = engine_accel_label(self.cfg)
        self.header_fact = tk.Label(
            pill, text=self._header_fact_text(), font=HEADER_FACT_FONT,
            fg=PILL_FACT_FG, bg=PILL_BG)
        self.header_fact.pack(padx=self._px(16), pady=(0, self._px(4)))
        right = self._header_right = tk.Frame(head, bg=BG)
        right.grid(row=0, column=2, sticky="e")
        dot = tk.Canvas(right, width=self._px(10), height=self._px(10),
                        bg=BG, highlightthickness=0)
        dot.create_oval(self._px(1), self._px(1), self._px(9),
                        self._px(9), fill="#3FA34D", outline="")
        dot.pack(side="right", padx=(self._px(8), 0))

    def _header_fact_text(self):
        """The pill's second line: the device the engine really uses + language."""
        lang = LANG_NAMES.get(str(self.cfg.get("language", "en")),
                              str(self.cfg.get("language", "en")))
        return f"{getattr(self, '_header_device', '')}  ·  {lang}"

    def _refresh_header_model(self):
        """Keep the header's model and its device true to the live config.

        The config dict is shared with the service and written only after a
        switch succeeded, so reading it here makes the header honest during
        a load and after a tray switch; the lines are set only when changed
        (card-414, card-426).
        """
        label = getattr(self, "header_model", None)
        if label is None:
            return
        text = header_model_name(self.cfg)
        if str(label.cget("text")) != text:
            label.configure(text=text)
        fact = getattr(self, "header_fact", None)
        if fact is None:
            return
        engine = str(self.cfg.get("engine") or "")
        if engine != getattr(self, "_header_engine", ""):
            self._header_engine = engine
            self._header_device = engine_accel_label(self.cfg)
        line = self._header_fact_text()
        if str(fact.cget("text")) != line:
            fact.configure(text=line)

    def _build_search(self):
        row = self._search_row = tk.Frame(self.win, bg=BG)
        row.pack(fill="x", padx=self._px(18),
                 pady=(self._px(10), self._px(6)))
        tk.Label(row, text=self.tr("settings.search"), font=("Segoe UI", 9),
                 fg=DIM, bg=BG).pack(side="left")
        self.v_search = tk.StringVar(value="")
        entry = self.search_entry = tk.Entry(
            row, textvariable=self.v_search, width=30, bg=FIELD_BG, fg=FG,
            insertbackground=FG, relief="flat", highlightthickness=1,
            highlightbackground="#3A4048", highlightcolor=ACCENT)
        entry.pack(side="left", padx=(self._px(10), 0), ipady=self._px(2))
        entry.bind("<Return>", lambda _e: self._search())
        tk.Label(row, text="Ctrl+F", font=("Segoe UI", 8), fg="#5D6572",
                 bg=BG).pack(side="right")

    def _create_panes(self):
        main = self._main = tk.Frame(self.win, bg=BG)
        main.pack(fill="both", expand=True)
        rail = tk.Frame(main, bg=SIDE_BG, width=self._px(214))
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        nav = tk.Frame(rail, bg=SIDE_BG)
        nav.pack(fill="x", pady=(self._px(12), 0))
        for key, title_key in (
                ("record", "tabs.record"), ("keys", "tabs.keys"),
                ("model", "tabs.model"),
                ("dictionary", "tabs.dictionary"),
                ("snippets", "tabs.snippets"), ("history", "tabs.history"),
                ("stats", "tabs.stats"),
                ("look", "tabs.look"), ("system", "tabs.system")):
            self._nav_item(nav, key, self.tr(title_key))
        self._local_card(rail)
        tk.Frame(main, bg=LINE, width=self._px(1)).pack(side="left", fill="y")
        content = tk.Frame(main, bg=BG)
        content.pack(side="left", fill="both", expand=True)
        frames = {}
        self._scrolls = {}
        for key, _title in (
                ("record", None), ("keys", None), ("model", None),
                ("dictionary", None), ("snippets", None),
                ("history", None), ("stats", None),
                ("look", None), ("system", None)):
            if key in ("history", "stats"):
                # The history and stats tables fill the pane; the page
                # itself must not scroll.
                pane = _FillPane(content, self._px)
            else:
                pane = _ScrollPane(content, self._px)
                pane.inner.columnconfigure(0, weight=1)
            self._scrolls[key] = pane
            frames[key] = pane.inner
        self._frame_key = {p.inner: key for key, p in self._scrolls.items()}
        return frames

    def _nav_item(self, parent, key, title):
        item = tk.Frame(parent, bg=SIDE_BG, cursor="hand2")
        item.pack(fill="x", pady=self._px(1))
        bar = tk.Frame(item, bg=SIDE_BG, width=self._px(3))
        bar.pack(side="left", fill="y")
        label = tk.Label(item, text=title, anchor="w", font=("Segoe UI", 10),
                         fg=DIM, bg=SIDE_BG, padx=self._px(14),
                         pady=self._px(9), cursor="hand2")
        label.pack(side="left", fill="x", expand=True)
        self._nav[key] = (item, bar, label)
        for widget in (item, label):
            widget.bind("<Button-1>", lambda _e, k=key: self._show(k))
            widget.bind("<Enter>", lambda _e, k=key: self._nav_hover(k, True))
            widget.bind("<Leave>", lambda _e, k=key: self._nav_hover(k, False))
        self._search_index.append((title, key, None, None))

    def _local_card(self, rail):
        card = tk.Frame(rail, bg=FIELD_BG)
        card.pack(side="bottom", fill="x", padx=self._px(12),
                  pady=self._px(12))
        tk.Label(card, text=self.tr("settings.local_title"),
                 font=("Segoe UI", 9, "bold"), fg=FG, bg=FIELD_BG,
                 anchor="w").pack(fill="x", padx=self._px(10),
                                  pady=(self._px(8), 0))
        tk.Label(card, text=self.tr("settings.local_note"),
                 font=("Segoe UI", 8), fg=DIM, bg=FIELD_BG, anchor="w",
                 justify="left", wraplength=self._px(168)).pack(
                     fill="x", padx=self._px(10),
                     pady=(self._px(2), self._px(8)))

    def _nav_hover(self, key, inside):
        if key == self._shown:
            return
        bg = "#181B21" if inside else SIDE_BG
        item, _bar, label = self._nav[key]
        item.configure(bg=bg)
        label.configure(bg=bg)

    def _paint_nav(self, key):
        for name, (item, bar, label) in self._nav.items():
            on = name == key
            bg = ACCENT_DARK if on else SIDE_BG
            item.configure(bg=bg)
            label.configure(bg=bg, fg=FG if on else DIM)
            bar.configure(bg=ACCENT if on else bg)

    def _show(self, key):
        if key not in self._scrolls or key == self._shown:
            return
        for pane in self._scrolls.values():
            pane.host.pack_forget()
        self._scrolls[key].host.pack(side="left", fill="both", expand=True)
        self._shown = key
        if key == "stats" and getattr(self, "_refresh_stats", None):
            self._refresh_stats()
        self._paint_nav(key)

    # -- row helpers -------------------------------------------------------
    def _pane_heading(self, f, title_key, sub_key):
        self.rows[f] = 0
        title = tk.Label(f, text=self.tr(title_key),
                         font=("Segoe UI", 15, "bold"), fg=FG, bg=BG)
        title.grid(row=0, column=0, columnspan=2, sticky="w",
                   padx=self._px(18), pady=(self._px(18), self._px(2)))
        tk.Label(f, text=self.tr(sub_key), font=("Segoe UI", 9), fg=DIM,
                 bg=BG, wraplength=self._px(520), justify="left").grid(
                     row=1, column=0, columnspan=2, sticky="w",
                     padx=self._px(18), pady=(0, self._px(4)))
        self.rows[f] = 2

    def _head(self, f, text):
        rows = self.rows.get(f, 0)
        if rows:
            tk.Frame(f, bg=LINE, height=self._px(1)).grid(
                row=rows, column=0, columnspan=2, sticky="we",
                padx=self._px(18), pady=(self._px(12), self._px(2)))
            rows += 1
        label = tk.Label(f, text=text, font=("Segoe UI", 9, "bold"),
                         fg=DIM, bg=BG)
        label.grid(row=rows, column=0, columnspan=2, sticky="w",
                   padx=self._px(18), pady=(self._px(6), self._px(2)))
        self.rows[f] = rows + 1
        self._search_index.append(
            (text, self._frame_key[f], label, DIM))

    def _auto_wrap(self, label, limit=430):
        label.configure(wraplength=self._px(limit), justify="left")

        def resize(event):
            target = max(self._px(160), event.width - self._px(2))
            if int(label.cget("wraplength") or 0) != target:
                label.configure(wraplength=target)

        label.bind("<Configure>", resize, add="+")

    def _row(self, f, label_text, widget):
        self.rows[f] = self.rows.get(f, 0)
        label = tk.Label(f, text=label_text, font=("Segoe UI", 10),
                         fg=FG, bg=BG)
        self._auto_wrap(label)
        label.grid(row=self.rows[f], column=0, sticky="w",
                   padx=self._px(18), pady=self._px(4))
        widget.grid(row=self.rows[f], column=1, sticky="e",
                    padx=self._px(18), pady=self._px(4))
        self.rows[f] += 1
        self._search_index.append(
            (label_text, self._frame_key[f], label, FG))

    def _full(self, f, widget):
        self.rows[f] = self.rows.get(f, 0)
        widget.grid(row=self.rows[f], column=0, columnspan=2, sticky="w",
                    padx=self._px(18), pady=self._px(4))
        self.rows[f] += 1

    def _note(self, f, text):
        self.rows[f] = self.rows.get(f, 0)
        note = tk.Label(f, text=text, font=("Segoe UI", 9), fg=DIM,
                        bg=BG, wraplength=self._px(470), justify="left")
        note.grid(row=self.rows[f], column=0, columnspan=2, sticky="w",
                  padx=self._px(18), pady=(0, self._px(2)))
        self.rows[f] += 1
        return note

    def _copy_api(self, text):
        """Put a connection fact on the clipboard and say so."""
        self.win.clipboard_clear()
        self.win.clipboard_append(str(text))
        if hasattr(self, "ai_status"):
            self.ai_status.configure(text=self.tr("settings.ai_copied"))

    def _ai_actual_port(self):
        """The port the API really listens on; the configured one before it starts."""
        port = int(self.cfg.get("http_port", 8787))
        server = getattr(self.svc, "http_server", None)
        if server is not None:
            with contextlib.suppress(AttributeError, IndexError, TypeError,
                                     ValueError):
                port = int(server.server_address[1])
        return port

    def _ai_engines_text(self, port):
        """The recognition channels available now, in the API's own order."""
        return engines_note(
            port, api_engines.available(self.cfg),
            lambda engine_id: self.tr("engine." + engine_id))

    def _ai_instruction(self):
        """The copyable agent text, read live: a token minted by Save is in
        the config the moment apply_settings returns, never a stale "-".
        """
        return self.tr("settings.ai_instruction",
                       endpoint=connect.endpoint(self._ai_actual_port()),
                       token=str(self.cfg.get("http_token") or "") or "-",
                       command=connect.mcp_command(INSTALL_DIR))

    def _refresh_ai_block(self):
        """After Save the notes and the port follow the live API state.

        apply_settings may mint the token and the listener may have fallen
        back to a free port; the block was captured when the tab was built,
        so it is refreshed here instead of keeping "Key: -" and the ai_off
        note after the API went on.
        """
        if not hasattr(self, "_ai_off_note"):
            return
        api_port = self._ai_actual_port()
        api_url = connect.endpoint(api_port)
        self._ai_http_note.configure(
            text=self.tr("settings.note_http_api", port=api_port))
        self._ai_endpoint_note.configure(
            text=self.tr("settings.note_ai_endpoint", endpoint=api_url))
        if hasattr(self, "_ai_engines_note"):
            self._ai_engines_note.configure(
                text=self.tr("settings.note_ai_engines",
                             engines=self._ai_engines_text(api_port)))
        if bool(self.cfg.get("http_api")):
            self._ai_off_note.grid_remove()
        else:
            self._ai_off_note.grid()
        if str(self.cfg.get("http_token") or "").strip():
            self._ai_no_key_note.grid_remove()
        else:
            self._ai_no_key_note.grid()

    def _scale(self, f, from_, to, resolution, var, command=None):
        return tk.Scale(f, from_=from_, to=to, resolution=resolution,
                        orient="horizontal", length=self._px(210),
                        width=self._px(14),
                        showvalue=True, variable=var, bg=FIELD_BG, fg=FG,
                        highlightthickness=0, troughcolor="#2A2F38",
                        font=("Segoe UI", 9), command=command)

    def _opt(self, f, var, values, width=None):
        m = tk.OptionMenu(f, var, *values)
        m.configure(bg=FIELD_BG, fg=FG, activebackground="#2A2F38",
                    activeforeground=FG, relief="flat",
                    highlightthickness=0, anchor="w" if not width else "e")
        m["menu"].configure(bg=FIELD_BG, fg=FG, activebackground="#2E86DE",
                            activeforeground="white", font=("Segoe UI", 10))
        if width:
            m.configure(width=width)
        return m


    def _build_record_tab(self, f):
        c = self.cfg
        self._pane_heading(f, "tabs.record", "settings.sub_record")
        self._head(f, self.tr("settings.g_source"))
        self._source_by_name = {
            self.tr("settings.source_mic"): "microphone",
            self.tr("settings.source_system"): "system",
        }
        self.v_source = tk.StringVar(
            value=self._source_display(c.get("audio_source", "microphone")))
        self._row(f, self.tr("settings.source"),
                  self._opt(f, self.v_source, list(self._source_by_name)))
        self._note(f, self.tr("settings.note_source"))
        # The input device belongs beside the sound source: it is chosen for
        # this take, and the System tab no longer repeats it (card-407). The
        # tab builds against a service without audio too, where the system
        # default is the only truthful entry.
        getter = getattr(getattr(self, "svc", None), "input_device_names", None)
        names = list(getter() or []) if callable(getter) else []
        default_label = self.tr("settings.device_default")
        self._device_default = default_label
        self._device_by_name = {default_label: ""}
        self._device_by_name.update({name: name for name in names})
        current = str(c.get("input_device", ""))
        if current and current not in names:
            # A saved device that is not present right now keeps its own
            # entry: Save carries it over instead of erasing the choice to
            # the system default, so reconnecting it restores the pick.
            self._device_by_name[current] = current
        shown = next((disp for disp, val in self._device_by_name.items()
                      if val == current), default_label)
        self.v_device = tk.StringVar(value=shown)
        self._row(f, self.tr("settings.device"),
            self._opt(f, self.v_device, list(self._device_by_name), width=24))
        # The field shows the effective path, so an empty key reads as the
        # default folder and a redirected Documents profile still shows the
        # real place a take lands in.
        self._head(f, self.tr("settings.g_recordings_folder"))
        self.v_recordings_folder = tk.StringVar(
            value=system_recording.folder_for(c))
        self._row(f, self.tr("settings.recording_folder"),
                  tk.Entry(f, textvariable=self.v_recordings_folder, width=46,
                           bg=FIELD_BG, fg=FG, insertbackground=FG,
                           relief="flat"))
        self.recordings_folder_btns = tk.Frame(f, bg=BG)
        for text, command in (
                (self.tr("settings.recording_folder_change"),
                 self._change_recordings_folder),
                (self.tr("settings.recording_folder_open"),
                 self._open_recordings_folder),
                (self.tr("settings.recording_folder_default"),
                 self._default_recordings_folder)):
            tk.Button(self.recordings_folder_btns, text=text, command=command,
                      bg="#22262E", fg=FG, relief="flat",
                      activebackground="#2A2F38", activeforeground=FG,
                      cursor="hand2").pack(side="left", padx=(0, 6))
        self._full(f, self.recordings_folder_btns)
        self._note(f, self.tr("settings.note_recordings_folder"))
        # The preset owns the final dictation pass's beam and temperature
        # (card-265); the window shows no raw temperature, so nothing here
        # can override the chosen preset.
        self._head(f, self.tr("settings.g_quality"))
        self._quality_by_name = {
            self.tr("settings.quality_normal"): "normal",
            self.tr("settings.quality_accurate"): "accurate",
            self.tr("settings.quality_fast"): "fast",
        }
        self.v_quality = tk.StringVar(
            value=self._quality_label(c.get("quality_preset", "normal")))
        self._row(f, self.tr("settings.quality"),
                  self._opt(f, self.v_quality,
                            list(self._quality_by_name), width=26))
        self._note(f, self.tr("settings.note_quality"))
        # -- tab: recording --------------------------------------------------
        self._head(f, self.tr("settings.g_pauses"))
        self.v_silence = tk.IntVar(value=int(c.get("silence_ms", 2000)))
        self._row(f, self.tr("settings.silence"), self._scale(f, 500, 8000, 100,
                                                 self.v_silence))
        self._note(f, self.tr("settings.note_silence"))
        self.v_autostop = tk.BooleanVar(value=bool(c.get("auto_stop", True)))
        self._bind(f, self.v_autostop, self.tr("settings.autostop"))
        self.v_partial = tk.DoubleVar(value=float(c.get("partial_every_s", 1.5)))
        self._row(f, self.tr("settings.partial"), self._scale(f, 0.5, 5.0, 0.5,
                                                 self.v_partial))
        self._note(f, self.tr("settings.note_partial"))
        self.v_maxrec = tk.IntVar(value=int(c.get("max_record_s", 120)))
        self._row(f, self.tr("settings.maxrec"), self._scale(f, 30, 600, 30, self.v_maxrec))
        self._head(f, self.tr("settings.g_sound"))
        self.v_beep_on = tk.BooleanVar(value=bool(c.get("beep_on", True)))
        self._bind(f, self.v_beep_on, self.tr("settings.beep_on"))
        self.v_beep_off = tk.BooleanVar(value=bool(c.get("beep_off", True)))
        self._bind(f, self.v_beep_off, self.tr("settings.beep_off"))
        self._head(f, self.tr("settings.g_text_rules"))
        self.v_text_rules = tk.BooleanVar(value=bool(c.get("text_rules", False)))
        self._bind(f, self.v_text_rules, self.tr("settings.text_rules"))
        self._note(f, self.tr("settings.note_text_rules"))


    def _source_display(self, code):
        """The localized label for a stored audio_source code."""
        key = ("settings.source_system" if str(code or "") == "system"
               else "settings.source_mic")
        return self.tr(key)


    def _change_recordings_folder(self):
        """Pick the folder a system take writes to; the field follows."""
        current = self.v_recordings_folder.get().strip()
        options = {"parent": self.win,
                   "title": self.tr("settings.recording_folder_change")}
        if os.path.isdir(current):
            options["initialdir"] = current
        path = filedialog.askdirectory(**options)
        if path:
            self.v_recordings_folder.set(os.path.abspath(path))


    def _open_recordings_folder(self):
        """Open the field's effective folder in Explorer."""
        path = system_recording.folder_for(
            {"system_recordings_dir": self.v_recordings_folder.get()})
        try:
            # The folder is created by the first take, not at install, so on
            # a clean setup it does not exist yet and startfile would fail;
            # the writer's own rule creates it here first.
            system_recording.ensure_folder(path)
            os.startfile(path)  # noqa: S606 - opens the user's own folder
        except (system_recording.RecordingsFolderError, OSError):
            self.save_status.configure(text=self.tr(
                "settings.recording_folder_open_failed", path=path))


    def _default_recordings_folder(self):
        """Show the default path; Save writes an empty key for it."""
        self.v_recordings_folder.set(system_recording.default_folder())


    def _recordings_folder_value(self):
        """The key value the field means: empty when it shows the default."""
        folder = self.v_recordings_folder.get().strip().strip('"')
        if not folder:
            return ""
        path = os.path.abspath(os.path.expandvars(os.path.expanduser(folder)))
        default = system_recording.default_folder()
        if os.path.normcase(path) == os.path.normcase(
                os.path.abspath(default)):
            return ""
        return path


    def _build_keys_tab(self, f):
        c = self.cfg
        self._pane_heading(f, "tabs.keys", "settings.sub_keys")
        # -- tab: hotkeys -----------------------------------------------------
        self._head(f, self.tr("settings.g_keys_dictation"))
        self.v_hotkey = tk.StringVar(value=c.get("hotkey", "ctrl+alt+space"))
        self._row(f, self.tr("settings.hotkey"),
                  tk.Entry(f, textvariable=self.v_hotkey, width=18,
                           bg=FIELD_BG, fg=FG, insertbackground=FG,
                           relief="flat"))
        self._note(f, self.tr("settings.note_hotkey"))
        self.v_hold = tk.BooleanVar(value=bool(c.get("hold_to_talk", False)))
        self._bind(f, self.v_hold, self.tr("settings.hold_to_talk"))
        self._note(f, self.tr("settings.note_hold_to_talk"))
        self._head(f, self.tr("settings.g_keys_panel"))
        self._key_row(f, "Esc", self.tr("keys.esc_cancel"))
        self._key_row(f, "Esc", self.tr("keys.esc_panel"))
        self._key_row(f, "Ctrl+Enter", self.tr("keys.ctrl_enter"))
        self._head(f, self.tr("settings.g_keys_paste"))
        self._key_row(f, "Shift+Insert", self.tr("keys.paste_shift_insert"))
        self._key_row(f, "Ctrl+V", self.tr("keys.paste_ctrl_v"))
        self._head(f, self.tr("settings.g_keys_settings"))
        self._key_row(f, "Ctrl+F", self.tr("keys.ctrl_f"))
        self._key_row(f, "Ctrl+S", self.tr("keys.ctrl_s"))
        self._key_row(f, "Esc", self.tr("keys.esc_settings"))
        self._head(f, self.tr("settings.g_keys_history"))
        self._key_row(f, "Delete", self.tr("keys.delete_history"))
        self._key_row(f, "Ctrl+A", self.tr("keys.ctrl_a_history"))
        self._note(f, self.tr("keys.fixed_note"))


    def _key_row(self, f, keys_text, action_text):
        """A fixed key combination and what it does, the combo in bold mono."""
        rows = self.rows
        rows[f] = rows.get(f, 0)
        row = tk.Frame(f, bg=BG)
        row.grid(row=rows[f], column=0, columnspan=2, sticky="we",
                 padx=self._px(18), pady=self._px(3))
        combo = tk.Label(row, text=keys_text, font=("Consolas", 9, "bold"),
                         fg=FG, bg=FIELD_BG, padx=self._px(6),
                         pady=self._px(2), width=14, anchor="w")
        combo.pack(side="left")
        description = tk.Label(row, text=action_text, font=("Segoe UI", 9),
                               fg=FG, bg=BG, justify="left",
                               wraplength=self._px(560))
        description.pack(side="left", padx=(self._px(12), 0))
        rows[f] += 1
        self._search_index.append(
            (keys_text + " " + action_text, self._frame_key[f],
             description, FG))


    def _build_model_tab(self, f):
        c = self.cfg
        self._pane_heading(f, "tabs.model", "settings.sub_model")
        # -- tab: model & language --------------------------------------------
        self._build_engine_block(f)
        # One dropdown per engine, each marking the model that lies on disk
        # and goes into dictation, plus the leftovers of older installs
        # (card-457). This is the settings' view of the installer's own store.
        self._build_language_models_block(f)
        # The selected engine's own model sits right under the engine row: one
        # block, and a switch redraws only that block.
        self._build_model_block(f)
        # Files, the HTTP API and history re-recognition stay on Whisper even
        # while dictation runs on GigaAM: the fact belongs to the tab, not to
        # one engine's block (card-407).
        self._note(f, self.tr("model.scope_whisper"))
        self._head(f, self.tr("settings.g_lang"))
        lang_pairs = [(LANG_NAMES.get(x, x), x) for x in LANGS]
        # The tags beyond LANGS that the GigaAM checkpoints accept (kk, ky,
        # ... card-431): the label-to-code map _save writes must carry them
        # too, or a pinned Multilingual-v2 language could not reach the
        # dictation (card-433).
        for codes in engine_catalog.GIGAAM_MODEL_LANGUAGES.values():
            lang_pairs.extend((LANG_NAMES.get(code, code), code)
                              for code in codes)
        self._lang_by_name = dict(lang_pairs)
        cur_l = str(c.get("language", "en"))
        cur_l_disp = next((d for d, cd in lang_pairs if cd == cur_l), cur_l)
        self.v_lang = tk.StringVar(value=cur_l_disp)
        # A menu, not an OptionMenu: an engine that cannot take a language
        # keeps the entry visible and disabled with its reason (card-400).
        self.lang_button = tk.Menubutton(
            f, text=cur_l_disp, font=("Segoe UI", 10), fg=FG, bg=FIELD_BG,
            activebackground="#2A2F38", activeforeground=FG, relief="flat",
            highlightthickness=0, bd=0, anchor="w", width=20,
            indicatoron=True, padx=self._px(6), pady=self._px(2),
            cursor="hand2")
        self.lang_menu = tk.Menu(self.lang_button, tearoff=0, bg=FIELD_BG,
                                 fg=FG, activebackground=ACCENT,
                                 activeforeground="white",
                                 font=("Segoe UI", 10))
        self.lang_button.configure(menu=self.lang_menu)
        self._row(f, self.tr("settings.recog_lang"), self.lang_button)
        self.lang_note = self._note(f, self.tr("settings.note_recog"))
        self.v_lang.trace_add("write", lambda *a: self._sync_lang_button())
        self._build_lang_menu()
        ui_pairs = [("auto", "auto")] + [
            (LANG_NAMES.get(x, x), x) for x in i18n.available_locales()]
        self._ui_by_name = dict(ui_pairs)
        cur_ui = str(c.get("locale", "auto"))
        cur_ui_disp = next((d for d, cd in ui_pairs if cd == cur_ui), cur_ui)
        self.v_ui = tk.StringVar(value=cur_ui_disp)
        self._row(f, self.tr("settings.ui_lang"),
            self._opt(f, self.v_ui, [d for d, _ in ui_pairs], width=16))
        self._note(f, self.tr("settings.note_ui"))
        self._refresh_dictation_rows(force=True)
        self.win.after(700, self._poll_dictation_rows)


    # -- the language-model store (card-433, card-457) -----------------------
    def _gigaam_ckpt(self):
        """The checkpoint the config pins; the default when it names none."""
        return str(self.cfg.get("gigaam_model") or DEFAULTS["gigaam_model"])

    def _language_model_names(self):
        """Row names straight from the catalogs: no per-model keys to ship.

        Whisper rows take the shipped ``models.desc.<id>`` blurbs, GigaAM
        rows the shipped ``gigaam.model.<id>`` labels (card-433): the list
        introduces no new name keys and shows no raw ids.
        """
        names = {}
        for entry in model_catalog.LANGUAGE_MODELS:
            if entry.engine == engine_catalog.GIGAAM:
                names[entry.id] = self.tr("gigaam.model." + entry.id)
            else:
                names[entry.id] = (
                    model_catalog.description(entry.id,
                                              i18n.resolve(self.cfg))
                    or self.tr("models.desc." + entry.id))
        return names

    def _language_model_title(self, entry):
        """The row's name: the catalog blurb or the checkpoint label."""
        return self._language_model_names()[entry.id]

    def _language_model_short(self, entry):
        """The compact dropdown line of one entry: its id and its size."""
        return f"{entry.id} \u2014 {self.tr('model.size_gb', gb=entry.gb)}"

    def _engine_active_id(self, engine):
        """The one model of this engine the surface marks (card-457).

        The config's own choice wins while its files are usable (on this
        disk or in the shared cache): it is the model the next dictation
        would load. With no usable choice, a single model of that engine
        lying on disk is marked. An empty value written by a delete marks
        nothing: the engine stays unavailable until a model is picked.
        """
        key = ("model" if engine == engine_catalog.WHISPER
               else "gigaam_model")
        value = str(self.cfg.get(key) or "").strip()
        if value:
            for entry in model_catalog.for_engine(engine):
                if (entry.id == value or entry.source == value) and (
                        model_store.state(entry, MODELS_DIR) != "absent"):
                    return entry.id
        if key in self.cfg and not value:
            return ""
        on_disk = [entry for entry in model_catalog.for_engine(engine)
                   if model_store.state(entry, MODELS_DIR) == "on_disk"]
        return on_disk[0].id if len(on_disk) == 1 else ""

    def _language_model_active(self, entry):
        """Whether this entry is the one model its engine marks (card-457)."""
        return entry.id == self._engine_active_id(entry.engine)

    def _build_language_models_block(self, f):
        """One dropdown per engine, then the models left over on disk.

        Each dropdown lists the engine's catalog with sizes and marks the
        model that lies on disk and goes into dictation; picking an absent
        model is a download through card-455's store, picking a present one
        makes it the engine's choice. Leftovers of older installs stay on
        their own list and are only ever removed by hand (card-457).
        """
        self._head(f, self.tr("model.manager_g"))
        self._note(f, self.tr("model.manager_note"))
        self._model_download = ""
        self._model_progress = None
        self.language_pickers = {}
        box = tk.Frame(f, bg=BG)
        for engine, label_key in (
                (engine_catalog.WHISPER, "model.pick_whisper"),
                (engine_catalog.GIGAAM, "model.pick_gigaam")):
            row = tk.Frame(box, bg=BG)
            tk.Label(row, text=self.tr(label_key), font=("Segoe UI", 10),
                     fg=FG, bg=BG, width=18, anchor="w").pack(side="left")
            button = tk.Menubutton(
                row, text=self.tr("model.choose_entry"),
                font=("Segoe UI", 10), fg=FG, bg=FIELD_BG,
                activebackground="#2A2F38", activeforeground=FG,
                relief="flat", highlightthickness=0, bd=0, anchor="w",
                indicatoron=True, padx=self._px(6), pady=self._px(2),
                cursor="hand2")
            menu = tk.Menu(button, tearoff=0, bg=FIELD_BG, fg=FG,
                           activebackground=ACCENT, activeforeground="white",
                           font=("Segoe UI", 10))
            button.configure(menu=menu)
            button.pack(side="left", padx=(self._px(8), 0))
            delete = tk.Button(
                row, text=self.tr("model.delete"),
                command=lambda e=engine: self._delete_engine_model(e),
                bg=FIELD_BG, fg=FG, relief="flat",
                activebackground="#2A2F38", activeforeground=FG,
                disabledforeground=DIM, font=("Segoe UI", 9),
                padx=self._px(10), pady=self._px(1), cursor="hand2",
                state="disabled")
            delete.pack(side="right", padx=(self._px(6), 0))
            row.pack(anchor="w", fill="x", pady=1)
            self.language_pickers[engine] = {
                "button": button, "menu": menu, "delete": delete,
                "hint": Hint(delete, self._px), "labels": None,
            }
        self._full(f, box)
        self._head(f, self.tr("model.others_g"))
        self._note(f, self.tr("model.others_note"))
        self.other_model_box = tk.Frame(f, bg=BG)
        self._full(f, self.other_model_box)
        status_row = tk.Frame(f, bg=BG)
        self.model_manager_status = tk.Label(
            status_row, text="", font=("Segoe UI", 9), fg="#9FE0A8", bg=BG,
            wraplength=self._px(420), justify="left", anchor="w")
        self.model_manager_status.pack(side="left")
        self.model_cancel_button = tk.Button(
            status_row, text=self.tr("model.cancel_download"),
            command=self._cancel_language_model, bg=FIELD_BG, fg=FG,
            relief="flat", activebackground="#2A2F38",
            activeforeground=FG, disabledforeground=DIM,
            font=("Segoe UI", 9), padx=self._px(10), pady=self._px(1),
            cursor="hand2", state="disabled")
        self.model_cancel_button.pack(side="right", padx=(self._px(6), 0))
        self._full(f, status_row)
        self.other_model_rows = {}
        self._other_signature = None
        self._refresh_language_models()

    def _fill_picker(self, engine, options, active_id):
        """Fill one dropdown; rebuild only when its lines really changed.

        The poller calls this every cycle, so a menu the person is reading
        must stay as it is: the rebuilt labels are compared first.
        """
        cells = self.language_pickers[engine]
        labels = []
        for entry in options:
            mark = "\u2022  " if entry.id == active_id else "     "
            labels.append(mark + self._language_model_short(entry))
        signature = (tuple(labels), str(active_id or ""))
        if cells.get("labels") == signature:
            return
        cells["labels"] = signature
        menu = cells["menu"]
        menu.delete(0, "end")
        for entry, label in zip(options, labels, strict=True):
            menu.add_command(
                label=label,
                command=lambda e=entry: self._on_language_model_pick(e))
        active = model_catalog.by_id(active_id) if active_id else None
        cells["button"].configure(
            text=(("\u2022  " + self._language_model_short(active))
                  if active is not None else self.tr("model.choose_entry")))

    def _refresh_language_models(self):
        """Redraw both pickers and the leftover list from disk and config.

        A download, a delete, a switch made here or in the tray all move the
        same facts; the widgets re-read ``model_store`` and the config
        instead of trusting what they showed a minute ago (card-457).
        """
        pickers = getattr(self, "language_pickers", None)
        if not pickers:
            return
        busy = str(getattr(self, "_model_download", "") or "")
        actives = {engine: self._engine_active_id(engine)
                   for engine in pickers}
        pair = {value for value in actives.values() if value}
        others = [entry for entry in model_store.models_on_disk(MODELS_DIR)
                  if entry.id not in pair]
        other_ids = {entry.id for entry in others}
        for engine, cells in pickers.items():
            options = [entry for entry in model_catalog.for_engine(engine)
                       if entry.id not in other_ids]
            self._fill_picker(engine, options, actives[engine])
            self._refresh_engine_delete(cells, actives[engine], busy)
            with contextlib.suppress(tk.TclError):
                cells["button"].configure(
                    state="normal" if not busy else "disabled")
        self._refresh_other_models(others, busy)
        with contextlib.suppress(tk.TclError):
            self.model_cancel_button.configure(
                state="normal" if busy else "disabled")
        self._sync_active_model_rows()

    def _refresh_engine_delete(self, cells, active_id, busy):
        """The row's Delete: aimed at the model this engine marks.

        The click goes to the service, which refuses the model of the
        current dictation with ``ModelInUse`` and the advice to switch the
        engine; the hint already carries that advice (card-457).
        """
        entry = model_catalog.by_id(active_id) if active_id else None
        hint = cells["hint"]
        hint.text = ""
        if entry is None:
            state = "disabled"
        else:
            if self._is_dictation_model(entry):
                hint.text = self.tr(
                    "model.delete_active",
                    name=self._language_model_title(entry))
            state = "normal" if not busy else "disabled"
        with contextlib.suppress(tk.TclError):
            cells["delete"].configure(state=state)

    def _is_dictation_model(self, entry):
        """Whether this entry is the model the current dictation holds."""
        if self._engine_code() == engine_catalog.GIGAAM:
            value = str(self.cfg.get("gigaam_model") or "")
        else:
            value = str(self.cfg.get("model") or "")
        return value in (str(entry.id), str(entry.source))

    def _delete_engine_model(self, engine):
        """The row's Delete: remove the one model this engine marks."""
        active_id = self._engine_active_id(engine)
        entry = model_catalog.by_id(active_id) if active_id else None
        if entry is not None:
            self._delete_language_model(entry)

    def _refresh_other_models(self, others, busy):
        """Rebuild the leftovers list: name, engine, size and a delete."""
        box = getattr(self, "other_model_box", None)
        if box is None:
            return
        signature = (tuple(entry.id for entry in others), busy)
        if getattr(self, "_other_signature", None) == signature:
            return
        self._other_signature = signature
        for child in box.winfo_children():
            child.destroy()
        self.other_model_rows = {}
        if not others:
            tk.Label(box, text=self.tr("model.others_empty"),
                     font=("Segoe UI", 9), fg=DIM, bg=BG,
                     anchor="w").pack(anchor="w")
            return
        for entry in others:
            row = tk.Frame(box, bg=BG)
            name = tk.Label(row, text=self._language_model_title(entry),
                            font=("Segoe UI", 10), fg=FG, bg=BG,
                            width=24, anchor="w")
            engine_name = tk.Label(row,
                                   text=self.tr("engine." + entry.engine),
                                   font=("Segoe UI", 9), fg=DIM, bg=BG,
                                   width=9, anchor="w")
            size = tk.Label(row, text=self.tr("model.size_gb", gb=entry.gb),
                            font=("Segoe UI", 9), fg=DIM, bg=BG,
                            width=9, anchor="w")
            button = tk.Button(
                row, text=self.tr("model.delete"),
                command=lambda e=entry: self._delete_language_model(e),
                bg=FIELD_BG, fg=FG, relief="flat",
                activebackground="#2A2F38", activeforeground=FG,
                disabledforeground=DIM, font=("Segoe UI", 9),
                padx=self._px(10), pady=self._px(1), cursor="hand2",
                state="normal" if not busy else "disabled")
            for widget in (name, engine_name, size):
                widget.pack(side="left")
            button.pack(side="right", padx=(self._px(6), 0))
            row.pack(anchor="w", fill="x", pady=1)
            self.other_model_rows[entry.id] = {
                "name": name, "engine": engine_name, "size": size,
                "button": button,
            }

    def _sync_active_model_rows(self):
        """Mirror the config into the two active-model rows of the tab."""
        if hasattr(self, "v_model"):
            value = str(self.cfg.get("model", DEFAULT_MODEL) or "")
            if self.v_model.get() != value:
                self.v_model.set(value)
        if hasattr(self, "model_desc"):
            self._update_model_desc()
        self._refresh_gigaam_row()

    def _on_language_model_pick(self, entry):
        """A pick in one dropdown: adopt a present model, fetch an absent one."""
        if str(getattr(self, "_model_download", "") or ""):
            return
        if entry.id == self._engine_active_id(entry.engine):
            return
        if model_store.state(entry, MODELS_DIR) == "absent":
            self._download_language_model(entry)
            return
        self._select_language_model(entry)

    def _select_language_model(self, entry):
        """Make a present model the engine's choice through its own path.

        Dictation on that engine swaps it through the service (the same
        gated switch the settings always had); the other engine's value is
        written for the next switch, since its switch refuses while it does
        not dictate (card-457).
        """
        svc = getattr(self, "svc", None)
        engine = entry.engine
        if engine == self._engine_code():
            setter = getattr(
                svc, "set_model" if engine == engine_catalog.WHISPER
                else "set_gigaam_model", None)
            if callable(setter):
                try:
                    setter(entry.id)
                except Exception as e:
                    self.log.exception("Model choice request: %s", e)
                return
        cfg_key = ("model" if engine == engine_catalog.WHISPER
                   else "gigaam_model")
        self.cfg[cfg_key] = entry.id
        apply = getattr(svc, "apply_settings", None)
        if callable(apply):
            try:
                apply({cfg_key: entry.id})
            except Exception as e:
                self.log.exception("Model choice save: %s", e)
        self._refresh_language_models()

    def _download_language_model(self, entry):
        svc = getattr(self, "svc", None)
        downloader = getattr(svc, "download_model", None)
        if not callable(downloader):
            return
        progress = {"phase": "download", "name": entry.id}
        self._model_progress = progress
        self._model_download = entry.id
        self.model_manager_status.configure(text="")
        self._refresh_language_models()
        try:
            downloader(entry.id, progress)
        except Exception as e:
            self.log.exception("Model download request: %s", e)
            self._model_download = ""
            self._model_progress = None
            self.model_manager_status.configure(
                text=self.tr("model.download_failed",
                             name=self._language_model_title(entry),
                             detail=str(e)))
            self._refresh_language_models()
            return
        self._poll_language_models(progress)

    def _cancel_language_model(self):
        """Pull the service's cancel event; the poll draws the aftermath."""
        svc = getattr(self, "svc", None)
        cancel = getattr(svc, "cancel_download", None)
        if callable(cancel):
            cancel()

    def _poll_language_models(self, progress):
        """Follow the fetch the way ``_poll_model`` follows a switch."""
        try:
            if not self.win.winfo_exists():
                return
            p = dict(progress)
            phase = str(p.get("phase") or "")
            if phase == "download":
                total = int(p.get("total") or 0)
                done = int(p.get("done") or 0)
                self.model_manager_status.configure(text=self.tr(
                    "model.progress", name=str(p.get("name") or ""),
                    done=done // 1048576, total=total // 1048576,
                    percent=(done * 100 // total) if total else 0))
                self.win.after(400,
                               lambda: self._poll_language_models(progress))
                return
            self._model_download = ""
            self._model_progress = None
            self.model_manager_status.configure(
                text=self._model_result_line(phase, p))
            self._refresh_language_models()
            self._refresh_gigaam_row()
        except tk.TclError:
            pass

    def _model_result_line(self, phase, p):
        """One settled fetch, in the person's words."""
        if phase == "busy":
            return self.tr("dlg.phase_busy")
        if phase == "error":
            if str(p.get("code") or "") == "slot_taken":
                return self._slot_taken_line(p)
            return self.tr("model.download_failed",
                           name=str(p.get("name") or ""),
                           detail=str(p.get("detail") or ""))
        if phase == "cancelled":
            return self.tr("model.state_absent")
        live = getattr(getattr(self, "svc", None), "live", None) or {}
        manager = dict(live.get("model_manager") or {})
        if str(manager.get("code") or "") == "already":
            return self.tr("model.already_on_disk")
        return self.tr("model.state_on_disk")

    def _slot_taken_line(self, p):
        """The named refusal of a full slot: which engine, what to remove."""
        occupant = str(p.get("occupant") or "")
        if str(p.get("reason") or "") == "two_on_disk":
            return self.tr("model.slot_taken_two", occupant=occupant)
        return self.tr(
            "model.slot_taken_engine",
            engine=self.tr("engine." + str(p.get("engine") or "")),
            occupant=occupant)

    def _delete_language_model(self, entry):
        svc = getattr(self, "svc", None)
        remover = getattr(svc, "delete_model", None)
        if not callable(remover):
            return
        try:
            result = dict(remover(entry.id) or {})
        except Exception as e:
            self.log.exception("Model delete request: %s", e)
            return
        self.model_manager_status.configure(
            text=self._delete_result_line(entry, result))
        self._refresh_language_models()
        self._refresh_gigaam_row()

    def _delete_result_line(self, entry, result):
        """The refusal or the freed bytes, named on the row's status line."""
        code = str(result.get("code") or "")
        name = self._language_model_title(entry)
        if code == "ModelInUse":
            return self.tr("model.delete_active", name=name)
        if code == "CacheOnly":
            return self.tr("model.delete_cache_only", name=name)
        if code in ("ModelNotOnDisk", "UnknownModel"):
            return self.tr("model.state_absent")
        if code == "Busy":
            return self.tr("dlg.phase_busy")
        if result.get("ok"):
            return self.tr("model.delete_done", name=name,
                           mb=int(result.get("freed") or 0) // 1048576)
        return ""


    # -- dictation engine (card-400) -----------------------------------------
    def _cfg_language(self):
        """The language the config pins; the shared dictation/file language."""
        return str(self.cfg.get("language") or "en")

    def _engine_code(self):
        """The engine the config pins; dictation follows it."""
        return str(self.cfg.get("engine") or engine_catalog.DEFAULT_ENGINE)

    def _engine_choices(self):
        """(id, label, enabled) for the window; an unavailable one names why.

        The service answers this for the tray (packages and their reason);
        the window narrows it further by the pinned language, because a
        switch to an engine that cannot take that language would be refused
        at the load - the row says so before the click.
        """
        entries = []
        svc = getattr(self, "svc", None)
        getter = getattr(svc, "engine_choices", None)
        if callable(getter):
            try:
                entries = [(str(i), str(label), bool(ok))
                           for i, label, ok in getter()]
            except Exception as e:  # noqa: BLE001 - the tab must still build
                self.log.debug("Engine choices: %s", e)
        if not entries:
            for item in engine_catalog.ENGINES:
                ok, reason = engine_catalog.probe(item.id)
                label = self.tr(item.label_key)
                if not ok:
                    label += " \u2014 " + self.tr(reason)
                entries.append((item.id, label, ok))
        language = self._cfg_language()
        model = self._gigaam_ckpt()
        out = []
        for engine_id, label, enabled in entries:
            if enabled and not engine_catalog.supports_language(
                    engine_id, language, model):
                enabled = False
                label += " \u2014 " + self.tr("engine.reason.language")
            out.append((engine_id, label, enabled))
        return out

    def _build_engine_block(self, f):
        """The dictation engine row: the current one marked, the rest named."""
        self._head(f, self.tr("settings.g_engine"))
        self.v_engine = tk.StringVar(value=self._engine_code())
        self.engine_box = tk.Frame(f, bg=BG)
        self.engine_buttons = {}
        for engine_id, label, enabled in self._engine_choices():
            button = tk.Radiobutton(
                self.engine_box, text=label, value=engine_id,
                variable=self.v_engine, command=self._on_engine_pick, bg=BG,
                fg=FG, activebackground=BG, activeforeground=FG,
                selectcolor=FIELD_BG, disabledforeground=DIM,
                highlightthickness=0, bd=0, anchor="w", justify="left",
                wraplength=self._px(560), font=("Segoe UI", 10),
                cursor="hand2", state="normal" if enabled else "disabled")
            button.pack(anchor="w")
            self.engine_buttons[engine_id] = button
        self._full(f, self.engine_box)
        self._note(f, self.tr("settings.note_engine"))
        self._engine_drawn = self._engine_code()

    def _on_engine_pick(self):
        """A click on the engine row: the service loads it in its own thread."""
        engine_id = str(self.v_engine.get() or "")
        current = self._engine_code()
        if not engine_id or engine_id == current:
            return
        svc = getattr(self, "svc", None)
        setter = getattr(svc, "set_engine", None)
        if not callable(setter):
            self.v_engine.set(current)
            return
        try:
            setter(engine_id)
        except Exception as e:
            self.log.exception("Engine switch request: %s", e)
            self.v_engine.set(current)
        else:
            # The load may take minutes (the first GigaAM download): the mark
            # follows the choice in flight until the service settles.
            self._engine_pending = engine_id

    def _build_model_block(self, f):
        """The chosen engine's model, one block under the engine row (card-407).

        Both variants are built once and only the current engine's is
        gridded, so a switch is a regrid, never a rebuild: the rows keep
        their state and the window keeps its size.
        """
        self.whisper_box = tk.Frame(f, bg=BG)
        self._full(f, self.whisper_box)
        self._frame_key[self.whisper_box] = "model"
        self.rows[self.whisper_box] = 0
        self._build_whisper_model_block(self.whisper_box)
        self.gigaam_box = tk.Frame(f, bg=BG)
        self._full(f, self.gigaam_box)
        self._frame_key[self.gigaam_box] = "model"
        self.rows[self.gigaam_box] = 0
        self._build_gigaam_block(self.gigaam_box)
        self._show_engine_model(self._engine_code())

    def _show_engine_model(self, engine=None):
        """Grid only the chosen engine's model block; the other one hides.

        The engine may be switched from the tray as well, so the caller passes
        the service's current engine when it polls (card-407).
        """
        if not hasattr(self, "whisper_box"):
            return
        engine = engine or self._engine_code()
        with contextlib.suppress(tk.TclError):
            if engine == engine_catalog.GIGAAM:
                self.whisper_box.grid_remove()
                self.gigaam_box.grid()
            else:
                self.gigaam_box.grid_remove()
                self.whisper_box.grid()

    def _build_whisper_model_block(self, f):
        """Whisper's active model, its folders and the revision updates.

        The choice itself lives in the Whisper dropdown above (card-457):
        this block only names the model the config holds, its files and the
        folders a person may add, so one engine never shows two choosers.
        """
        c = self.cfg
        self._head(f, self.tr("model.g"))
        self.v_model = tk.StringVar(
            value=str(c.get("model", DEFAULT_MODEL) or ""))
        self.model_desc = tk.Label(f, text="", font=("Segoe UI", 9),
                                   fg=DIM, bg=BG, wraplength=self._px(400),
                                   justify="left")
        self.model_desc.grid(row=self.rows.get(f, 0), column=0, columnspan=2,
                             sticky="w", padx=self._px(16))
        self.rows[f] = self.rows.get(f, 0) + 1
        # The row says whether these files are already here: a pick that still
        # has to download is the fact behind a first switch that takes minutes
        # (card-407).
        self.model_state = tk.Label(f, text="", font=("Segoe UI", 9),
                                    fg=DIM, bg=BG, wraplength=self._px(400),
                                    justify="left", anchor="w")
        self._full(f, self.model_state)
        self._update_model_desc()
        self.v_model.trace_add("write", lambda *a: self._update_model_desc())
        self.v_keep = tk.BooleanVar(value=bool(c.get("model_keep_old", True)))
        self._bind(f, self.v_keep, self.tr("model.keep"))
        self.model_folders = model_folders.normalize(c.get("model_folders"))
        self._head(f, self.tr("model.local_g"))
        self._note(f, self.tr("model.local_note"))
        self.folder_list = tk.Listbox(f, height=4, width=46, bg=FIELD_BG,
                                      fg=FG, relief="flat",
                                      highlightthickness=0,
                                      selectbackground="#2E86DE",
                                      exportselection=False,
                                      font=("Segoe UI", 9))
        self._full(f, self.folder_list)
        folder_btns = tk.Frame(f, bg=BG)
        for text, command in (
                (self.tr("model.folder_add"), self._add_model_folder),
                (self.tr("model.folder_use"), self._use_model_folder),
                (self.tr("model.folder_remove"), self._remove_model_folder),
                (self.tr("model.folder_builtin"), self._use_builtin_model)):
            tk.Button(folder_btns, text=text, command=command, bg="#22262E",
                      fg=FG, relief="flat", activebackground="#2A2F38",
                      activeforeground=FG, cursor="hand2").pack(
                          side="left", padx=(0, 6))
        self._full(f, folder_btns)
        self.model_folder_status = tk.Label(
            f, text="", font=("Segoe UI", 9), fg="#9FE0A8", bg=BG,
            wraplength=self._px(420), justify="left", anchor="w")
        self._full(f, self.model_folder_status)
        self._refresh_model_folders()
        self.model_status = tk.Label(f, text="", font=("Segoe UI", 9),
                                     fg="#9FE0A8", bg=BG, wraplength=self._px(420),
                                     justify="left", anchor="w")
        self._full(f, self.model_status)
        self._build_model_update_block(f)

    def _gigaam_model_ids(self):
        """The GigaAM checkpoints this product offers (``asr_gigaam.MODELS``)."""
        try:
            import asr_gigaam
        except Exception as e:  # noqa: BLE001 - the tab still builds without it
            self.log.debug("GigaAM checkpoints: %s", e)
            return ["v4_rnnt", "v4_ctc"]
        return [str(name) for name in asr_gigaam.MODELS]

    def _gigaam_label(self, code):
        """The localized label for a stored checkpoint id."""
        for label, value in self._gigaam_by_name.items():
            if value == code:
                return label
        if self._gigaam_by_name:
            return next(iter(self._gigaam_by_name))
        return str(code)

    def _build_gigaam_block(self, f):
        """GigaAM's active checkpoint: its name, state and availability.

        The choice lives in the GigaAM dropdown above (card-457); this block
        only names the checkpoint the config holds and whether its weights
        are here, so both engines show one chooser in one place.
        """
        self._head(f, self.tr("settings.gigaam_g"))
        self._gigaam_by_name = {
            self.tr("gigaam.model." + name): name
            for name in self._gigaam_model_ids()
        }
        self.gigaam_name = tk.Label(f, text="", font=("Segoe UI", 10),
                                    fg=FG, bg=BG, anchor="w",
                                    wraplength=self._px(400), justify="left")
        self._full(f, self.gigaam_name)
        self._note(f, self.tr("settings.note_gigaam_model"))
        self.v_gigaam = tk.StringVar(value="")
        self.gigaam_state = tk.Label(f, text="", font=("Segoe UI", 9),
                                     fg=DIM, bg=BG, wraplength=self._px(400),
                                     justify="left", anchor="w")
        self._full(f, self.gigaam_state)
        self._gigaam_drawn = self._gigaam_ckpt()
        self._refresh_gigaam_row()

    def _refresh_gigaam_row(self):
        """The active checkpoint's name and state follow the config."""
        if not hasattr(self, "gigaam_name"):
            return
        raw = self.cfg.get("gigaam_model")
        if "gigaam_model" in self.cfg and not str(raw or "").strip():
            name = ""
            state = self.tr("settings.gigaam_not_selected")
        else:
            pinned = str(raw or DEFAULTS["gigaam_model"])
            name = self._gigaam_label(pinned)
            state = self.tr(model_state_key(pinned, engine_catalog.GIGAAM))
        with contextlib.suppress(tk.TclError):
            self.gigaam_name.configure(text=name)
            if self.v_gigaam.get() != name:
                self.v_gigaam.set(name)
            self.gigaam_state.configure(text=state)

    def _sync_lang_button(self):
        """The menubutton shows the chosen language; the trace keeps it live."""
        if not hasattr(self, "lang_button"):
            return
        with contextlib.suppress(tk.TclError):
            self.lang_button.configure(text=self.v_lang.get())

    def _lang_code(self):
        """The language code the row means; an unknown label keeps the config's."""
        return self._lang_by_name.get(self.v_lang.get(),
                                      self.cfg.get("language", "en"))

    def _build_lang_menu(self):
        """Fill the language menu with exactly the checkpoint's set.

        GigaAM lists the languages of the chosen checkpoint — twenty-one on
        Multilingual-v2, two on v4 (card-433): the global ``LANGS`` frame
        would hide tags the API already accepts. Whisper keeps ``LANGS``.
        A pinned language outside the drawn set stays visible and disabled
        with its reason: a checkpoint switch never erases it silently.
        """
        if not hasattr(self, "lang_menu"):
            return
        self.lang_menu.delete(0, "end")
        gigaam = self._engine_code() == engine_catalog.GIGAAM
        model = self._gigaam_ckpt()
        codes = (list(engine_catalog.gigaam_languages(model)) if gigaam
                 else list(LANGS))
        current = self._lang_code()
        if gigaam and current and current not in codes:
            codes.append(current)
        for code in codes:
            display = LANG_NAMES.get(code, code)
            if engine_catalog.supports_language(self._engine_code(), code,
                                                model):
                mark = "\u2022  " if code == current else ""
                self.lang_menu.add_command(
                    label=mark + display,
                    command=lambda c=code: self._pick_language(c))
            else:
                self.lang_menu.add_command(
                    label=display + " \u2014 " + self.tr("settings.lang_blocked"),
                    state="disabled", foreground=DIM)
        self._refresh_lang_note()
        self._gigaam_drawn = model

    def _refresh_lang_note(self):
        """The note under the language row, in the checkpoint's own words."""
        if not hasattr(self, "lang_note"):
            return
        narrow = self._engine_code() == engine_catalog.GIGAAM
        self.lang_note.configure(
            text=self.tr("settings.note_lang_gigaam") if narrow
            else self.tr("settings.note_recog"))

    def _pick_language(self, code):
        """A menu choice: only a language the live checkpoint can take.

        The check follows the chosen checkpoint, not just the engine: kk
        reaches the row on Multilingual-v2 and never on v4 (card-433).
        """
        if not engine_catalog.supports_language(self._engine_code(), code,
                                                self._gigaam_ckpt()):
            return
        self.v_lang.set(LANG_NAMES.get(code, code))
        self._build_lang_menu()

    def _sync_lang_value(self):
        """The row follows the config's language after a live engine switch."""
        display = LANG_NAMES.get(self._cfg_language(), self._cfg_language())
        if self.v_lang.get() != display:
            self.v_lang.set(display)

    def _refresh_dictation_rows(self, force=False):
        """Redraw the engine, language and GigaAM rows after a live switch.

        A switch runs in the service's own thread and may come from the tray
        as well, so the window polls instead of waiting on its own click; the
        open tab is never rebuilt, only its rows are reconfigured.
        """
        if not hasattr(self, "v_engine") or not hasattr(self, "lang_menu"):
            return
        engine = self._engine_code()
        pending = str(getattr(self, "_engine_pending", "") or "")
        svc = getattr(self, "svc", None)
        if pending and str(getattr(svc, "state", "")) == STATE_LOADING:
            engine = pending      # the load in flight, not a lie about it
        else:
            self._engine_pending = ""
        changed = force or engine != getattr(self, "_engine_drawn", None)
        self._engine_drawn = engine
        self._show_engine_model(engine)
        self._refresh_language_models()
        if not changed:
            self._refresh_gigaam_row()
            # The checkpoint can move while the engine stays GigaAM (a
            # switch here or in the tray): the language set belongs to the
            # checkpoint, so a moved one rebuilds the menu without an
            # engine change (card-433).
            if (engine == engine_catalog.GIGAAM
                    and getattr(self, "_gigaam_drawn", None)
                    != self._gigaam_ckpt()):
                self._build_lang_menu()
            return
        if str(self.v_engine.get()) != engine:
            self.v_engine.set(engine)
        self._sync_lang_value()
        for engine_id, label, enabled in self._engine_choices():
            button = self.engine_buttons.get(engine_id)
            if button is None:
                continue
            try:
                button.configure(text=label,
                                 state="normal" if enabled else "disabled")
            except tk.TclError:
                return
        self._build_lang_menu()
        self._refresh_lang_note()
        self._refresh_gigaam_row()

    def _poll_dictation_rows(self):
        """Follow a switch made here or in the tray without closing the tab."""
        try:
            if not self.win.winfo_exists():
                return
            self._refresh_dictation_rows()
            self._refresh_header_model()
        except tk.TclError:
            return
        self.win.after(600, self._poll_dictation_rows)


    # -- model revision updates (card-273) -----------------------------------
    def _build_model_update_block(self, f):
        """The revision proposal, the Update button and the manual check."""
        self._head(f, self.tr("model.update_g"))
        self.model_update_label = tk.Label(
            f, text="", font=("Segoe UI", 9, "bold"), fg="#E5C07B", bg=BG,
            wraplength=self._px(440), justify="left", anchor="w")
        self._full(f, self.model_update_label)
        row = tk.Frame(f, bg=BG)
        self.model_update_button = tk.Button(
            row, text=self.tr("model.update_now"), command=self._update_model_now,
            bg="#22262E", fg=FG, relief="flat", activebackground="#2A2F38",
            activeforeground=FG, disabledforeground=DIM, font=("Segoe UI", 9),
            padx=self._px(10), cursor="hand2")
        self.model_update_button.pack(side="left", padx=(0, 6))
        self.model_decline_button = tk.Button(
            row, text=self.tr("model.update_later"),
            command=self._decline_model_update,
            bg="#22262E", fg=FG, relief="flat", activebackground="#2A2F38",
            activeforeground=FG, disabledforeground=DIM, font=("Segoe UI", 9),
            padx=self._px(10), cursor="hand2")
        self.model_decline_button.pack(side="left", padx=(0, 6))
        self.model_check_button = tk.Button(
            row, text=self.tr("model.update_check"),
            command=self._check_model_updates,
            bg="#22262E", fg=FG, relief="flat", activebackground="#2A2F38",
            activeforeground=FG, font=("Segoe UI", 9), padx=self._px(10),
            cursor="hand2")
        self.model_check_button.pack(side="left")
        self._full(f, row)
        self.model_update_status = tk.Label(
            f, text="", font=("Segoe UI", 9), fg=DIM, bg=BG,
            wraplength=self._px(440), justify="left", anchor="w")
        self._full(f, self.model_update_status)
        self._refresh_model_update()
        self.win.after(700, self._poll_model_update)

    def _model_update_offer(self):
        svc = getattr(self, "svc", None)
        offers = getattr(svc, "pending_model_update", None) or {}
        return next(iter(offers), "")

    def _refresh_model_update(self):
        svc = getattr(self, "svc", None)
        offers = getattr(svc, "pending_model_update", None) or {}
        state = str(getattr(svc, "model_update_state", "idle") or "idle")
        model = next(iter(offers), "")
        updating = state == "updating"
        self.model_update_label.configure(
            text=self.tr("model.update_found", model=model) if model else "")
        flag = "disabled" if updating or not model else "normal"
        self.model_update_button.configure(
            state=flag,
            text=self.tr("model.updating") if updating
            else self.tr("model.update_now"))
        self.model_decline_button.configure(state=flag)
        status_key = {
            "checking": "model.update_checking",
            "latest": "model.update_latest",
            "updating": "model.update_downloading",
            "done": "model.update_done",
            "error": "model.update_failed",
        }.get(state, "")
        self.model_update_status.configure(
            text=self.tr(status_key) if status_key else "")

    def _check_model_updates(self):
        svc = getattr(self, "svc", None)
        if svc is not None:
            try:
                svc.check_model_updates_now()
            except Exception as e:
                self.log.exception("Model update check request: %s", e)
        self._refresh_model_update()

    def _update_model_now(self):
        model = self._model_update_offer()
        svc = getattr(self, "svc", None)
        if not model or svc is None:
            return
        state = str(getattr(svc, "model_update_state", "idle") or "idle")
        if state == "updating":
            return
        ok = False
        try:
            ok = bool(svc.apply_pending_model_update(model))
        except Exception as e:
            self.log.exception("Model update request: %s", e)
        self._refresh_model_update()
        if not ok:
            self.model_update_status.configure(text=self.tr("model.update_busy"))

    def _decline_model_update(self):
        model = self._model_update_offer()
        svc = getattr(self, "svc", None)
        if not model or svc is None:
            return
        try:
            svc.decline_pending_model_update(model)
        except Exception as e:
            self.log.exception("Model update decline: %s", e)
        self._refresh_model_update()

    def _poll_model_update(self):
        try:
            if not self.win.winfo_exists():
                return
            self._refresh_model_update()
        except tk.TclError:
            return
        self.win.after(700, self._poll_model_update)



    # -- local model folders (card-264) --------------------------------------
    def _folder_state(self, problem):
        """The localized validity mark for a folder problem code."""
        if problem is None:
            return self.tr("model.folder_valid")
        if problem == "missing_model_bin":
            return self.tr("model.folder_missing_bin")
        if problem == "not_a_folder":
            return self.tr("model.folder_missing_dir")
        return self.tr("model.folder_invalid")

    def _refresh_model_folders(self, select=None):
        """Redraw the folder list: name, path, validity, current mark.

        Validity is computed here, every time the list is drawn, so a folder
        that lost its model.bin turns invalid instead of keeping a mark.
        """
        self.folder_list.delete(0, "end")
        current = str(self.cfg.get("model") or "")
        for entry in self.model_folders:
            state = self._folder_state(
                model_folders.folder_problem(entry["path"]))
            mark = ""
            if model_folders.is_current(current, entry["path"]):
                mark = self.tr("model.folder_current")
            self.folder_list.insert("end", self.tr(
                "model.folder_row", name=entry["name"], path=entry["path"],
                state=state, current=mark))
        if select is not None and 0 <= select < len(self.model_folders):
            self.folder_list.selection_set(select)
            self.folder_list.see(select)

    def _selected_model_folder(self):
        """The index under the folder list's cursor, or None with a hint."""
        selected = self.folder_list.curselection()
        if not selected:
            self.model_folder_status.configure(
                text=self.tr("model.folder_select"))
            return None
        index = int(selected[0])
        if not 0 <= index < len(self.model_folders):
            return None
        return index

    def _add_model_folder(self):
        """Pick a directory; a folder without model.bin is refused, not added."""
        path = filedialog.askdirectory(
            parent=self.win, title=self.tr("model.folder_add"))
        if not path:
            return
        path = model_folders.absolute(path)
        problem = model_folders.folder_problem(path)
        if problem:
            self.model_folder_status.configure(text=self.tr(
                "model.folder_bad", path=path,
                reason=self._folder_state(problem)))
            return
        if any(model_folders.same_path(entry["path"], path)
               for entry in self.model_folders):
            self.model_folder_status.configure(
                text=self.tr("model.folder_dup", path=path))
            return
        if len(self.model_folders) >= model_folders.MAX_MODEL_FOLDERS:
            self.model_folder_status.configure(text=self.tr(
                "model.folder_limit", n=model_folders.MAX_MODEL_FOLDERS))
            return
        name = model_folders.name_for(path)
        self.model_folders.append({"name": name, "path": path})
        self._refresh_model_folders(select=len(self.model_folders) - 1)
        self.model_folder_status.configure(
            text=self.tr("model.folder_added", name=name))

    def _use_model_folder(self):
        """Switch to the selected folder through the one existing flow.

        The folder is checked before anything is applied: a row that lost its
        model.bin never becomes current, so the model in use stays as it was.
        Save applies the settings and starts the switch with its progress.
        """
        index = self._selected_model_folder()
        if index is None:
            return
        entry = self.model_folders[index]
        problem = model_folders.folder_problem(entry["path"])
        if problem:
            self.model_folder_status.configure(text=self.tr(
                "model.folder_bad", path=entry["path"],
                reason=self._folder_state(problem)))
            return
        self.v_model.set(entry["path"])
        self._save()

    def _remove_model_folder(self):
        """Drop the record; the folder and its files are never touched."""
        index = self._selected_model_folder()
        if index is None:
            return
        entry = self.model_folders[index]
        if model_folders.is_current(self.cfg.get("model"), entry["path"]):
            self.model_folder_status.configure(
                text=self.tr("model.folder_current_keep", name=entry["name"]))
            return
        del self.model_folders[index]
        self._refresh_model_folders()
        self.model_folder_status.configure(text=self.tr(
            "model.folder_removed", name=entry["name"], path=entry["path"]))

    def _use_builtin_model(self):
        """Select a catalog model again; a local folder stops being current."""
        name = str(self.v_model.get() or "")
        if name in MODELS:
            self.model_folder_status.configure(
                text=self.tr("model.folder_builtin_already", name=name))
            return
        self.v_model.set(DEFAULT_MODEL)
        self._save()


    def _quality_label(self, code):
        """The localized preset label for a stored code; unknown -> normal."""
        for label, value in self._quality_by_name.items():
            if value == code:
                return label
        return self.tr("settings.quality_normal")


    def _quality_code(self):
        """The preset code Save writes; an unknown label reads as normal."""
        return self._quality_by_name.get(
            self.v_quality.get(), DEFAULTS["quality_preset"])


    def _build_dictionary_tab(self, f):
        c = self.cfg
        self._pane_heading(f, "tabs.dictionary", "settings.sub_dictionary")
        # -- tab: dictionary -----------------------------------------------------
        self.dictionary = dictionary.normalize(c.get("dictionary"))
        self._head(f, self.tr("dictionary.g"))
        self._note(f, self.tr("dictionary.note"))
        self.dic_list = tk.Listbox(f, height=6, width=46, bg=FIELD_BG,
                                   fg=FG, relief="flat", highlightthickness=0,
                                   selectbackground="#2E86DE",
                                   font=("Segoe UI", 9))
        self._full(f, self.dic_list)
        self.v_dic_from = tk.StringVar(value="")
        self.v_dic_to = tk.StringVar(value="")
        self._row(f, self.tr("dictionary.from"),
            tk.Entry(f, textvariable=self.v_dic_from, width=26,
                     bg=FIELD_BG, fg=FG, insertbackground=FG, relief="flat"))
        self._row(f, self.tr("dictionary.to"),
            tk.Entry(f, textvariable=self.v_dic_to, width=26,
                     bg=FIELD_BG, fg=FG, insertbackground=FG, relief="flat"))
        dic_btns = tk.Frame(f, bg=BG)
        for text, command in (
                (self.tr("dictionary.add"), self._add_entry),
                (self.tr("dictionary.remove"), self._remove_entry),
                (self.tr("dictionary.import"), self._import_entries),
                (self.tr("dictionary.export"), self._export_entries)):
            tk.Button(dic_btns, text=text, command=command, bg="#22262E",
                      fg=FG, relief="flat", activebackground="#2A2F38",
                      activeforeground=FG, cursor="hand2").pack(
                          side="left", padx=(0, 6))
        self._full(f, dic_btns)
        preview_row = tk.Frame(f, bg=BG)
        tk.Button(preview_row, text=self.tr("dictionary.preview"),
                  command=self._preview, bg="#22262E", fg=FG, relief="flat",
                  activebackground="#2A2F38", activeforeground=FG,
                  cursor="hand2").pack(side="left")
        self.v_dic_sample = tk.StringVar(value="")
        tk.Entry(preview_row, textvariable=self.v_dic_sample, width=30,
                 bg=FIELD_BG, fg=FG, insertbackground=FG,
                 relief="flat").pack(side="left", padx=(8, 0))
        self._full(f, preview_row)
        self._head(f, self.tr("dictionary.frequent"))
        self._note(f, self.tr("dictionary.frequent_note"))
        self.sug_list = tk.Listbox(f, height=4, width=46, bg=FIELD_BG,
                                   fg=FG, relief="flat", highlightthickness=0,
                                   selectbackground="#2E86DE",
                                   font=("Segoe UI", 9))
        self._full(f, self.sug_list)
        sug_btns = tk.Frame(f, bg=BG)
        tk.Button(sug_btns, text=self.tr("dictionary.frequent_add"),
                  command=self._add_suggestion, bg="#22262E", fg=FG,
                  relief="flat", activebackground="#2A2F38",
                  activeforeground=FG, cursor="hand2").pack(side="left")
        self._full(f, sug_btns)
        self.dic_status = tk.Label(f, text="", font=("Segoe UI", 9),
                                   fg="#9FE0A8", bg=BG, wraplength=self._px(420),
                                   justify="left", anchor="w")
        self._full(f, self.dic_status)
        self._refresh_dictionary()
        self._refresh_suggestions()
        self._build_profiles_section(f)


    def _build_profiles_section(self, f):
        """By-app profiles: their own terms and snippets per window (F14)."""
        self._head(f, self.tr("profiles.g"))
        self._note(f, self.tr("profiles.note"))
        self.app_profiles = normalize_app_profiles(
            self.cfg.get("app_profiles"))
        self.profile_list = tk.Listbox(f, height=5, width=46, bg=FIELD_BG,
                                       fg=FG, relief="flat",
                                       highlightthickness=0,
                                       selectbackground="#2E86DE",
                                       exportselection=False,
                                       font=("Segoe UI", 9))
        self._full(f, self.profile_list)
        self.profile_list.bind("<<ListboxSelect>>", self._load_profile)
        self.v_profile_name = tk.StringVar(value="")
        self.v_profile_process = tk.StringVar(value="")
        self.v_profile_window = tk.StringVar(value="")
        for key, var in (("profiles.name", self.v_profile_name),
                         ("profiles.process", self.v_profile_process),
                         ("profiles.window", self.v_profile_window)):
            self._row(f, self.tr(key),
                tk.Entry(f, textvariable=var, width=26, bg=FIELD_BG,
                         fg=FG, insertbackground=FG, relief="flat"))
        self.profile_status = tk.Label(f, text="", font=("Segoe UI", 9),
                                       fg="#9FE0A8", bg=BG,
                                       wraplength=self._px(420),
                                       justify="left", anchor="w")
        profile_btns = tk.Frame(f, bg=BG)
        for text, command in (
                (self.tr("profiles.add"), self._add_profile),
                (self.tr("profiles.apply"), self._apply_profile),
                (self.tr("profiles.remove"), self._remove_profile)):
            tk.Button(profile_btns, text=text, command=command, bg="#22262E",
                      fg=FG, relief="flat", activebackground="#2A2F38",
                      activeforeground=FG, cursor="hand2").pack(
                          side="left", padx=(0, 6))
        self._full(f, profile_btns)
        self._full(f, self.profile_status)

        self._head(f, self.tr("profiles.terms"))
        self.profile_term_list = tk.Listbox(
            f, height=4, width=46, bg=FIELD_BG, fg=FG, relief="flat",
            highlightthickness=0, selectbackground="#2E86DE",
            exportselection=False, font=("Segoe UI", 9))
        self._full(f, self.profile_term_list)
        self.v_profile_from = tk.StringVar(value="")
        self.v_profile_to = tk.StringVar(value="")
        for key, var in (("dictionary.from", self.v_profile_from),
                         ("dictionary.to", self.v_profile_to)):
            self._row(f, self.tr(key),
                tk.Entry(f, textvariable=var, width=26, bg=FIELD_BG,
                         fg=FG, insertbackground=FG, relief="flat"))
        term_btns = tk.Frame(f, bg=BG)
        for text, command in (
                (self.tr("dictionary.add"), self._add_profile_term),
                (self.tr("dictionary.remove"), self._remove_profile_term)):
            tk.Button(term_btns, text=text, command=command, bg="#22262E",
                      fg=FG, relief="flat", activebackground="#2A2F38",
                      activeforeground=FG, cursor="hand2").pack(
                          side="left", padx=(0, 6))
        self._full(f, term_btns)
        self.profile_term_status = tk.Label(
            f, text="", font=("Segoe UI", 9), fg="#9FE0A8", bg=BG,
            wraplength=self._px(420), justify="left", anchor="w")
        self._full(f, self.profile_term_status)

        self._head(f, self.tr("profiles.snippets"))
        self.profile_snippet_list = tk.Listbox(
            f, height=4, width=46, bg=FIELD_BG, fg=FG, relief="flat",
            highlightthickness=0, selectbackground="#2E86DE",
            exportselection=False, font=("Segoe UI", 9))
        self._full(f, self.profile_snippet_list)
        self.v_profile_trigger = tk.StringVar(value="")
        self.v_profile_text = tk.StringVar(value="")
        for key, var in (("snippets.trigger", self.v_profile_trigger),
                         ("snippets.text", self.v_profile_text)):
            self._row(f, self.tr(key),
                tk.Entry(f, textvariable=var, width=26, bg=FIELD_BG,
                         fg=FG, insertbackground=FG, relief="flat"))
        snippet_btns = tk.Frame(f, bg=BG)
        for text, command in (
                (self.tr("snippets.add"), self._add_profile_snippet),
                (self.tr("snippets.remove"), self._remove_profile_snippet)):
            tk.Button(snippet_btns, text=text, command=command, bg="#22262E",
                      fg=FG, relief="flat", activebackground="#2A2F38",
                      activeforeground=FG, cursor="hand2").pack(
                          side="left", padx=(0, 6))
        self._full(f, snippet_btns)
        self.profile_snippet_status = tk.Label(
            f, text="", font=("Segoe UI", 9), fg="#9FE0A8", bg=BG,
            wraplength=self._px(420), justify="left", anchor="w")
        self._full(f, self.profile_snippet_status)
        self._refresh_profiles()


    def _build_history_tab(self, f):
        c = self.cfg
        title = tk.Label(f, text=self.tr("tabs.history"),
                         font=("Segoe UI", 15, "bold"), fg=FG, bg=BG)
        title.pack(anchor="w", padx=self._px(18),
                   pady=(self._px(18), self._px(2)))
        subtitle = tk.Label(f, text=self.tr("settings.sub_history"),
                            font=("Segoe UI", 9), fg=DIM, bg=BG)
        subtitle.pack(anchor="w", padx=self._px(18),
                      pady=(0, self._px(8)))
        self._search_index.append((self.tr("tabs.history"), "history",
                                   title, None))
        self._search_index.append((self.tr("settings.sub_history"), "history",
                                   subtitle, DIM))

        # -- bottom: history settings ---------------------------------------
        settings = tk.Frame(f, bg=FIELD_BG)
        settings.pack(side="bottom", fill="x", padx=self._px(18),
                      pady=(self._px(8), self._px(12)))
        tk.Frame(settings, bg=LINE, height=self._px(1)).pack(fill="x")
        self.v_history = tk.BooleanVar(value=bool(c.get("history", False)))
        self.v_history_app = tk.BooleanVar(
            value=bool(c.get("history_app", False)))
        for var, text in ((self.v_history, self.tr("history.enable")),
                          (self.v_history_app, self.tr("history.app"))):
            row = tk.Frame(settings, bg=FIELD_BG)
            row.pack(fill="x", padx=self._px(10), pady=(self._px(8), 0))
            label = tk.Label(row, text=text, font=("Segoe UI", 10), fg=FG,
                             bg=FIELD_BG, anchor="w", cursor="hand2",
                             justify="left")
            label.pack(side="left", fill="x", expand=True)
            toggle = _Toggle(row, var, self._px)
            toggle.pack(side="right")
            label.bind("<Button-1>", toggle.invoke)
            self._search_index.append((text, "history", label, FG))
        note = tk.Label(settings, text=self.tr("history.note",
                                               n=history.MAX_RECORDS),
                        font=("Segoe UI", 8), fg=DIM, bg=FIELD_BG,
                        anchor="w", justify="left")
        note.pack(fill="x", padx=self._px(10),
                  pady=(self._px(6), self._px(8)))
        self._auto_wrap(note, 760)

        # -- status line, above the settings strip ---------------------------
        status_row = tk.Frame(f, bg=BG)
        status_row.pack(side="bottom", fill="x", padx=self._px(18),
                        pady=(0, self._px(2)))
        self.his_status = tk.Label(status_row, text="", font=("Segoe UI", 9),
                                   fg="#9FE0A8", bg=BG, anchor="w",
                                   justify="left")
        self.his_status.pack(side="left", fill="x", expand=True)
        # The wider pass runs in the background; this bar is the window's
        # only visible sign of it until the row is redrawn.
        self._his_progress = ttk.Progressbar(
            status_row, mode="indeterminate", length=self._px(140),
            style="Vibe.Horizontal.TProgressbar")

        # -- top: search + refresh ------------------------------------------
        tools = tk.Frame(f, bg=BG)
        tools.pack(fill="x", padx=self._px(18), pady=(0, self._px(4)))
        tk.Label(tools, text=self.tr("history.search"), font=("Segoe UI", 9),
                 fg=DIM, bg=BG).pack(side="left")
        self.v_history_search = tk.StringVar(value="")
        self.his_search = tk.Entry(
            tools, textvariable=self.v_history_search, width=24,
            bg=FIELD_BG, fg=FG, insertbackground=FG, relief="flat",
            highlightthickness=1, highlightbackground="#3A4048",
            highlightcolor=ACCENT)
        self.his_search.pack(side="left", padx=(self._px(8), 0),
                             ipady=self._px(2))
        self.his_search.bind("<KeyRelease>",
                             lambda _e: self._refresh_history())
        refresh = tk.Button(
            tools, text=self.tr("history.refresh"),
            command=self._refresh_history, bg=FIELD_BG, fg=FG,
            relief="flat", activebackground="#2A2F38",
            activeforeground=FG, cursor="hand2", padx=self._px(8))
        refresh.pack(side="right")
        self._his_buttons = {"refresh": refresh}
        self._retry_busy = False
        self._retry_outcome = None
        self._retry_ts = 0.0

        # -- filters: application, date, direction ---------------------------
        filters = tk.Frame(f, bg=BG)
        filters.pack(fill="x", padx=self._px(18), pady=(0, self._px(4)))
        self._his_filter_maps = {}
        for key, caption, width, choices in (
                ("app", "history.filter_app", 16,
                 [(self.tr("history.filter_all"), "")]),
                ("date", "history.filter_date", 12,
                 [(self.tr("history.filter_all"), 0),
                  (self.tr("history.filter_today"), 1),
                  (self.tr("history.filter_7"), 7),
                  (self.tr("history.filter_30"), 30)]),
                ("way", "history.filter_way", 13,
                 [(self.tr("history.filter_all"), ""),
                  (self.tr("history.filter_insert"), "insert"),
                  (self.tr("history.filter_copy"), "copy")])):
            tk.Label(filters, text=self.tr(caption), font=("Segoe UI", 9),
                     fg=DIM, bg=BG).pack(side="left")
            combo = ttk.Combobox(
                filters, state="readonly", width=width,
                values=[label for label, _value in choices],
                style="Vibe.TCombobox")
            combo.set(choices[0][0])
            combo.pack(side="left", padx=(self._px(6), self._px(14)),
                       ipady=self._px(1))
            combo.bind("<<ComboboxSelected>>",
                       lambda _e: self._refresh_history())
            self._his_filter_maps[key] = (combo, dict(choices))

        # -- actions ---------------------------------------------------------
        actions = tk.Frame(f, bg=BG)
        actions.pack(fill="x", padx=self._px(18), pady=(0, self._px(2)))
        for key, text, command in (
                ("copy", "history.copy", self._copy_selected),
                ("paste", "history.paste_again", self._paste_again_selected),
                ("retry", "history.retry", self._retranscribe_selected),
                ("dict", "history.to_dictionary", self._pair_from_selected),
                ("delete", "history.delete", self._delete_selected),
                ("clear", "history.clear", self._clear_history)):
            button = tk.Button(actions, text=self.tr(text), command=command,
                               bg="#22262E", fg=FG, relief="flat",
                               activebackground="#2A2F38",
                               activeforeground=FG, cursor="hand2",
                               padx=self._px(6))
            button.pack(side="left", padx=(0, self._px(6)))
            self._his_buttons[key] = button
        # A disabled button still receives Enter/Leave, so the reason a
        # record cannot be recognized again is attached to the button.
        self._retry_hint = Hint(self._his_buttons["retry"], self._px)
        for key, text, command in (
                ("undo", "history.undo", self._undo_last),
                ("restore", "history.restore", self._restore_clipboard)):
            button = tk.Button(actions, text=self.tr(text), command=command,
                               bg="#22262E", fg=FG, relief="flat",
                               activebackground="#2A2F38",
                               activeforeground=FG, cursor="hand2",
                               padx=self._px(6))
            button.pack(side="right", padx=(self._px(6), 0))
            self._his_buttons[key] = button

        # -- table -----------------------------------------------------------
        table_host = tk.Frame(f, bg=BG)
        table_host.pack(fill="both", expand=True, padx=self._px(18),
                        pady=(self._px(4), 0))
        columns = ("when", "chars", "app", "text")
        self.his_tree = ttk.Treeview(
            table_host, columns=columns, show="headings", height=16,
            style="Vibe.Treeview", selectmode="extended")
        for column, key, width, anchor in (
                ("when", "history.col_when", 120, "w"),
                ("chars", "history.col_chars", 55, "e"),
                ("app", "history.col_app", 130, "w"),
                ("text", "history.col_text", 420, "w")):
            self.his_tree.heading(column, text=self.tr(key), anchor=anchor)
            self.his_tree.column(
                column, width=self._px(width), minwidth=self._px(45),
                stretch=(column == "text"), anchor=anchor)
        self.his_tree.tag_configure("odd", background=BG, foreground=FG)
        self.his_tree.tag_configure("even", background="#1B1E24",
                                    foreground=FG)
        bar = ttk.Scrollbar(table_host, orient="vertical",
                            style="Vibe.Vertical.TScrollbar",
                            command=self.his_tree.yview)
        self.his_tree.configure(yscrollcommand=bar.set)
        self.his_tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.his_tree.bind("<<TreeviewSelect>>",
                           lambda _e: self._sync_history_actions())
        self.his_tree.bind("<Delete>", lambda _e: self._delete_selected())
        self.his_tree.bind("<Control-a>", self._select_all_history)
        self.his_tree.bind("<Double-1>", lambda _e: self._copy_selected())
        self.his_tree.bind("<MouseWheel>", self._wheel_history)

        self.v_history.trace_add("write",
                                 lambda *_a: self._refresh_history())
        self._history_items = []
        self._refresh_history()


    def _build_look_tab(self, f):
        c = self.cfg
        self._pane_heading(f, "tabs.look", "settings.sub_look")
        # -- tab: appearance ---------------------------------------------------
        self._head(f, self.tr("settings.g_panel"))
        self.v_alpha = tk.DoubleVar(value=float(c.get("hud_alpha", 0.94)))
        self._row(f, self.tr("settings.alpha"),
            self._scale(f, 0.4, 1.0, 0.05, self.v_alpha,
                  command=lambda v: self.svc.live.__setitem__("alpha", float(v))))
        self._note(f, self.tr("settings.note_alpha"))
        self.v_autogrow = tk.BooleanVar(value=bool(c.get("hud_autogrow", True)))
        self._bind(f, self.v_autogrow, self.tr("settings.autogrow"))
        self.v_hud = tk.BooleanVar(value=bool(c.get("hud", True)))
        self._bind(f, self.v_hud, self.tr("settings.show_panel"))


    def _build_system_tab(self, f):
        c = self.cfg
        self._pane_heading(f, "tabs.system", "settings.sub_system")
        # -- tab: system -------------------------------------------------------
        self._head(f, self.tr("settings.g_paste"))
        self.v_paste = tk.StringVar(value=c.get("paste_method", "shift_insert"))
        self._row(f, self.tr("settings.paste"),
            self._opt(f, self.v_paste, ("shift_insert", "ctrl_v"), width=16))
        self.v_restore = tk.BooleanVar(value=bool(c.get("restore_clipboard", True)))
        self._bind(f, self.v_restore, self.tr("settings.restore"))
        self.v_confirm = tk.BooleanVar(
            value=bool(c.get("confirm_focus_change", True)))
        self._bind(f, self.v_confirm, self.tr("settings.confirm_focus"))
        self.v_exclude = tk.BooleanVar(
            value=bool(c.get("clipboard_exclude_history", True)))
        self._bind(f, self.v_exclude, self.tr("settings.exclude_history"))
        self._note(f, self.tr("settings.note_exclude_history"))
        self.v_notify_text = tk.BooleanVar(
            value=bool(c.get("notify_text", False)))
        self._bind(f, self.v_notify_text, self.tr("settings.notify_text"))
        self._head(f, self.tr("sys.g_startup"))
        self.v_autostart = tk.BooleanVar(value=bool(c.get("autostart", True)))
        self._bind(f, self.v_autostart, self.tr("settings.autostart_w"))
        btn_setup = tk.Button(f, text=self.tr("settings.onboarding"),
                              command=self.svc.open_onboarding, width=22,
                              bg="#22262E", fg=FG, relief="flat",
                              activebackground="#2A2F38", cursor="hand2")
        self._full(f, btn_setup)
        btn_diag = tk.Button(f, text=self.tr("doctor.button"),
                             command=self._open_doctor, width=22,
                             bg="#22262E", fg=FG, relief="flat",
                             activebackground="#2A2F38", cursor="hand2")
        self._full(f, btn_diag)
        self._head(f, self.tr("settings.g_voice_forms"))
        self.v_http = tk.BooleanVar(value=bool(c.get("http_api", False)))
        self._bind(f, self.v_http, self.tr("settings.http_api"))
        api_port = self._ai_actual_port()
        self._ai_http_note = self._note(
            f, self.tr("settings.note_http_api", port=api_port))
        self._head(f, self.tr("settings.g_ai"))
        self._ai_endpoint_note = self._note(
            f, self.tr("settings.note_ai_endpoint",
                       endpoint=connect.endpoint(api_port)))
        self._ai_engines_note = self._note(
            f, self.tr("settings.note_ai_engines",
                       engines=self._ai_engines_text(api_port)))
        mcp_cmd = connect.mcp_command(INSTALL_DIR)
        self._note(f, self.tr("settings.note_ai_mcp", command=mcp_cmd))
        # Both condition notes are always built so Save can show or hide them
        # in place: the token is minted by apply_settings and the API switch
        # can flip here, and a grid row empty of widgets takes no space.
        self._ai_off_note = self._note(f, self.tr("settings.ai_off"))
        self._ai_no_key_note = self._note(f, self.tr("settings.ai_no_key"))
        if bool(c.get("http_api", False)):
            self._ai_off_note.grid_remove()
        if str(c.get("http_token") or "").strip():
            self._ai_no_key_note.grid_remove()
        self.ai_status = tk.Label(f, text="", font=("Segoe UI", 9),
                                  fg="#9FE0A8", bg=BG, anchor="w")
        self._full(f, self.ai_status)
        for text_key, action in (
            ("settings.copy_endpoint",
             lambda: self._copy_api(connect.endpoint(self._ai_actual_port()))),
            ("settings.copy_token",
             lambda: self._copy_api(str(self.cfg.get("http_token") or ""))),
        ):
            button = tk.Button(f, text=self.tr(text_key), command=action,
                               width=24, bg="#22262E", fg=FG, relief="flat",
                               activebackground="#2A2F38", cursor="hand2")
            self._full(f, button)
        self._ai_copy_button = tk.Button(
            f, text=self.tr("settings.copy_ai"),
            command=lambda: self._copy_api(self._ai_instruction()),
            width=28, bg=ACCENT, fg="white", relief="flat",
            activebackground="#1B6EC2", activeforeground="white",
            font=("Segoe UI", 10, "bold"), cursor="hand2")
        self._full(f, self._ai_copy_button)
        self._head(f, self.tr("settings.g_hook"))
        self.v_hook = tk.StringVar(value=str(c.get("hook_command", "")))
        self._row(f, self.tr("settings.hook_command"),
            tk.Entry(f, textvariable=self.v_hook, width=24,
                     bg=FIELD_BG, fg=FG, insertbackground=FG, relief="flat"))
        self.v_hook_timeout = tk.IntVar(
            value=int(c.get("hook_timeout_s", 5)))
        self._row(f, self.tr("settings.hook_timeout"),
                  self._scale(f, 1, 30, 1, self.v_hook_timeout))
        self._note(f, self.tr("settings.note_hook"))
        self._head(f, self.tr("updates.g"))
        self.v_upd = tk.BooleanVar(value=bool(c.get("update_check", True)))
        self._bind(f, self.v_upd, self.tr("updates.auto"))
        self.v_upd_auto = tk.BooleanVar(
            value=c.get("auto_update") == "auto")
        self._bind(f, self.v_upd_auto, self.tr("updates.install_auto"))
        self.v_upd_h = tk.IntVar(value=int(c.get("update_interval_h", 2)))
        self._row(f, self.tr("updates.interval"), self._scale(f, 1, 24, 1, self.v_upd_h))
        self.ram_lbl = tk.Label(f, text="", font=("Segoe UI", 9),
                                fg="#9FE0A8", bg=BG, anchor="w")
        self.ram_lbl.grid(row=self.rows[f], column=0, columnspan=2,
                          sticky="w", padx=self._px(16))
        self.rows[f] += 1
        self._refresh_ram()


    def _build_footer(self):
        # Packed before the expanding content: on a short window (150%
        # scaling) the sections shrink and the buttons stay visible.
        foot = self._foot = tk.Frame(self.win, bg=BG)
        foot.pack(side="bottom", fill="x", before=self._main)
        tk.Frame(foot, bg=LINE, height=self._px(1)).pack(
            fill="x", padx=self._px(18), pady=(self._px(8), 0))
        btns = tk.Frame(foot, bg=BG)
        btns.pack(fill="x", padx=self._px(18),
                  pady=(self._px(8), self._px(12)))
        tk.Button(btns, text=self.tr("settings.save"), command=self._save,
                  width=11, bg=ACCENT, fg="white", relief="flat",
                  activebackground="#1B6EC2", activeforeground="white",
                  font=("Segoe UI", 10, "bold"), cursor="hand2",
                  pady=self._px(4)).pack(side="right")
        tk.Button(btns, text=self.tr("settings.cancel"),
                  command=self.win.destroy, width=10, bg=FIELD_BG, fg=FG,
                  relief="flat", activebackground="#2A2F38",
                  activeforeground=FG, font=("Segoe UI", 10),
                  cursor="hand2", pady=self._px(4)).pack(
                      side="right", padx=(0, self._px(8)))
        tk.Button(btns, text=self.tr("settings.reset"), command=self._reset,
                  width=10, bg=FIELD_BG, fg=FG, relief="flat",
                  activebackground="#2A2F38", activeforeground=FG,
                  font=("Segoe UI", 10), cursor="hand2",
                  pady=self._px(4)).pack(side="left")
        tk.Label(btns, text=self.tr("settings.version", ver=VERSION),
                 font=("Segoe UI", 9), fg=DIM,
                 bg=BG).pack(side="left", padx=(self._px(12), 0))
        self.save_status = tk.Label(btns, text="", font=("Segoe UI", 9),
                                    fg="#9FE0A8", bg=BG)
        self.save_status.pack(side="left", padx=(self._px(12), 0))

    def _fit_to_content(self, frames):
        """Size to the tallest section once, centred and clamped to the screen."""
        self.win.update_idletasks()
        values = tuple(frames[key] for key in
                       ("record", "keys", "model", "dictionary", "snippets",
                        "history", "stats", "look", "system"))
        w = max(self._px(1060),
                self._px(214 + 1) + max(f.winfo_reqwidth() for f in values)
                + self._px(72))
        top = (self._header.winfo_reqheight()
               + self._search_row.winfo_reqheight())
        h = (max(f.winfo_reqheight() for f in values)
             + top + self._foot.winfo_reqheight() + self._px(24))
        sw = self.win.winfo_screenwidth()
        sh = self.win.winfo_screenheight()
        w, h = window_layout.fit_size(w, h, sw, sh, winfx.dpi_factor(self.win))
        x, y = window_layout.place_xy(w, h, sw, sh)
        self.win.geometry(f"{w}x{h}+{x}+{y}")

    def _bind(self, f, var, text):
        """Switch bound to var, placed in frame f; the label is clickable."""
        rows = self.rows
        rows[f] = rows.get(f, 0)
        label = tk.Label(f, text=text, justify="left", font=("Segoe UI", 10),
                         fg=FG, bg=BG, anchor="w", cursor="hand2")
        self._auto_wrap(label)
        label.grid(row=rows[f], column=0, sticky="w", padx=self._px(18),
                   pady=self._px(4))
        toggle = _Toggle(f, var, self._px)
        toggle.grid(row=rows[f], column=1, sticky="e", padx=self._px(18),
                    pady=self._px(4))
        label.bind("<Button-1>", toggle.invoke)
        rows[f] += 1
        self._search_index.append(
            (text, self._frame_key[f], label, FG))
        return var

    def select_tab(self, key):
        """Jump to a section by key (record/model/dictionary/history/look/system)."""
        self._show(key)

    # -- search, reset, inline model progress --------------------------------
    def _focus_search(self):
        """Ctrl+F: the table search on History, the settings search elsewhere."""
        if self._shown == "history" and hasattr(self, "his_search"):
            self.his_search.focus_set()
        else:
            self.search_entry.focus_set()

    def _search(self):
        """Jump to the first setting whose label contains the query."""
        query = self.v_search.get().strip().casefold()
        if not query:
            return
        for text, key, label, fg in self._search_index:
            if query in text.casefold():
                self._show(key)
                if label is not None:
                    self._flash(label, fg)
                return
        self.save_status.configure(text=self.tr("settings.search_nothing"))

    def _flash(self, label, fg):
        """Highlight a found setting for a moment, then restore its colors."""
        try:
            original_bg = label.cget("bg")
            label.configure(bg=ACCENT, fg="white")

            def _restore():
                if self.win.winfo_exists():
                    label.configure(bg=original_bg, fg=fg)
            self.win.after(1500, _restore)
        except tk.TclError:
            pass

    def _reset(self):
        """Restore option defaults; the model, dictionary and history stay.

        The by-app profile list is an option of this window and is cleared:
        Reset returns it to empty, Save applies that.
        """
        d = DEFAULTS
        self.v_silence.set(d["silence_ms"])
        self.v_source.set(self._source_display(d["audio_source"]))
        self.v_recordings_folder.set(system_recording.default_folder())
        self.v_partial.set(d["partial_every_s"])
        self.v_maxrec.set(d["max_record_s"])
        self.v_hold.set(d["hold_to_talk"])
        self.v_autostop.set(d["auto_stop"])
        self.v_beep_on.set(d["beep_on"])
        self.v_beep_off.set(d["beep_off"])
        self.v_keep.set(d["model_keep_old"])
        self.v_quality.set(self._quality_label(d["quality_preset"]))
        self.v_lang.set(LANG_NAMES.get(d["language"], d["language"]))
        self.v_ui.set("auto")
        self.v_text_rules.set(d["text_rules"])
        self.v_paste.set(d["paste_method"])
        self.v_restore.set(d["restore_clipboard"])
        self.v_confirm.set(d["confirm_focus_change"])
        self.v_exclude.set(d["clipboard_exclude_history"])
        self.v_notify_text.set(d["notify_text"])
        self.v_hud.set(d["hud"])
        self.v_alpha.set(d["hud_alpha"])
        self.v_autogrow.set(d["hud_autogrow"])
        self.v_hotkey.set(d["hotkey"])
        self.v_device.set(self._device_default)
        self.v_autostart.set(d["autostart"])
        self.v_http.set(d["http_api"])
        self.v_upd.set(d["update_check"])
        self.v_upd_auto.set(d["auto_update"] == "auto")
        self.v_upd_h.set(d["update_interval_h"])
        self.v_hook.set(d["hook_command"])
        self.v_hook_timeout.set(d["hook_timeout_s"])
        self.snippets_tab.reset()
        self._reset_profiles()
        self.save_status.configure(text=self.tr("settings.reset_done"))

    def _poll_model(self, progress):
        """Show the switch progress inside the settings window."""
        try:
            if not self.win.winfo_exists():
                return
            p = dict(progress)
            self.model_status.configure(text=phase_text(self.tr, p))
            if p.get("phase") in ("done", "error"):
                self._sync_model_after_switch()
            if p.get("phase") not in ("done", "error", "busy"):
                self.win.after(400, lambda: self._poll_model(progress))
        except tk.TclError:
            pass

    def _sync_model_after_switch(self):
        """The live value wins after a switch; a failed one names its cause.

        The switch worker puts the previous model back in the shared config
        when loading fails, so mirroring it here keeps the Active model field
        and the current mark truthful; the outcome in ``svc.live`` says which
        model stayed and why the pick did not take (card-407).
        """
        live = getattr(self.svc, "live", None) or {}
        switch = dict(live.get("model_switch") or {})
        switch["current"] = str(self.cfg.get("model") or "")
        with contextlib.suppress(tk.TclError):
            if hasattr(self, "v_model"):
                self.v_model.set(switch["current"])
            if switch and not switch.get("ok"):
                self.model_status.configure(
                    text=switch_failed_line(self.tr, switch))
            self._refresh_model_folders()
        self._refresh_language_models()

    # -- dictionary tab ------------------------------------------------------
    def _refresh_dictionary(self):
        self.dic_list.delete(0, "end")
        for entry in self.dictionary:
            line = entry["from"]
            if entry["to"]:
                line += "  ->  " + entry["to"]
            self.dic_list.insert("end", line)

    def _add_entry(self):
        entry = dictionary.normalize([{
            "from": self.v_dic_from.get(),
            "to": self.v_dic_to.get(),
        }])
        if not entry:
            self.dic_status.configure(text=self.tr("dictionary.no_from"))
            return
        self.dictionary = dictionary.normalize(self.dictionary + entry)
        self.v_dic_from.set("")
        self.v_dic_to.set("")
        self._refresh_dictionary()
        self.dic_status.configure(text="")

    def _refresh_suggestions(self):
        """Repeated draft corrections, minus the pairs already in the list."""
        if not hasattr(self, "sug_list"):
            return
        self.sug_list.delete(0, "end")
        self._suggestions = []
        known = {entry["from"].casefold() for entry in self.dictionary}
        for row in dictlearn.suggestions():
            if row["from"].casefold() in known:
                continue
            self._suggestions.append(row)
            self.sug_list.insert("end", self.tr(
                "dictionary.frequent_row", src=row["from"],
                dst=row["to"], n=row["count"]))

    def _add_suggestion(self):
        """Add a frequent correction to the dictionary - by confirmation only."""
        selected = self.sug_list.curselection() if hasattr(
            self, "sug_list") else ()
        if not selected:
            self.dic_status.configure(
                text=self.tr("dictionary.frequent_select"))
            return
        index = int(selected[0])
        if not 0 <= index < len(self._suggestions):
            return
        row = self._suggestions[index]
        # The pair joins the window draft only: the live config stays as it
        # was until Save, and unsaved dictionary edits are the merge base.
        draft = dict(self.cfg)
        draft["dictionary"] = self.dictionary
        if not dictlearn.add_pair(draft, None, row["from"], row["to"]):
            return
        self.dictionary = draft["dictionary"]
        self._refresh_dictionary()
        self._refresh_suggestions()
        self.dic_status.configure(text=self.tr(
            "dictionary.frequent_added", src=row["from"], dst=row["to"]))

    def _remove_entry(self):
        selected = self.dic_list.curselection()
        if not selected:
            return
        index = int(selected[0])
        if 0 <= index < len(self.dictionary):
            del self.dictionary[index]
            self._refresh_dictionary()

    def _import_entries(self):
        path = filedialog.askopenfilename(
            parent=self.win, title=self.tr("dictionary.import"),
            filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                imported = dictionary.from_json(f.read())
        except (OSError, ValueError) as e:
            self.log.exception("Dictionary import failed: %s", e)
            self.dic_status.configure(text=self.tr("dictionary.bad_file"))
            return
        self.dictionary = dictionary.normalize(self.dictionary + imported)
        self._refresh_dictionary()
        self.dic_status.configure(
            text=self.tr("dictionary.imported", n=len(imported)))

    def _export_entries(self):
        path = filedialog.asksaveasfilename(
            parent=self.win, title=self.tr("dictionary.export"),
            defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(dictionary.to_json(self.dictionary))
        except OSError as e:
            self.log.exception("Dictionary export failed: %s", e)
            self.dic_status.configure(text=self.tr("dictionary.bad_file"))
            return
        self.dic_status.configure(
            text=self.tr("dictionary.exported", path=os.path.basename(path)))

    def _preview(self):
        sample = self.v_dic_sample.get()
        if not sample:
            self.dic_status.configure(text=self.tr("dictionary.preview_none"))
            return
        result, count = dictionary.apply(sample, self.dictionary)
        if count:
            text = self.tr("dictionary.preview_result", text=result,
                           n=count)
        else:
            text = self.tr("dictionary.preview_same", text=result)
        self.dic_status.configure(text=text)

    # -- app profiles (card-252) ---------------------------------------------
    def _profile_fields(self):
        """The three target fields as one raw profile, cleaned on its own."""
        return {
            "name": self.v_profile_name.get(),
            "process": self.v_profile_process.get(),
            "window": self.v_profile_window.get(),
        }

    def _clear_profile_fields(self):
        for var in (self.v_profile_name, self.v_profile_process,
                    self.v_profile_window, self.v_profile_from,
                    self.v_profile_to, self.v_profile_trigger,
                    self.v_profile_text):
            var.set("")

    def _selected_profile(self):
        """The index under the profile list's cursor, or None with a hint."""
        selected = self.profile_list.curselection()
        if not selected:
            self.profile_status.configure(text=self.tr("profiles.select"))
            return None
        index = int(selected[0])
        if not 0 <= index < len(self.app_profiles):
            return None
        return index

    def _profile_name_taken(self, name, skip=None):
        key = str(name or "").strip().casefold()
        return any(profile["name"].casefold() == key
                   for index, profile in enumerate(self.app_profiles)
                   if index != skip)

    def _refresh_profiles(self, select=None):
        """Redraw the profile list; a selected row shows its own lists."""
        self.profile_list.delete(0, "end")
        for profile in self.app_profiles:
            target = " · ".join(part for part in
                               (profile.get("process"), profile.get("window"))
                               if part)
            self.profile_list.insert("end", profile["name"] + " — " + target)
        if select is not None and 0 <= select < len(self.app_profiles):
            self.profile_list.selection_set(select)
            self.profile_list.see(select)
            self._load_profile()
            return
        self._refresh_profile_lists(None)
        if not self.app_profiles:
            self.profile_status.configure(text=self.tr("profiles.empty"))

    def _load_profile(self, _event=None):
        """The selected profile fills the target fields and the two lists."""
        selected = self.profile_list.curselection()
        index = int(selected[0]) if selected else -1
        if not 0 <= index < len(self.app_profiles):
            self._refresh_profile_lists(None)
            return
        profile = self.app_profiles[index]
        self.v_profile_name.set(profile["name"])
        self.v_profile_process.set(profile["process"])
        self.v_profile_window.set(profile["window"])
        self._refresh_profile_lists(profile)

    def _refresh_profile_lists(self, profile):
        """The selected profile's own terms and snippets, in their lists."""
        self.profile_term_list.delete(0, "end")
        for entry in (profile or {}).get("dictionary") or []:
            line = entry["from"]
            if entry["to"]:
                line += "  ->  " + entry["to"]
            self.profile_term_list.insert("end", line)
        self.profile_snippet_list.delete(0, "end")
        for entry in (profile or {}).get("snippets") or []:
            text = entry["text"].replace("\n", " ")
            self.profile_snippet_list.insert(
                "end", entry["trigger"] + "  ->  " + text)

    def _add_profile(self):
        candidate = normalize_app_profiles([self._profile_fields()])
        if not candidate:
            self.profile_status.configure(text=self.tr("profiles.no_target"))
            return
        profile = candidate[0]
        if len(self.app_profiles) >= MAX_APP_PROFILES:
            self.profile_status.configure(
                text=self.tr("profiles.limit", n=MAX_APP_PROFILES))
            return
        if self._profile_name_taken(profile["name"]):
            self.profile_status.configure(
                text=self.tr("profiles.dup_name", name=profile["name"]))
            return
        self.app_profiles.append(profile)
        self._clear_profile_fields()
        self._refresh_profiles(select=len(self.app_profiles) - 1)
        self.profile_status.configure(
            text=self.tr("profiles.added", name=profile["name"]))

    def _apply_profile(self):
        """Write the target fields back to the selected profile."""
        index = self._selected_profile()
        if index is None:
            return
        candidate = normalize_app_profiles([self._profile_fields()])
        if not candidate:
            self.profile_status.configure(text=self.tr("profiles.no_target"))
            return
        profile = candidate[0]
        profile["dictionary"] = self.app_profiles[index]["dictionary"]
        profile["snippets"] = self.app_profiles[index]["snippets"]
        if self._profile_name_taken(profile["name"], skip=index):
            self.profile_status.configure(
                text=self.tr("profiles.dup_name", name=profile["name"]))
            return
        self.app_profiles[index] = profile
        self._refresh_profiles(select=index)
        self.profile_status.configure(
            text=self.tr("profiles.updated", name=profile["name"]))

    def _remove_profile(self):
        index = self._selected_profile()
        if index is None:
            return
        removed = self.app_profiles.pop(index)
        self._clear_profile_fields()
        self._refresh_profiles()
        self.profile_status.configure(
            text=self.tr("profiles.removed", name=removed["name"]))

    def _add_profile_term(self):
        index = self._selected_profile()
        if index is None:
            return
        entry = dictionary.normalize([{
            "from": self.v_profile_from.get(),
            "to": self.v_profile_to.get(),
        }])
        if not entry:
            self.profile_term_status.configure(
                text=self.tr("dictionary.no_from"))
            return
        profile = self.app_profiles[index]
        profile["dictionary"] = dictionary.normalize(
            profile["dictionary"] + entry)
        self.v_profile_from.set("")
        self.v_profile_to.set("")
        self._refresh_profile_lists(profile)
        self.profile_term_status.configure(
            text=self.tr("profiles.term_added", term=entry[0]["from"]))

    def _remove_profile_term(self):
        index = self._selected_profile()
        if index is None:
            return
        selected = self.profile_term_list.curselection()
        if not selected:
            self.profile_term_status.configure(
                text=self.tr("profiles.select_entry"))
            return
        profile = self.app_profiles[index]
        term = profile["dictionary"].pop(int(selected[0]))
        self._refresh_profile_lists(profile)
        self.profile_term_status.configure(
            text=self.tr("profiles.term_removed", term=term["from"]))

    def _add_profile_snippet(self):
        index = self._selected_profile()
        if index is None:
            return
        trigger = self.v_profile_trigger.get().strip()
        text = self.v_profile_text.get().strip()
        if not trigger:
            self.profile_snippet_status.configure(
                text=self.tr("snippets.no_trigger"))
            return
        if not text:
            self.profile_snippet_status.configure(
                text=self.tr("snippets.no_text"))
            return
        entry = snippets.normalize([{"trigger": trigger, "text": text}])
        if not entry:
            self.profile_snippet_status.configure(
                text=self.tr("snippets.same"))
            return
        profile = self.app_profiles[index]
        profile["snippets"] = snippets.normalize(
            profile["snippets"] + entry)
        self.v_profile_trigger.set("")
        self.v_profile_text.set("")
        self._refresh_profile_lists(profile)
        self.profile_snippet_status.configure(
            text=self.tr("profiles.snippet_added",
                         trigger=entry[0]["trigger"]))

    def _remove_profile_snippet(self):
        index = self._selected_profile()
        if index is None:
            return
        selected = self.profile_snippet_list.curselection()
        if not selected:
            self.profile_snippet_status.configure(
                text=self.tr("profiles.select_entry"))
            return
        profile = self.app_profiles[index]
        entry = profile["snippets"].pop(int(selected[0]))
        self._refresh_profile_lists(profile)
        self.profile_snippet_status.configure(
            text=self.tr("profiles.snippet_removed",
                         trigger=entry["trigger"]))

    def _reset_profiles(self):
        """The Reset button clears the by-app list (card-252)."""
        self.app_profiles = []
        self._clear_profile_fields()
        self._refresh_profiles()

    # -- history tab ---------------------------------------------------------
    def _history_filter_value(self, key):
        """The filter's current value: the label maps to it, never a string."""
        combo, values = self._his_filter_maps[key]
        return values.get(combo.get())

    def _sync_history_app_filter(self, items):
        """Keep the application choices in step with the stored entries."""
        combo, _values = self._his_filter_maps["app"]
        all_label = self.tr("history.filter_all")
        names = sorted({str(record.get("app") or "") for record in items
                        if record.get("app")})
        choices = {all_label: ""}
        for name in names:
            choices.setdefault(name, name)
        current = combo.get()
        combo.configure(values=list(choices))
        self._his_filter_maps["app"] = (combo, choices)
        combo.set(current if current in choices else all_label)

    def _refresh_history(self):
        try:
            items = list(self.svc.history_records())
        except Exception as e:  # noqa: BLE001 - a broken file shows as empty
            self.log.warning("History read failed: %s", e)
            items = []
        self._history_items = items
        self._sync_history_app_filter(items)
        rows = self.his_tree.get_children()
        if rows:
            self.his_tree.delete(*rows)
        if not self.v_history.get():
            self.his_status.configure(text=self.tr("history.disabled"))
            self._sync_history_actions()
            return
        query = self.v_history_search.get().strip()
        app = str(self._history_filter_value("app") or "")
        try:
            days = int(self._history_filter_value("date") or 0)
        except (TypeError, ValueError):
            days = 0
        way = str(self._history_filter_value("way") or "")
        matching = history.records_matching(items, query=query, app=app,
                                            days=days, way=way)
        keep = {id(record) for record in matching}
        shown = 0
        for index in range(len(items) - 1, -1, -1):
            record = items[index]
            if id(record) not in keep:
                continue
            stamp, chars, app_name, text = history_row(record)
            self.his_tree.insert(
                "", "end", iid=str(index),
                values=(stamp, chars, app_name or "—", text),
                tags=("odd" if shown % 2 == 0 else "even",))
            shown += 1
        if query or app or days or way:
            key = "history.found" if shown else "history.no_match"
            self.his_status.configure(
                text=self.tr(key, n=shown, total=len(items)))
        elif not items:
            self.his_status.configure(text=self.tr("history.empty"))
        else:
            self.his_status.configure(text=self.tr("history.count",
                                                   n=len(items)))
        self._sync_history_actions()

    def _sync_history_actions(self):
        has_rows = bool(self.his_tree.get_children())
        has_selection = bool(self.his_tree.selection())
        for key in ("copy", "paste", "dict", "delete"):
            self._his_buttons[key].configure(
                state="normal" if has_selection else "disabled")
        self._his_buttons["clear"].configure(
            state="normal" if has_rows and self.v_history.get()
            else "disabled")
        picked = self._selected_indexes()
        record = (self._history_items[picked[0]]
                  if len(picked) == 1 and picked[0] < len(self._history_items)
                  else None)
        path = self._history_retry_path(record)
        # The wider pass reads the record's own WAV: without one the button
        # is unavailable, and the hint says why instead of failing a load.
        self._his_buttons["retry"].configure(
            state="normal" if path and not self._retry_busy else "disabled")
        if not picked:
            hint = "history.retry_select"
        elif len(picked) > 1:
            hint = "history.retry_one"
        elif not path:
            hint = "history.retry_no_audio"
        else:
            hint = "history.retry_hint"
        self._retry_hint.text = self.tr(hint)

    def _selected_history(self):
        selected = self.his_tree.selection()
        if not selected:
            self.his_status.configure(text=self.tr("history.select_first"))
            return None
        with contextlib.suppress(ValueError, TypeError):
            index = int(selected[0])
            if 0 <= index < len(self._history_items):
                return index, self._history_items[index]
        return None

    def _selected_indexes(self):
        indexes = []
        for iid in self.his_tree.selection():
            with contextlib.suppress(ValueError, TypeError):
                index = int(iid)
                if 0 <= index < len(self._history_items):
                    indexes.append(index)
        return indexes

    # -- re-recognition of one entry (card-267) ------------------------------
    def _history_retry_path(self, record):
        """The record's WAV path while the file is really there, else "".

        The stored link alone is not enough: the cap or a hand can remove a
        file under a record that still names it, and the button's state is
        decided by what the click would really read.
        """
        if record is None:
            return ""
        try:
            path = self.svc.history.record_audio_path(record)
        except Exception:  # noqa: BLE001 - a broken entry never breaks the window
            return ""
        return path if path and os.path.isfile(path) else ""

    def _retranscribe_ready(self):
        """False while a take is being recorded, recognized or loaded."""
        state = str(getattr(self.svc, "state", "") or "")
        if state in (STATE_LOADING, STATE_RECORDING, STATE_PROCESSING,
                     STATE_UPDATING):
            self.his_status.configure(text=self.tr("history.retry_wait"))
            return False
        return True

    def _retranscribe_selected(self):
        """Run one wider pass over the selected entry's saved take.

        The pass runs in its own thread with a temporary engine, so neither
        the table nor the live engine waits on it; the window polls for the
        outcome. The entry is addressed by its epoch stamp, not by the row
        index, because a dictation may append while the pass runs.
        """
        if self._retry_busy:
            self.his_status.configure(text=self.tr("history.retry_busy"))
            return
        picked = self._selected_indexes()
        if len(picked) != 1:
            self.his_status.configure(text=self.tr("history.retry_one"))
            return
        record = self._history_items[picked[0]]
        path = self._history_retry_path(record)
        if not path:
            self.his_status.configure(text=self.tr("history.retry_no_audio"))
            self._sync_history_actions()
            return
        if not self._retranscribe_ready():
            return
        self._retry_busy = True
        self._retry_outcome = None
        self._retry_ts = float(record.get("ts") or 0.0)
        self.his_status.configure(text=self.tr("history.retry_running"))
        with contextlib.suppress(tk.TclError):
            self._his_progress.pack(side="right", padx=(self._px(6), 0))
            self._his_progress.start(12)
        self._sync_history_actions()
        try:
            threading.Thread(target=self._retranscribe_worker,
                             args=(self._retry_ts, path),
                             daemon=True).start()
        except Exception as e:  # noqa: BLE001 - a failed spawn is a notice
            self.log.warning("History retranscription did not start: %s", e)
            self._finish_retry({"ts": self._retry_ts,
                                "error": "history.retry_failed"})
            return
        self.win.after(200, self._poll_retranscribe)

    def _retranscribe_worker(self, ts, path):
        """One wide pass over this entry's take, off the Tk thread.

        The engine path is the existing one from the tray's re-recognition:
        a temporary ASR is loaded, asked for the same take and released.
        The pass itself is ``ASR.retranscribe`` (card-247: beam 10,
        temperature 0), never a second wide search written here. Only the
        engine's raw text and its confidence reading are kept: the
        dictionary, text rules, snippets and voice actions are not applied,
        the same as the tray and the draft retry.
        """
        outcome = {"ts": ts, "error": ""}
        try:
            if not os.path.isfile(path):
                outcome["error"] = "history.retry_no_audio"
                self._retry_outcome = outcome
                return
            import audio as audio_mod
            samples = audio_mod.load_wav_16k(path)
            if samples is None or len(samples) == 0:
                outcome["error"] = "history.audio_broken"
                self._retry_outcome = outcome
                return
            import asr as asr_mod
            wanted = str(self.cfg.get("model") or "")
            temp = asr_mod.ASR({**self.cfg, "model": wanted}, self.log)
            try:
                temp.load()
                text = str(temp.retranscribe(samples) or "").strip()
                confidence = retranscription_confidence(
                    getattr(temp, "last_segments", None) or [])
            finally:
                # One entry-sized pass only: the temporary weights go now.
                with contextlib.suppress(Exception):
                    temp.model = None
                gc.collect()
            if not text:
                outcome["error"] = "history.retry_no_speech"
            elif not self.svc.history.replace(ts, text, confidence=confidence):
                outcome["error"] = "history.retry_gone"
            else:
                outcome.update(text=text, chars=len(text))
                self.log.info("History entry re-recognized: %d chars",
                              len(text))
        except Exception as e:
            self.log.exception("History retranscription failed: %s", e)
            outcome["error"] = "history.retry_failed"
        self._retry_outcome = outcome

    def _poll_retranscribe(self):
        """Main thread: publish the worker's outcome and put the UI back."""
        if not self._retry_busy:
            return
        try:
            if not self.win.winfo_exists():
                return
        except tk.TclError:
            return
        outcome = self._retry_outcome
        if outcome is None:
            self.win.after(200, self._poll_retranscribe)
            return
        self._finish_retry(outcome)

    def _finish_retry(self, outcome):
        """Leave the busy state; on success redraw the row and reselect it."""
        self._retry_outcome = None
        self._retry_busy = False
        with contextlib.suppress(tk.TclError):
            self._his_progress.stop()
            self._his_progress.pack_forget()
        error = str(outcome.get("error") or "")
        if error:
            self.his_status.configure(text=self.tr(error))
            self._sync_history_actions()
            return
        self._refresh_history()
        iid = self._history_iid(outcome.get("ts"))
        if iid is not None:
            self.his_tree.selection_set(iid)
            self.his_tree.see(iid)
        self.his_status.configure(
            text=self.tr("history.retry_done",
                         n=int(outcome.get("chars") or 0)))
        self._sync_history_actions()

    def _history_iid(self, ts):
        """The row id of the entry with this stamp, when it is still shown."""
        shown = set(self.his_tree.get_children())
        try:
            wanted = float(ts or 0.0)
        except (TypeError, ValueError):
            return None
        for index in range(len(self._history_items) - 1, -1, -1):
            iid = str(index)
            if iid not in shown:
                continue
            record = self._history_items[index]
            try:
                stamp = float(record.get("ts") or 0.0)
            except (TypeError, ValueError):
                continue
            if stamp == wanted:
                return iid
        return None

    def _copy_selected(self):
        picked = self._selected_history()
        if not picked:
            return
        self.svc.history_copy(str(picked[1].get("text") or ""))
        self.his_status.configure(text=self.tr("history.copied"))

    def _paste_again_selected(self):
        picked = self._selected_history()
        if not picked:
            return
        self.svc.history_copy(str(picked[1].get("text") or ""),
                              hint="history.paste_again_hint")
        self.win.destroy()

    def _pair_from_selected(self):
        """Offer the selected entry as a dictionary pair; the entry stays."""
        picked = self._selected_history()
        if not picked:
            return
        # The dialog edits the window draft, not the live config: nothing is
        # persisted until Save, and unsaved dictionary edits survive the add.
        draft = dict(self.cfg)
        draft["dictionary"] = self.dictionary
        added = dictlearn.pair_dialog(
            self.win, self.tr, str(picked[1].get("text") or ""), draft,
            save=lambda: None)
        if not added:
            return
        self.dictionary = draft["dictionary"]
        self._refresh_dictionary()
        self._refresh_suggestions()
        self.his_status.configure(text=self.tr("history.dictionary_added"))

    def _delete_selected(self):
        indexes = self._selected_indexes()
        if not indexes:
            self.his_status.configure(text=self.tr("history.select_first"))
            return
        failed = 0
        for index in indexes:
            record = self._history_items[index]
            try:
                stamp = float(record.get("ts") or 0.0)
            except (TypeError, ValueError):
                stamp = None
            if not self.svc.history_delete(stamp):
                failed += 1
        self._refresh_history()
        removed = len(indexes) - failed
        if removed == 0:
            text = self.tr("history.delete_failed")
        elif failed:
            text = self.tr("history.deleted_partial",
                           n=removed, failed=failed)
        elif removed == 1:
            text = self.tr("history.deleted")
        else:
            text = self.tr("history.deleted_many", n=removed)
        self.his_status.configure(text=text)

    def _clear_history(self):
        if not messagebox.askyesno(self.tr("history.clear"),
                                   self.tr("history.clear_question"),
                                   parent=self.win):
            return
        ok = self.svc.history_clear()
        self._refresh_history()
        self.his_status.configure(
            text=self.tr("history.cleared" if ok else "history.clear_failed"))

    def _select_all_history(self, _event=None):
        rows = self.his_tree.get_children()
        if rows:
            self.his_tree.selection_set(rows)
        return "break"

    def _wheel_history(self, event):
        self.his_tree.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def _undo_last(self):
        self.his_status.configure(text=self.svc.undo_last())

    def _restore_clipboard(self):
        self.his_status.configure(text=self.svc.restore_last_clipboard())

    def _update_model_desc(self):
        with contextlib.suppress(Exception):
            name = self.v_model.get()
            if not str(name).strip():
                # "No Whisper model selected" (card-451): an empty config is
                # a state to name, not a model whose files could be on disk.
                self.model_desc.configure(text="")
                if hasattr(self, "model_state"):
                    self.model_state.configure(
                        text=self.tr("settings.whisper_not_selected"))
                return
            if name in MODELS:
                text = self.tr(f"models.desc.{name}")
            else:
                # A model folder or a repo id: the catalog has no blurb.
                text = self.tr("model.custom_desc", value=name)
            self.model_desc.configure(text=text)
            if hasattr(self, "model_state"):
                self.model_state.configure(text=self.tr(model_state_key(name)))

    def _open_doctor(self):
        import doctor
        doctor.show_report(self.win, self.tr, self.log)

    def _refresh_ram(self):
        try:
            if not self.win.winfo_exists():
                return
            mb = process_ram_mb()
            self.ram_lbl.configure(text=self.tr("settings.ram", mb=mb))
        except Exception as e:  # noqa: BLE001 - the window must survive any Tk failure
            self.ram_lbl.configure(text=f"RAM: {e}")
        self.win.after(1500, self._refresh_ram)

    def _set_snippets(self, entries):
        """The Snippets tab reports its list; Save writes it to config."""
        self.snippets = entries

    def _save(self):
        c = dict(self.cfg)
        old_history = bool(self.cfg.get("history", False))
        c["silence_ms"] = int(self.v_silence.get())
        c["partial_every_s"] = float(self.v_partial.get())
        c["max_record_s"] = int(self.v_maxrec.get())
        c["auto_stop"] = bool(self.v_autostop.get())
        c["audio_source"] = self._source_by_name.get(self.v_source.get(),
                                                     "microphone")
        # The writer's own rule runs here, before anything is applied: an
        # unusable folder keeps the window open with the typed values and a
        # localized error, instead of failing on the next take.
        folder = self._recordings_folder_value()
        try:
            system_recording.ensure_folder(
                folder or system_recording.default_folder())
        except system_recording.RecordingsFolderError as exc:
            self.log.warning("Recordings folder unusable: %s", exc)
            self.save_status.configure(text=self.tr(
                "settings.recording_folder_failed", path=exc.path))
            return
        c["system_recordings_dir"] = folder
        c["beep_on"] = bool(self.v_beep_on.get())
        c["beep_off"] = bool(self.v_beep_off.get())
        c["model_keep_old"] = bool(self.v_keep.get())
        c["quality_preset"] = self._quality_code()
        c["language"] = self._lang_by_name.get(
            self.v_lang.get(), self.cfg.get("language", "en"))
        c["locale"] = self._ui_by_name.get(
            self.v_ui.get(), self.cfg.get("locale", "auto"))
        c["paste_method"] = self.v_paste.get()
        c["restore_clipboard"] = bool(self.v_restore.get())
        c["confirm_focus_change"] = bool(self.v_confirm.get())
        c["clipboard_exclude_history"] = bool(self.v_exclude.get())
        c["notify_text"] = bool(self.v_notify_text.get())
        c["dictionary"] = dictionary.normalize(self.dictionary)
        c["app_profiles"] = normalize_app_profiles(self.app_profiles)
        c["model_folders"] = model_folders.normalize(self.model_folders)
        c["snippets"] = snippets.normalize(self.snippets)
        c["text_rules"] = bool(self.v_text_rules.get())
        c["hold_to_talk"] = bool(self.v_hold.get())
        c["history"] = bool(self.v_history.get())
        c["history_app"] = bool(self.v_history_app.get())
        c["hud"] = bool(self.v_hud.get())
        c["hud_alpha"] = float(self.v_alpha.get())
        c["hud_autogrow"] = bool(self.v_autogrow.get())
        hotkey = onboarding.normalize_hotkey(
            self.v_hotkey.get().strip() or c.get("hotkey", "ctrl+alt+space"))
        ok, code, _warning = onboarding.validate_hotkey(hotkey)
        if not ok:
            from tkinter import messagebox
            messagebox.showwarning(self.tr("settings.hotkey"),
                                   self.tr("onboarding.hotkey_" + code),
                                   parent=self.win)
            return
        c["hotkey"] = hotkey
        c["input_device"] = self._device_by_name.get(
            self.v_device.get(), self.v_device.get()).strip()
        c["autostart"] = bool(self.v_autostart.get())
        c["http_api"] = bool(self.v_http.get())
        c["hook_command"] = self.v_hook.get().strip()
        c["hook_timeout_s"] = int(self.v_hook_timeout.get())
        c["update_check"] = bool(self.v_upd.get())
        c["update_interval_h"] = int(self.v_upd_h.get())
        c["auto_update"] = "auto" if self.v_upd_auto.get() else "notify"
        new_model = self.v_model.get()
        model_changed = new_model != c.get("model")
        if not model_changed:
            c["model"] = self.cfg["model"]   # unchanged — write as is
        else:
            c.pop("model", None)   # the switch flow owns it; revert stays safe
        # when changed: c carries no "model" key — the switch flow owns it
        try:
            self.svc.apply_settings(c)
        except Exception as e:
            self.log.exception("Saving settings failed: %s", e)
            self.save_status.configure(text=self.tr("settings.save_failed"))
            return
        if old_history and not c["history"]:
            # Turning the history off forgets what was stored locally.
            self.svc.history_clear()
        # The window stays open: the confirmation is visible right here.
        self.save_status.configure(text=self.tr("settings.saved"))
        self._refresh_ai_block()
        # A saved language decides which engines the rows may offer.
        self._refresh_dictation_rows(force=True)
        if model_changed:
            progress = {"phase": "download", "name": new_model}
            self.model_status.configure(text=phase_text(self.tr, progress))
            self._poll_model(progress)
            self.svc.switch_model(new_model, bool(self.v_keep.get()), progress)
