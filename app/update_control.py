"""Always-visible update check in the settings header.

The header carries the running version and a check button; the result of the
last check is a slim row directly under the header, above the search field.
The control only reads ``svc.update_check_state``/``svc.update_check_tag``
and calls the service's three update methods, so a live Tk test can drive it
with a fake service without importing ``settings_window`` (that module loads
WinDLL at import time).

A running check or install spins a small arc beside the status and counts
the install's clock from ``svc.live["update_started"]`` -- the same stamp
the panel reads -- so the header never looks frozen while it works
(card-426).
"""
from __future__ import annotations

import contextlib
import time
import tkinter as tk

POLL_MS = 500
SPIN_MS = 120
SPIN_STEP = 30

IDLE = "idle"
CHECKING = "checking"
LATEST = "latest"
FOUND = "found"
APPLYING = "applying"
DEFERRED = "deferred"
SOURCE_CHECKOUT = "source_checkout"
INSTALL_FAILED = "install_failed"
INSTALLED_NO_RESTART = "installed_no_restart"

GREEN = "#9FE0A8"
RED = "#E06C75"


def format_elapsed(seconds) -> str:
    """The install clock: mm:ss, hours only when they appear."""
    total = max(0, int(seconds or 0))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class UpdateControl:
    """The check button in the header and its status row under it."""

    def __init__(self, header, *, svc, tr, px, version, bg, fg, dim,
                 field_bg, accent, before=None, row_parent=None):
        self.svc = svc
        self.tr = tr
        self.version = version
        self._px = px
        self._fg = fg
        self._dim = dim
        self._accent = accent
        self._before = before
        self._key = None
        self._spinning = False
        self._angle = 0

        self.button = tk.Button(
            header, text=tr("updates.check"), command=self.check,
            bg=field_bg, fg=fg, relief="flat", activebackground="#2A2F38",
            activeforeground=fg, disabledforeground=dim,
            font=("Segoe UI", 9), padx=px(10), pady=px(2), cursor="hand2")
        self.button.pack(side="left", padx=(px(8), 0))

        self.row = tk.Frame(row_parent or header.master, bg=bg)
        size = px(14)
        self.spinner = tk.Canvas(self.row, width=size, height=size, bg=bg,
                                 highlightthickness=0)
        self._spin_item = self.spinner.create_arc(
            px(2), px(2), size - px(2), size - px(2), start=0, extent=270,
            style="arc", outline=accent, width=px(2))
        self.status = tk.Label(self.row, text="", font=("Segoe UI", 9),
                               fg=fg, bg=bg, anchor="w")
        self.status.pack(side="left")
        self.download = tk.Button(
            self.row, text=tr("updates.download"), command=self._download,
            bg=accent, fg="white", relief="flat", activebackground="#1B6EC2",
            activeforeground="white", font=("Segoe UI", 9, "bold"),
            padx=px(10), pady=px(1), cursor="hand2")
        self.later = tk.Button(
            self.row, text=tr("updates.later"), command=self._later,
            bg=field_bg, fg=fg, relief="flat", activebackground="#2A2F38",
            activeforeground=fg, font=("Segoe UI", 9), padx=px(10),
            pady=px(1), cursor="hand2")

        self.refresh()
        self.row.after(POLL_MS, self._poll)

    # -- actions ---------------------------------------------------------
    def check(self) -> None:
        """Ask the service for a check; it sets ``checking`` synchronously."""
        with contextlib.suppress(Exception):
            self.svc.check_updates_now()
        self.refresh()

    def _download(self) -> None:
        with contextlib.suppress(Exception):
            self.svc.apply_pending_update()
        self.refresh()

    def _later(self) -> None:
        with contextlib.suppress(Exception):
            self.svc.dismiss_pending_update()
        self.refresh()

    # -- state -----------------------------------------------------------
    def refresh(self) -> None:
        """Read the service state; repaint only when something changed.

        The applying line carries a clock, so its text -- not just the state
        and tag -- decides whether the row needs a repaint.
        """
        state = str(getattr(self.svc, "update_check_state", IDLE) or IDLE)
        tag = str(getattr(self.svc, "update_check_tag", "") or "")
        text, color, actions = self._describe(state, tag)
        key = (state, tag, text)
        if key == self._key:
            return
        self._key = key
        self._paint(state, text, color, actions)

    def _paint(self, state: str, text: str, color: str, actions: bool) -> None:
        if state == IDLE:
            self._hide_row()
            self._button_idle()
            return
        self._show_row()
        self._spin(state in (CHECKING, APPLYING))
        self.status.configure(text=text, fg=color)
        if state == CHECKING:
            self.button.configure(state="disabled",
                                  text=self.tr("updates.checking"))
        elif state == APPLYING:
            self.button.configure(state="disabled",
                                  text=self.tr("updates.applying_button"))
        else:
            self._button_idle()
        if actions:
            self._show_actions()
        else:
            self._hide_actions()

    def _describe(self, state: str, tag: str) -> tuple[str, str, bool]:
        if state == CHECKING:
            return self.tr("updates.checking"), self._dim, False
        if state == LATEST:
            return self.tr("updates.latest", ver=tag), GREEN, False
        if state == FOUND:
            return self.tr("updates.available", tag=tag), self._fg, True
        if state == APPLYING:
            return self._clocked(self.tr("updates.applying", tag=tag)), \
                self._dim, False
        if state == DEFERRED:
            return self.tr("updates.deferred"), self._fg, True
        if state == SOURCE_CHECKOUT:
            return self.tr("updates.source_checkout"), self._dim, False
        if state == INSTALL_FAILED:
            return self.tr("updates.install_failed", tag=tag), RED, False
        if state == INSTALLED_NO_RESTART:
            return self.tr("updates.installed_no_restart", tag=tag), RED, False
        return self.tr("updates.failed"), RED, False

    def _clocked(self, text: str) -> str:
        """Append the install's elapsed time when the service published a stamp."""
        live = getattr(self.svc, "live", None) or {}
        try:
            started = float(live.get("update_started") or 0.0)
        except (TypeError, ValueError, AttributeError):
            started = 0.0
        if started <= 0.0:
            return text
        return f"{text}  {format_elapsed(time.monotonic() - started)}"

    def _button_idle(self) -> None:
        self.button.configure(state="normal", text=self.tr("updates.check"))

    # -- widgets ---------------------------------------------------------
    def _show_row(self) -> None:
        if self.row.winfo_manager():
            return
        options = {"fill": "x", "padx": self._px(18),
                   "pady": (self._px(4), 0)}
        if self._before is None:
            self.row.pack(**options)
        else:
            self.row.pack(before=self._before, **options)

    def _hide_row(self) -> None:
        self._spin(False)
        if self.row.winfo_manager():
            self.row.pack_forget()

    def _show_actions(self) -> None:
        if not self.download.winfo_manager():
            self.download.pack(side="right", padx=(self._px(6), 0))
        if not self.later.winfo_manager():
            self.later.pack(side="right", padx=(self._px(6), 0))

    def _hide_actions(self) -> None:
        if self.download.winfo_manager():
            self.download.pack_forget()
        if self.later.winfo_manager():
            self.later.pack_forget()

    def _spin(self, active: bool) -> None:
        """Keep one spinner loop running while the row works."""
        if active and not self._spinning:
            self._spinning = True
            self.spinner.pack(side="left", padx=(0, self._px(6)),
                              before=self.status)
            self._tick_spin()
        elif not active and self._spinning:
            self._spinning = False
            self.spinner.pack_forget()

    def _tick_spin(self) -> None:
        if not self._spinning:
            return
        self._angle = (self._angle + SPIN_STEP) % 360
        try:
            self.spinner.itemconfigure(self._spin_item, start=self._angle)
            self.spinner.after(SPIN_MS, self._tick_spin)
        except tk.TclError:
            return

    def _poll(self) -> None:
        """Poll the service state on the Tk thread; never blocks."""
        try:
            if not self.row.winfo_exists():
                return
        except tk.TclError:
            return
        with contextlib.suppress(tk.TclError):
            self.refresh()
        try:
            self.row.after(POLL_MS, self._poll)
        except tk.TclError:
            return
