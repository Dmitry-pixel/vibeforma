"""HUD update button: the install clock, the dimmed button and the argv.

The install view is a pure view over the live state, like the take timer:
nothing here opens a window, so the file runs without Tk. The bootstrap
command is judged on its string only: no installer and no network.
"""
import json
from pathlib import Path

import hud
import updater
from vibeforma import update_ops

LOCALES = Path(__file__).resolve().parents[1] / "app" / "locales"
START = 5000.0


def _state(**over):
    st = {"state": "updating", "update_started": START}
    st.update(over)
    return st


def _load(lang):
    with open(LOCALES / f"{lang}.json", encoding="utf-8") as handle:
        return json.load(handle)


# -- the install view: before, during, after ------------------------------
def test_no_install_hides_the_button():
    for st in ({"state": "idle"}, {"state": "recording"},
               {"update_started": START}):
        view = hud.update_view(st, now=START + 5)
        assert view["visible"] is False, st
        assert view["text"] == ""
        assert view["disabled"] is False


def test_a_running_install_shows_the_clock_and_a_dark_button():
    view = hud.update_view(_state(), now=START + 5)
    assert view["visible"] is True
    assert view["text"] == "00:05"
    assert view["disabled"] is True


def test_the_clock_ticks_every_second():
    assert hud.update_view(_state(), now=START + 5.9)["text"] == "00:05"
    assert hud.update_view(_state(), now=START + 6.1)["text"] == "00:06"
    assert hud.update_view(_state(), now=START + 61)["text"] == "01:01"


def test_a_fresh_start_reads_zero():
    assert hud.update_view(_state(), now=START)["text"] == "00:00"


def test_the_clock_never_runs_backwards():
    # A stamp from the future (a throttled clock) reads 00:00, not a minus.
    assert hud.update_view(_state(), now=START - 5)["text"] == "00:00"


def test_a_missing_or_broken_stamp_carries_no_time():
    for started in (None, "", "soon"):
        view = hud.update_view(_state(update_started=started), now=START + 5)
        assert view["visible"] is True, started
        assert view["text"] == "", started
        assert view["disabled"] is True, started


def test_an_install_that_ended_puts_the_stamp_back_to_zero():
    # _install_via_bootstrap zeroes the stamp in its finally; the state
    # returns to idle right after it, and both together hide the button.
    view = hud.update_view({"state": "idle", "update_started": 0.0},
                           now=START + 90)
    assert view["visible"] is False
    assert view["text"] == ""


# -- the bootstrap argv ---------------------------------------------------
def test_the_model_name_travels_through_the_environment():
    cmd = updater.github_install_command(model="large-v3-turbo")
    script = cmd[-1]
    assert updater.UPDATE_MODEL_ENV == "VIBEFORMA_UPDATE_MODEL"
    assert "-Model $env:VIBEFORMA_UPDATE_MODEL" in script
    # the name itself never becomes part of the command line
    assert "large-v3-turbo" not in " ".join(cmd)


def test_no_model_keeps_the_command_as_it_was():
    script = updater.github_install_command()[-1]
    assert "-Model" not in script
    assert "-ZipPath $env:VIBEFORMA_UPDATE_ZIP" in script
    assert "-SumsPath $env:VIBEFORMA_UPDATE_SUMS" in script
    assert "-NoRun" in script


def test_the_positional_target_still_comes_first():
    script = updater.github_install_command("OTHER_TARGET")[-1]
    assert "-Target $env:OTHER_TARGET" in script
    assert "-Model" not in script


# -- the marker of an interrupted install ---------------------------------
def test_an_unfinished_install_of_this_version_is_named():
    marker = {"complete": False, "version": "0.5.13"}
    assert update_ops.interrupted_install(marker, "0.5.13") is True


def test_a_completed_install_is_not_named():
    assert update_ops.interrupted_install(
        {"complete": True, "version": "0.5.13"}, "0.5.13") is False


def test_another_version_is_not_named():
    assert update_ops.interrupted_install(
        {"complete": False, "version": "0.5.12"}, "0.5.13") is False
    assert update_ops.interrupted_install(
        {"complete": False, "version": ""}, "0.5.13") is False


def test_the_leading_v_is_not_a_difference():
    assert update_ops.interrupted_install(
        {"complete": False, "version": "v0.5.13"}, "0.5.13") is True


# -- texts ---------------------------------------------------------------
def test_the_new_texts_exist_in_both_locales():
    en, ru = _load("en"), _load("ru")
    for key in ("hud.updating", "states.updating_time",
                "notify.install_incomplete"):
        assert str(en.get(key, "")).strip(), key
        assert str(ru.get(key, "")).strip(), key
    for key in ("hud.updating", "states.updating_time"):
        assert "{t}" in en[key], key
        assert "{t}" in ru[key], key
    # the tray calls the shared word with no clock: no {t} may enter it
    assert "{t}" not in en["states.updating"]
    assert "{t}" not in ru["states.updating"]
