"""Locale parity: en/ru keys and {placeholders} must match."""
import json
from pathlib import Path
from string import Formatter

import pytest

LOCALES = Path(__file__).resolve().parents[1] / "app" / "locales"
LANGS = ("en", "ru")


def _load(lang):
    with open(LOCALES / f"{lang}.json", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def catalogs():
    return {lang: _load(lang) for lang in LANGS}


def test_en_and_ru_have_the_same_keys(catalogs):
    assert set(catalogs["en"]) == set(catalogs["ru"])


def test_no_empty_values(catalogs):
    for lang, strings in catalogs.items():
        empty = [key for key, value in strings.items() if not str(value).strip()]
        assert not empty, f"{lang} has empty values: {empty}"


def _placeholders(value):
    return {name for _, name, _, _ in Formatter().parse(str(value)) if name}


def test_placeholders_match_between_languages(catalogs):
    en, ru = catalogs["en"], catalogs["ru"]
    mismatched = []
    for key in sorted(set(en) & set(ru)):
        if _placeholders(en[key]) != _placeholders(ru[key]):
            mismatched.append((key, sorted(_placeholders(en[key])),
                               sorted(_placeholders(ru[key]))))
    assert not mismatched, f"placeholder drift: {mismatched}"


def test_t_survives_foreign_placeholder_sharp_edge(monkeypatch):
    """A typo'd placeholder in a third-party locale must not raise in the UI."""
    import i18n

    broken = "Press {hotkeyy} to start"
    monkeypatch.setitem(i18n._CACHE, "en", {"status.line": broken})
    out = i18n.t({"locale": "en"}, "status.line", hotkey="Ctrl+Alt+Space")
    assert out == broken

    # a valid placeholder still formats after the guard landed
    monkeypatch.setitem(i18n._CACHE, "en",
                        {"status.line": "Press {hotkey} to start"})
    assert i18n.t({"locale": "en"}, "status.line",
                  hotkey="Ctrl+Alt+Space") == "Press Ctrl+Alt+Space to start"


def test_t_survives_locale_that_is_not_a_string_map(tmp_path, monkeypatch):
    """F18: the promised "drop a JSON file in app/locales" must not break the UI.

    A file that is not an object used to reach dict()/update() and raise, and
    a value that is not a string used to raise inside format(): every string
    call then died, so the settings window never drew.
    """
    import i18n

    monkeypatch.setattr(i18n, "LOCALES_DIR", str(tmp_path))
    monkeypatch.setattr(i18n, "_CACHE", {})
    (tmp_path / "en.json").write_text(
        json.dumps({"status.line": "Press {hotkey} to start"}),
        encoding="utf-8")

    # a JSON array instead of an object: en answers for every key
    (tmp_path / "list.json").write_text('["not-a-dict"]', encoding="utf-8")
    assert i18n.t({"locale": "list"}, "status.line",
                  hotkey="Ctrl+Alt+Space") == "Press Ctrl+Alt+Space to start"

    # an object with values that are not strings: en first, then the key
    (tmp_path / "nums.json").write_text(json.dumps(
        {"status.line": 5, "other.line": None, "deep": ["a"], "ok": "Fine"}),
        encoding="utf-8")
    assert i18n.t({"locale": "nums"}, "status.line",
                  hotkey="Ctrl+Alt+Space") == "Press Ctrl+Alt+Space to start"
    assert i18n.t({"locale": "nums"}, "other.line") == "other.line"
    assert i18n.t({"locale": "nums"}, "deep") == "deep"
    assert i18n.t({"locale": "nums"}, "ok") == "Fine"

    # a well-formed locale still wins over the fallback
    (tmp_path / "good.json").write_text(
        json.dumps({"status.line": "Hold {hotkey}"}), encoding="utf-8")
    assert i18n.t({"locale": "good"}, "status.line",
                  hotkey="Ctrl+Alt+Space") == "Hold Ctrl+Alt+Space"
