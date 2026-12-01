"""Engine registry: what is present here and why a choice fell back.

No torch is needed for any of this: find is injected, except in the tests
that must go through the real venv. app/ is on sys.path, so the vendored
gigaam package is found there while torch is absent: the gap is torch
(card-398).
"""
import engine_catalog


class FakeLog:
    def __init__(self):
        self.lines = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def debug(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def warning(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))


def _cfg(engine, language="en"):
    return {"engine": engine, "language": language}


def test_registry_holds_whisper_and_gigaam():
    ids = [item.id for item in engine_catalog.ENGINES]
    assert ids == ["whisper", "gigaam"]
    assert engine_catalog.DEFAULT_ENGINE == "whisper"
    assert engine_catalog.get("gigaam").languages == ("ru", "en")
    assert engine_catalog.get("whisper").label_key == "engine.whisper"


def test_whisper_needs_no_package():
    assert engine_catalog.probe("whisper") == (True, "")


def test_gigaam_needs_package_and_torch():
    ok, reason = engine_catalog.probe("gigaam", find=lambda name: None)
    assert (ok, reason) == (False, "engine.reason.gigaam_missing")

    # gigaam is there, torch is not: the second requirement names itself.
    def find(name):
        return object() if name == "gigaam" else None

    ok, reason = engine_catalog.probe("gigaam", find=find)
    assert (ok, reason) == (False, "engine.reason.torch_missing")

    def both(name):
        return object()

    assert engine_catalog.probe("gigaam", find=both) == (True, "")


def test_probe_survives_a_failing_finder():
    # A broken installation can raise where find_spec would answer None;
    # the probe reads that as missing, never as a crash.
    for error in (ImportError("bad metadata"), ValueError("bad spec")):
        def find(name, _error=error):
            raise _error

        ok, reason = engine_catalog.probe("gigaam", find=find)
        assert (ok, reason) == (False, "engine.reason.gigaam_missing")


def test_unknown_engine_is_not_available():
    assert engine_catalog.get("zip") is None
    assert engine_catalog.probe("zip") == (False, "engine.reason.unknown")
    assert engine_catalog.supports_language("zip", "ru") is False


def test_choose_falls_back_on_unknown_engine():
    wanted, reason = engine_catalog.choose(
        _cfg("zip"), probe=lambda _id: (True, ""))
    assert (wanted, reason) == ("whisper", "engine.reason.unknown")


def test_choose_falls_back_on_a_missing_package():
    wanted, reason = engine_catalog.choose(
        _cfg("gigaam", "ru"),
        probe=lambda _id: (False, "engine.reason.gigaam_missing"))
    assert (wanted, reason) == ("whisper", "engine.reason.gigaam_missing")


def test_choose_falls_back_for_a_foreign_language():
    wanted, reason = engine_catalog.choose(
        _cfg("gigaam", "de"), probe=lambda _id: (True, ""))
    assert (wanted, reason) == ("whisper", "engine.reason.language")


def test_choose_keeps_gigaam_for_ru_and_en():
    for code in ("ru", "en"):
        wanted, reason = engine_catalog.choose(
            _cfg("gigaam", code), probe=lambda _id: (True, ""))
        assert (wanted, reason) == ("gigaam", "")


def test_choose_reads_an_empty_value_as_whisper():
    wanted, reason = engine_catalog.choose({"engine": ""})
    assert (wanted, reason) == ("whisper", "")


def test_vendored_gigaam_leaves_torch_as_the_gap():
    # The real find over this venv: app/gigaam/ answers for the package, and
    # torch is the one requirement still missing (card-398).
    assert engine_catalog.probe("gigaam") == (
        False, "engine.reason.torch_missing")


def test_create_returns_whisper_asr_when_gigaam_is_missing():
    # The real probe on this venv: the package is vendored, torch is not;
    # create still hands the caller a working engine and names the reason.
    import asr

    log = FakeLog()
    engine, reason = engine_catalog.create(_cfg("gigaam", "ru"), log)
    assert isinstance(engine, asr.ASR)
    assert reason == "engine.reason.torch_missing"
    assert any(reason in line for line in log.lines)


def test_create_returns_whisper_directly_for_the_default():
    import asr

    log = FakeLog()
    engine, reason = engine_catalog.create(_cfg("whisper", "uk"), log)
    assert isinstance(engine, asr.ASR)
    assert (reason, log.lines) == ("", [])


# -- the checkpoint's own language set (card-431) --------------------------

def test_multilingual_checkpoint_declares_21_languages():
    assert engine_catalog.GIGAAM_MODELS == (
        "v4_rnnt", "v4_ctc", "multilingual_v2_rnnt")
    assert engine_catalog.DEFAULT_GIGAAM_MODEL == "v4_rnnt"
    assert engine_catalog.gigaam_languages("v4_rnnt") == ("ru", "en")
    assert engine_catalog.gigaam_languages("v4_ctc") == ("ru", "en")
    assert engine_catalog.gigaam_languages() == ("ru", "en")
    assert engine_catalog.gigaam_languages("v9_rnnt") == ()
    assert engine_catalog.gigaam_languages("multilingual_v2_rnnt") == (
        "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy",
        "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt")


def test_supports_language_follows_the_multilingual_checkpoint():
    assert engine_catalog.supports_language("gigaam", "kk") is False
    assert engine_catalog.supports_language(
        "gigaam", "kk", "multilingual_v2_rnnt") is True
    for code in ("kk", "ky", "uz", "tt", "de"):
        assert engine_catalog.supports_language(
            "gigaam", code, "multilingual_v2_rnnt") is True
        assert engine_catalog.supports_language(
            "gigaam", code, "v4_ctc") is False
    assert engine_catalog.supports_language("whisper", "kk") is True


def test_choose_keeps_gigaam_for_a_multilingual_language():
    cfg = {"engine": "gigaam", "language": "kk",
           "gigaam_model": "multilingual_v2_rnnt"}
    assert engine_catalog.choose(
        cfg, probe=lambda _id: (True, "")) == ("gigaam", "")

    stale = {**cfg, "gigaam_model": "v4_ctc"}
    assert engine_catalog.choose(
        stale, probe=lambda _id: (True, "")) == (
            "whisper", "engine.reason.language")


# -- the active engine and model are settings, not a request (card-458) -----

import vibeforma.api_engines as api_engines  # noqa: E402


def test_active_pair_reads_the_config():
    cfg = {"model": "large-v3-turbo", "gigaam_model": "multilingual_v2_rnnt"}

    assert api_engines.active_pair({**cfg, "engine": ""}) == (
        "whisper", "large-v3-turbo")
    assert api_engines.active_pair({**cfg, "engine": "gigaam"}) == (
        "gigaam", "multilingual_v2_rnnt")
    # An empty checkpoint is an unavailable engine, never the package default.
    assert api_engines.active_pair({"engine": "gigaam"}) == ("gigaam", "")


def test_refusals_carry_the_active_names():
    cfg = {"engine": "gigaam", "model": "large-v3-turbo",
           "gigaam_model": "v4_rnnt"}

    for refusal, code in (
        (api_engines.model_not_selectable(cfg), "model_not_selectable"),
        (api_engines.engine_not_selectable(cfg), "engine_not_selectable"),
    ):
        payload = refusal.payload()
        assert refusal.status == 400
        assert payload["code"] == code
        assert payload["active_engine"] == "gigaam"
        assert payload["active_model"] == "v4_rnnt"


def test_api_retired_names_the_one_address():
    refusal = api_engines.api_retired({"engine": "whisper", "model": "small"})

    payload = refusal.payload()
    assert refusal.status == 410
    assert payload["code"] == "api_retired"
    assert payload["address"] == "/v1"
    assert payload["active_engine"] == "whisper"
    assert payload["active_model"] == "small"


def test_available_lists_only_engines_that_can_answer(monkeypatch):
    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: True)

    assert api_engines.available(
        {"model": "large-v3-turbo", "gigaam_model": "v4_rnnt"}) == [
        "whisper", "gigaam"]
    assert api_engines.available({"model": "", "gigaam_model": "v4_rnnt"}) == [
        "gigaam"]
    assert api_engines.available({"model": "small", "gigaam_model": ""}) == [
        "whisper"]


def test_engine_entry_lists_models_with_their_facts(monkeypatch):
    monkeypatch.setattr(api_engines, "weights_ready",
                        lambda model: model == "v4_rnnt")
    monkeypatch.setattr(api_engines, "whisper_folder_ready",
                        lambda root, model: model == "small")

    entry = api_engines.engine_entry({"model": "small"}, "whisper")
    assert entry["default_model"] == "small"
    assert [m["id"] for m in entry["models"]] == [
        "large-v3", "large-v3-turbo", "medium", "small"]
    assert "base_path" not in entry and "base_url" not in entry
    record = [m for m in entry["models"] if m["id"] == "small"][0]
    assert record["state"] == "installed"
    assert record["formats"] == ["json", "text", "srt", "vtt", "verbose_json"]
    assert record["size_gb"] == 0.5

    gigaam = api_engines.engine_entry({"gigaam_model": "v4_rnnt"}, "gigaam")
    assert gigaam["default_model"] == "v4_rnnt"
    states = {m["id"]: m["state"] for m in gigaam["models"]}
    assert states == {"v4_rnnt": "installed", "v4_ctc": "absent",
                      "multilingual_v2_rnnt": "absent"}
    assert gigaam["model"] == "gigaam/v4_rnnt"
