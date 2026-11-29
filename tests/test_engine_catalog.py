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
