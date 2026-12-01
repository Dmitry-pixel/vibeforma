"""The shared model store (card-432): state, already, stream, cancel, delete.

No network: the GigaAM stream is a stand-in urlopen serving bytes, the
Whisper fetch is a counting runner. The tmp HF cache stands for the shared
one, walked by the same rule the installer uses.
"""
import hashlib
import os
import threading

import model_catalog
import model_files
import model_store
import pytest


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    cache = tmp_path / "hf-cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    return cache


def put_snapshot(cache, repo):
    snap = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"weights")
    return snap


def put_whisper(root, model_id):
    folder = model_files.whisper_dir(root, model_id)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "model.bin"), "wb") as handle:
        handle.write(b"ct2")
    return folder


# -- state ------------------------------------------------------------------

def test_state_three_readings(tmp_path, hf_cache):
    root = str(tmp_path / "models")
    turbo = model_catalog.by_id("large-v3-turbo")
    assert model_store.state(turbo, root) == "absent"
    put_whisper(root, turbo.id)
    assert model_store.state(turbo, root) == "on_disk"
    put_snapshot(hf_cache, turbo.source)
    assert model_store.state(turbo, str(tmp_path / "other")) == "shared"


def test_gigaam_state_is_on_disk_or_absent(tmp_path, hf_cache):
    v4 = model_catalog.by_id("v4_rnnt")
    root = str(tmp_path / "models")
    assert model_store.state(v4, root) == "absent"
    folder = model_files.gigaam_root(root)
    os.makedirs(folder)
    for name in model_files.weight_files(v4.id):
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"x")
    assert model_store.state(v4, root) == "on_disk"
    # a checkpoint has no shared cache: an HF snapshot of its name changes
    # nothing
    put_snapshot(hf_cache, "gigaam/v4_rnnt")
    assert model_store.state(v4, str(tmp_path / "elsewhere")) == "absent"


# -- already without a second copy -------------------------------------------

def test_repeat_download_calls_the_loader_zero_times(tmp_path, hf_cache):
    root = str(tmp_path / "models")
    turbo = model_catalog.by_id("large-v3-turbo")
    put_whisper(root, turbo.id)
    calls = []

    def runner(entry, root_, progress, cancel):
        calls.append(entry.id)
        return "downloaded"

    assert model_store.download(turbo, root, runner=runner) == "already"
    # the shared reading answers already too, and writes no copy under root
    put_snapshot(hf_cache, turbo.source)
    other = str(tmp_path / "other")
    assert model_store.download(turbo, other, runner=runner) == "already"
    assert calls == []
    assert not os.path.exists(os.path.join(other, "large-v3-turbo"))


def test_gigaam_on_disk_never_redownloads(tmp_path, monkeypatch):
    v4 = model_catalog.by_id("v4_rnnt")
    root = str(tmp_path / "models")
    folder = model_files.gigaam_root(root)
    os.makedirs(folder)
    for name in model_files.weight_files(v4.id):
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"x")
    monkeypatch.setattr(model_store, "urlopen",
                        lambda url: pytest.fail("reopened a ready model"))
    assert model_store.download(v4, root) == "already"


def test_whisper_without_a_runner_fails_cleanly(tmp_path, hf_cache):
    large = model_catalog.by_id("large-v3")
    with pytest.raises(model_store.DownloadFailed):
        model_store.download(large, str(tmp_path / "models"))


# -- the slots: one per engine, two on disk (card-455) -----------------------

def put_gigaam(root, model_id="v4_rnnt"):
    folder = model_files.gigaam_root(root)
    os.makedirs(folder, exist_ok=True)
    for name in model_files.weight_files(model_id):
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"x")


def test_a_second_model_of_the_engine_is_refused_before_a_byte(
        tmp_path, hf_cache):
    root = str(tmp_path / "models")
    put_whisper(root, "large-v3-turbo")
    calls = []

    def runner(entry, _root, _progress, _cancel):
        calls.append(entry.id)
        return "downloaded"

    with pytest.raises(model_store.SlotTaken) as caught:
        model_store.download(model_catalog.by_id("medium"), root,
                             runner=runner)

    refused = caught.value
    assert refused.code == "slot_taken"
    assert refused.reason == "engine_has_model"
    assert refused.engine == "whisper"
    assert refused.occupant == "large-v3-turbo"
    assert "delete large-v3-turbo" in refused.advice
    assert "large-v3-turbo" in str(refused)
    assert calls == []                        # no byte was fetched
    assert not os.path.exists(model_files.whisper_dir(root, "medium"))


def test_a_shared_cache_model_takes_no_slot(tmp_path, hf_cache):
    root = str(tmp_path / "models")
    small = model_catalog.by_id("small")
    put_snapshot(hf_cache, small.source)
    calls = []

    def runner(entry, _root, _progress, _cancel):
        calls.append(entry.id)
        return "downloaded"

    assert model_store.download(model_catalog.by_id("medium"), root,
                                runner=runner) == "downloaded"
    assert calls == ["medium"]


def test_an_old_set_beyond_the_pair_counts_for_the_total(tmp_path, hf_cache,
                                                         monkeypatch):
    root = str(tmp_path / "models")
    put_whisper(root, "large-v3-turbo")
    put_whisper(root, "small")
    monkeypatch.setattr(model_store, "urlopen",
                        lambda url: pytest.fail("fetched past a full pair"))
    with pytest.raises(model_store.SlotTaken) as caught:
        model_store.download(model_catalog.by_id("v4_ctc"), root)
    assert caught.value.reason == "two_on_disk"
    assert caught.value.engine == "gigaam"
    assert "large-v3-turbo" in str(caught.value)
    assert "small" in str(caught.value)


def test_a_gigaam_slot_refusal_downloads_nothing(tmp_path, hf_cache,
                                                 monkeypatch):
    root = str(tmp_path / "models")
    put_gigaam(root, "v4_rnnt")
    monkeypatch.setattr(model_store, "urlopen",
                        lambda url: pytest.fail("opened the CDN"))
    with pytest.raises(model_store.SlotTaken) as caught:
        model_store.download(model_catalog.by_id("v4_ctc"), root)
    assert caught.value.reason == "engine_has_model"
    assert caught.value.occupant == "v4_rnnt"
    assert not os.path.exists(model_files.checkpoint_path(root, "v4_ctc"))


def test_deleting_one_model_frees_the_engine_slot(tmp_path, hf_cache):
    root = str(tmp_path / "models")
    turbo = model_catalog.by_id("large-v3-turbo")
    medium = model_catalog.by_id("medium")
    put_whisper(root, turbo.id)
    with pytest.raises(model_store.SlotTaken):
        model_store.download(medium, root,
                             runner=lambda *args: "downloaded")
    assert model_store.delete(turbo, root, set()) is True
    calls = []

    def runner(entry, _root, _progress, _cancel):
        calls.append(entry.id)
        return "downloaded"

    assert model_store.download(medium, root, runner=runner) == "downloaded"
    assert calls == [medium.id]


# -- the GigaAM stream --------------------------------------------------------

class FakeSource:
    """A urlopen stand-in: one payload with a Content-Length header."""

    def __init__(self, payload, on_read=None):
        self.payload = payload
        self.pos = 0
        self.on_read = on_read

    def read(self, size=-1):
        chunk = self.payload[self.pos:self.pos + size]
        self.pos += len(chunk)
        if self.on_read is not None:
            self.on_read(chunk)
        return chunk

    def info(self):
        return {"Content-Length": str(len(self.payload))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(files, on_read=None):
    def open_(url):
        name = url.rsplit("/", 1)[-1]
        if name not in files:
            raise AssertionError(f"unexpected URL {url}")
        return FakeSource(files[name], on_read)
    return open_


def gigaam_files(payload=b"w" * 1024, tokenizers=b"t"):
    return {"v4_rnnt.ckpt": payload,
            "v4_rnnt_raw_tokenizer.model": tokenizers,
            "v4_rnnt_e2e_tokenizer.model": tokenizers}


def test_gigaam_streams_with_progress_and_lands(tmp_path, monkeypatch):
    v4 = model_catalog.by_id("v4_rnnt")
    root = str(tmp_path / "models")
    ckpt = b"c" * (model_store.CHUNK + 7)
    files = gigaam_files(payload=ckpt)
    digest = hashlib.md5(ckpt).hexdigest()  # noqa: S324 - upstream's checksum format
    monkeypatch.setitem(model_files.GIGAAM_MD5, v4.id, digest)
    monkeypatch.setattr(model_store, "urlopen", fake_urlopen(files))
    progress = {}
    assert model_store.download(v4, root, progress=progress) == "downloaded"
    assert progress["phase"] == "done"
    assert progress["done"] == sum(len(part) for part in files.values())
    assert progress["total"] == progress["done"]
    assert model_files.weights_ready(v4.id, root)
    folder = model_files.gigaam_root(root)
    assert not any(name.startswith(".staging-") for name in os.listdir(folder))
    # URLs follow the package layout
    seen = []

    def spy(url):
        seen.append(url)
        return fake_urlopen(files)(url)

    monkeypatch.setattr(model_store, "urlopen", spy)
    model_store.delete(v4, root, set())
    model_store.download(v4, root)
    assert seen == [model_files.checkpoint_url(v4.id),
                    *model_files.tokenizer_urls(v4.id)]
    assert all(url.startswith("https://cdn.chatwm.opensmodel.sberdevices.ru/")
               for url in seen)


def test_cancel_removes_the_staging_keeps_the_other_model(tmp_path, hf_cache,
                                                          monkeypatch):
    v4 = model_catalog.by_id("v4_rnnt")
    root = str(tmp_path / "models")
    # another engine's model stays whole while a cancelled fetch is dropped;
    # the GigaAM slot itself is free, so the fetch starts (card-455)
    kept = put_whisper(root, "small")
    cancel = threading.Event()
    ticks = {"n": 0}

    def on_read(chunk):
        ticks["n"] += 1
        if ticks["n"] >= 2:
            cancel.set()

    payload = b"x" * (model_store.CHUNK * 4)
    monkeypatch.setattr(model_store, "urlopen",
                        fake_urlopen({"v4_rnnt.ckpt": payload,
                                      "v4_rnnt_raw_tokenizer.model": b"r",
                                      "v4_rnnt_e2e_tokenizer.model": b"e"},
                                     on_read))
    progress = {}
    with pytest.raises(model_store.DownloadCancelled):
        model_store.download(v4, root, progress=progress, cancel=cancel)
    assert progress["done"] > 0            # the person saw the percent move
    assert not os.path.exists(
        os.path.join(model_files.gigaam_root(root), ".staging-v4_rnnt"))
    assert not model_files.weights_ready(v4.id, root)
    assert os.path.isfile(os.path.join(kept, "model.bin"))


def test_bad_checksum_and_broken_landing_are_failures(tmp_path, monkeypatch):
    v4 = model_catalog.by_id("v4_rnnt")
    root = str(tmp_path / "models")
    # the real GIGAAM_MD5 never matches "junk": the fetch fails before landing
    monkeypatch.setattr(model_store, "urlopen",
                        fake_urlopen(gigaam_files(payload=b"junk")))
    with pytest.raises(model_store.DownloadFailed):
        model_store.download(v4, root)
    folder = model_files.gigaam_root(root)
    assert not os.path.exists(os.path.join(folder, ".staging-v4_rnnt"))
    assert not model_files.weights_ready(v4.id, root)

    # an empty tokenizer passes the checksum but fails the landing check;
    # the moved pieces are taken back out
    ckpt = b"c" * 512
    files = gigaam_files(payload=ckpt, tokenizers=b"")
    monkeypatch.setitem(model_files.GIGAAM_MD5, v4.id,
                        hashlib.md5(ckpt).hexdigest())  # noqa: S324 - upstream format
    monkeypatch.setattr(model_store, "urlopen", fake_urlopen(files))
    with pytest.raises(model_store.DownloadFailed):
        model_store.download(v4, root)
    assert not os.path.isfile(os.path.join(folder, "v4_rnnt.ckpt"))
    assert not os.path.exists(os.path.join(folder, ".staging-v4_rnnt"))


def test_multilingual_size_is_the_recorded_one():
    entry = model_catalog.by_id("multilingual_v2_rnnt")
    assert entry.gb == 1.57
    assert entry.bytes == 1574887968  # shown roughly, taken exactly from Content-Length


def test_language_models_mirror_the_engine_tables():
    """One list for both engines; the surfaces it must match (card-432 §1)."""
    import asr_gigaam
    import engine_catalog

    gigaam = [e.id for e in model_catalog.for_engine("gigaam")]
    whisper = [e.id for e in model_catalog.for_engine("whisper")]
    assert len(model_catalog.LANGUAGE_MODELS) == 7
    assert gigaam == list(asr_gigaam.MODELS)
    assert gigaam == list(engine_catalog.GIGAAM_MODELS)
    assert whisper == list(model_catalog.MODELS)
    for entry in model_catalog.for_engine("whisper"):
        assert entry.gb == model_catalog.MODEL_GB[entry.id]
        assert entry.source == model_catalog.repo_id(entry.id)
        assert entry.languages is None
    for entry in model_catalog.for_engine("gigaam"):
        assert entry.languages == engine_catalog.gigaam_languages(entry.id)
    # the wizard defaults name the same pair the criteria promise
    assert model_catalog.default_whisper() == model_catalog.DEFAULT_MODEL
    assert model_catalog.default_gigaam() == engine_catalog.DEFAULT_GIGAAM_MODEL
    # the active rules read the catalog, not a second table
    assert model_catalog.active_whisper(["small", "large-v3-turbo"]) == "large-v3-turbo"
    assert model_catalog.active_whisper(["small"]) == "small"
    assert model_catalog.active_whisper(["v4_rnnt"]) == ""
    assert model_catalog.active_gigaam(["v4_ctc"]) == "v4_ctc"
    assert model_catalog.active_gigaam([]) == "v4_rnnt"
    assert model_catalog.active_gigaam(["v4_ctc", "v4_rnnt"]) == "v4_rnnt"


# -- delete -------------------------------------------------------------------

def test_delete_refuses_the_active_removes_the_rest(tmp_path):
    root = str(tmp_path / "models")
    v4 = model_catalog.by_id("v4_rnnt")
    small = model_catalog.by_id("small")
    turbo = model_catalog.by_id("large-v3-turbo")
    folder = model_files.gigaam_root(root)
    os.makedirs(folder)
    for name in model_files.weight_files(v4.id):
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"x")
    put_whisper(root, small.id)
    put_whisper(root, turbo.id)
    active = {small.id, v4.id}
    assert model_store.delete(small, root, active) is False
    assert model_store.delete(v4, root, active) is False
    assert model_files.weights_ready(v4.id, root)
    assert model_store.delete(turbo, root, active) is True
    assert not os.path.isdir(model_files.whisper_dir(root, turbo.id))
    assert os.path.isfile(os.path.join(model_files.gigaam_root(root),
                                       model_files.weight_files(v4.id)[0]))


def test_gigaam_delete_takes_the_checkpoint_and_both_tokenizers(tmp_path):
    root = str(tmp_path / "models")
    v4 = model_catalog.by_id("v4_rnnt")
    folder = model_files.gigaam_root(root)
    os.makedirs(folder)
    names = model_files.weight_files(v4.id)
    assert len(names) == 3  # .ckpt + raw + e2e
    for name in names:
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"x")
    assert model_store.delete(v4, root, {"small", "v4_ctc"}) is True
    assert not any(os.path.exists(os.path.join(folder, name)) for name in names)


def test_roots_do_not_see_each_other(tmp_path):
    turbo = model_catalog.by_id("large-v3-turbo")
    left, right = str(tmp_path / "A"), str(tmp_path / "B")
    put_whisper(left, turbo.id)
    assert model_store.state(turbo, left) == "on_disk"
    assert model_store.state(turbo, right) == "absent"
    assert model_store.delete(turbo, right, set()) is False
    kept = model_files.whisper_dir(left, turbo.id)
    assert os.path.isfile(os.path.join(kept, "model.bin"))
