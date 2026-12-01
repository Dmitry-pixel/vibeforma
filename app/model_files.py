"""Where model files live and how a ready one looks: rules for both sides.

The installer runs on the system Python (stdlib only), the service imports
this through ``asr_gigaam`` and ``model_store``; neither side may pull the
vendored GigaAM package here, because it drags torch and numpy in. So the
URLs, the hashes and the path rules the package's layout implies live in
this file, and the two readers share one truth (card-432).

Every function takes the models root explicitly: the installer passes
``<target>/models``, the app passes ``config.MODELS_DIR``. This module never
imports ``config``.
"""
from __future__ import annotations

import os

# The package's short checkpoint names (``gigaam._download_model``); a config
# value may still spell them, the file names follow the canonical one.
SHORT_NAMES = {
    "ctc": "v4_ctc",
    "rnnt": "v4_rnnt",
    "e2e_ctc": "v4_ctc",
    "e2e_rnnt": "v4_rnnt",
    "multilingual_rnnt": "multilingual_v2_rnnt",
    "multilingual_v2_rnnt": "multilingual_v2_rnnt",
}
# Both dual-head checkpoints need their two tokenizers beside the .ckpt;
# a folder with the .ckpt alone is a partial download, not a model (card-431).
DUAL_CHECKPOINTS = ("v4_rnnt", "multilingual_v2_rnnt")

GIGAAM_DIR_NAME = "gigaam"
# The Sber CDN the vendored package downloads from (``gigaam._URL_DIR``);
# copied here so neither the installer nor the store has to import torch.
GIGAAM_URL_DIR = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
# The .ckpt MD5s of the shipped checkpoints (``gigaam._MODEL_HASHES``); a
# downloaded checkpoint is checked against them before it counts as ready.
GIGAAM_MD5 = {
    "v4_ctc": "7f81bb7c82588bf3f6956e9ca6ce9451",
    "v4_rnnt": "af1027b4fa8b306c7aa1974e4b740fe0",
    "multilingual_v2_rnnt": "4c24acddcf2f81d512563067b40ca36d",
}


def canonical(model_id: object) -> str:
    """The checkpoint name the package files carry for any accepted spelling."""
    return SHORT_NAMES.get(str(model_id), str(model_id))


def gigaam_root(root: str | os.PathLike[str]) -> str:
    """Where the GigaAM weights live under a models root."""
    return os.path.join(str(root), GIGAAM_DIR_NAME)


def checkpoint_path(root: str | os.PathLike[str], model_id: str) -> str:
    """The checkpoint file ``model_files`` keeps for an id under root."""
    return os.path.join(gigaam_root(root), canonical(model_id) + ".ckpt")


def weight_files(model_id: str) -> tuple[str, ...]:
    """The files that make one checkpoint ready, by its own head layout."""
    model = canonical(model_id)
    if model in DUAL_CHECKPOINTS:
        return (model + ".ckpt", model + "_raw_tokenizer.model",
                model + "_e2e_tokenizer.model")
    return (model + ".ckpt",)


def checkpoint_url(model_id: str) -> str:
    """The CDN URL of one checkpoint's .ckpt."""
    return f"{GIGAAM_URL_DIR}/{canonical(model_id)}.ckpt"


def tokenizer_urls(model_id: str) -> tuple[str, ...]:
    """The CDN URLs of the two tokenizers a dual-head checkpoint needs."""
    if canonical(model_id) not in DUAL_CHECKPOINTS:
        return ()
    return tuple(
        f"{GIGAAM_URL_DIR}/{canonical(model_id)}_{kind}_tokenizer.model"
        for kind in ("raw", "e2e")
    )


def weights_ready(model_id: str, root: str | os.PathLike[str]) -> bool:
    """Whether the root already holds usable weights for this checkpoint."""
    folder = gigaam_root(root)
    try:
        return all(os.path.getsize(os.path.join(folder, name)) > 0
                   for name in weight_files(model_id))
    except OSError:
        return False


def whisper_dir(root: str | os.PathLike[str], model_id: str) -> str:
    """The CT2 folder of a Whisper model under a models root."""
    return os.path.join(str(root), str(model_id).replace("/", "--"))


def hf_hub_cache_dir() -> str:
    """The shared Hugging Face cache folder, as huggingface_hub picks it."""
    raw = (os.environ.get("HF_HUB_CACHE") or "").strip()
    if raw:
        return os.path.abspath(os.path.expandvars(os.path.expanduser(raw)))
    raw = (os.environ.get("HF_HOME") or "").strip()
    if raw:
        base = os.path.abspath(os.path.expandvars(os.path.expanduser(raw)))
        return os.path.join(base, "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def hf_snapshot_present(repo: object) -> bool:
    """Whether the shared HF cache holds a snapshot of a repo id with model.bin.

    The stdlib walk behind the ``shared`` state (moved here from
    ``install_env.model_is_local``, so the installer and the app read one
    rule): a repo id whose snapshot was fetched by any tool offline-loads.
    """
    raw = str(repo or "").strip()
    repo_path = raw.replace("\\", "/").strip("/")
    if "/" not in repo_path or ":" in repo_path:
        return False
    snapshots = os.path.join(hf_hub_cache_dir(),
                             "models--" + repo_path.replace("/", "--"),
                             "snapshots")
    try:
        names = os.listdir(snapshots)
    except OSError:
        return False
    return any(os.path.isfile(os.path.join(snapshots, name, "model.bin"))
               for name in names)


def state(entry, root: str | os.PathLike[str]) -> str:
    """Where one catalog entry stands on this disk: on_disk | shared | absent.

    ``shared`` is the Whisper case of the entry's repo snapshot sitting in
    the common HF cache: the service loads it offline from there, and a
    second copy under the root would contradict the store's promise.
    GigaAM checkpoints have no shared cache: they are on disk or absent.
    """
    if entry.engine == "gigaam":
        return "on_disk" if weights_ready(entry.id, root) else "absent"
    folder = whisper_dir(root, entry.id)
    if os.path.isfile(os.path.join(folder, "model.bin")):
        return "on_disk"
    if hf_snapshot_present(entry.source):
        return "shared"
    return "absent"
