"""Guard: the repository is English-only outside localization resources.

Code, comments, logs, the changelog and commit messages are English. Cyrillic
is allowed only in the UI localization resources, the installer's Russian
texts, the ru/uk ASR prompts, the Russian README and the tests that assert
those localizations.

The full-history scan runs only with VIBEFORMA_CHECK_HISTORY=1, so the normal
suite stays green.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

CYRILLIC = re.compile("[\u0400-\u04FF]")
COMMIT_HEADER = re.compile(r"^([0-9a-f]{40})\t", re.MULTILINE)

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".json",
    ".txt",
    ".cmd",
    ".ps1",
    ".yml",
    ".yaml",
    ".in",
    ".iss",
    ".spec",
    ".toml",
    ".cfg",
    ".ini",
}

ALLOWED_DIRS = (
    "app/locales/",
    # The vendored GigaAM package (MIT, card-398) ships verbatim: its one
    # Cyrillic line is the yo/ye normalization data of a Russian ASR model.
    "app/gigaam/",
)

ALLOWED_FILES = {
    "README.ru.md",
    "app/asr.py",
    "install_env.py",
    "tests/test_errors.py",
    "tests/test_history_table.py",
    "tests/test_installer_language.py",
    "tests/wer/manifest.json",
}

SKIP_DIRS = {".git", ".venv", "__pycache__", "build", "dist", "models", "logs"}

HISTORY_CHECK = os.environ.get("VIBEFORMA_CHECK_HISTORY") == "1"


def _git(*args: str) -> subprocess.CompletedProcess[str] | None:
    """Run a git command; None when git is unavailable or fails to start."""
    try:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _walk_paths() -> list[str]:
    """Every candidate text file below the repository root, as posix paths."""
    found: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        for name in files:
            found.append((Path(root) / name).relative_to(REPO_ROOT).as_posix())
    return found


def _text_files() -> list[str]:
    """Tracked text files with a checked suffix; os.walk when git is absent."""
    result = _git("ls-files")
    if result is not None and result.returncode == 0 and result.stdout.strip():
        paths = result.stdout.splitlines()
    else:
        paths = _walk_paths()
    return [path for path in paths if Path(path).suffix.lower() in TEXT_SUFFIXES]


def _is_allowed(relative: str) -> bool:
    normalized = relative.replace("\\", "/")
    if normalized in ALLOWED_FILES:
        return True
    return any(normalized.startswith(prefix) for prefix in ALLOWED_DIRS)


def _cyrillic_lines(relative: str) -> list[tuple[int, str]]:
    path = REPO_ROOT / relative
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if CYRILLIC.search(line):
            hits.append((number, line.strip()))
    return hits


def test_tracked_text_files_are_english_only() -> None:
    offenders: list[str] = []
    for relative in sorted(_text_files()):
        if _is_allowed(relative):
            continue
        for number, line in _cyrillic_lines(relative):
            offenders.append(f"{relative}:{number}: {line[:100]}")
    assert not offenders, (
        "Cyrillic outside localization resources:\n" + "\n".join(offenders)
    )


def test_head_commit_message_is_english() -> None:
    result = _git("log", "-1", "--format=%B")
    if result is None or result.returncode != 0:
        pytest.skip("git is unavailable or this directory is not a repository")
    assert not CYRILLIC.search(result.stdout), (
        "HEAD commit message contains Cyrillic:\n" + result.stdout
    )


@pytest.mark.skipif(
    not HISTORY_CHECK,
    reason="set VIBEFORMA_CHECK_HISTORY=1 to scan the whole history",
)
def test_whole_history_is_english() -> None:
    result = _git("log", "--format=%H%x09%s%x09%b")
    if result is None or result.returncode != 0:
        pytest.skip("git is unavailable or this directory is not a repository")
    records = list(COMMIT_HEADER.finditer(result.stdout))
    offenders: list[str] = []
    for index, match in enumerate(records):
        end = records[index + 1].start() if index + 1 < len(records) else len(result.stdout)
        if CYRILLIC.search(result.stdout[match.end() : end]):
            offenders.append(match.group(1))
    assert not offenders, (
        f"Cyrillic in {len(offenders)} commit message(s): " + ", ".join(offenders)
    )


# Regression guards for the documentation audit (card-354 wave 4, card-397):
# the READMEs, the troubleshooting guide and the CLI help must describe the
# current behavior, the real network contacts, the real layout and the full
# list of supported media.

DRAFT_RU = "\u0447\u0435\u0440\u043d\u043e\u0432\u0438\u043a"  # ru: panel draft
INSERT_ROW_RU = "| \u0412\u0441\u0442\u0430\u0432\u043a\u0430 |"  # ru: the Insertion row
PASTE_DIALOG_RU = (
    "\u0432\u0441\u0442\u0430\u0432\u0438\u0442\u044c"
    " \u0437\u0434\u0435\u0441\u044c"  # ru: "paste here"
)
NOT_PASTED_RU = (
    "\u0422\u0435\u043a\u0441\u0442"
    " \u043d\u0435"
    " \u0432\u0441\u0442\u0430\u0432\u0438\u043b\u0441\u044f"
    # ru: "The text was not pasted"
)
RU_PRIVACY_HEADING = "## \u041f\u0440\u0438\u0432\u0430\u0442\u043d\u043e\u0441\u0442\u044c"
RU_LAYOUT_HEADING = (
    "## \u0421\u0442\u0440\u0443\u043a\u0442"
    "\u0443\u0440\u0430 \u0440\u0435\u043f\u043e\u0437"
    "\u0438\u0442\u043e\u0440\u0438\u044f"
)
RU_SERVICE_CLAIM = "\u0441\u0435\u0440\u0432\u0438\u0441:"  # ru: "service:"
RU_ENTRY_CLAIM = (
    "\u0442\u043e\u0447\u043a\u0430"
    " \u0432\u0445\u043e\u0434\u0430"  # ru: "entry point"
)
RU_MEDIA_LINE_PREFIX = (
    "\u0410\u0443\u0434\u0438\u043e"
    " \u0438 \u0432\u0438\u0434\u0435\u043e"
    " \u0438\u0434\u0443\u0442"  # ru: "Audio and video go"
)


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _line_with(text: str, needle: str) -> str:
    for line in text.splitlines():
        if needle in line:
            return line
    raise AssertionError(f"no line containing {needle!r}")


def _section(text: str, heading: str) -> str:
    assert heading in text, f"missing section {heading!r}"
    return text.split(heading, 1)[1].split("\n## ", 1)[0]


def test_window_change_documents_the_panel_draft() -> None:
    # F88: the focus-change path shows the panel draft (service.py), not a
    # clipboard tray notice (EN) and not the paste dialog removed in 0.4.0 (RU).
    en_row = _line_with(_read("README.md"), "| Insertion |")
    assert "panel draft" in en_row
    assert "stays in the clipboard with a tray notification" not in en_row
    ru_row = _line_with(_read("README.ru.md"), INSERT_ROW_RU)
    assert DRAFT_RU in ru_row
    assert PASTE_DIALOG_RU not in ru_row
    troubleshooting = _read("docs/TROUBLESHOOTING.md")
    assert "asks where to put the text" not in troubleshooting
    assert "panel draft" in troubleshooting
    en_bullet = _line_with(_read("README.md"), "**The text was not pasted")
    assert "panel draft" in en_bullet
    ru_bullet = _line_with(_read("README.ru.md"), NOT_PASTED_RU)
    assert DRAFT_RU in ru_bullet


def test_privacy_names_the_hugging_face_revision_check() -> None:
    # F90: model_updates.py checks revisions on huggingface.co every 24 h
    # under model_update_check (default on); Privacy must say so.
    for doc, heading in (
        ("README.md", "## Privacy"),
        ("README.ru.md", RU_PRIVACY_HEADING),
    ):
        section = _section(_read(doc), heading).lower()
        assert "huggingface.co" in section


def test_repository_layout_names_the_shim_and_the_package() -> None:
    # F91: app/main.py is an entry shim; the service lives in vibeforma/.
    for doc, heading, claim, entry in (
        ("README.md", "## Repository layout", "service:", "entry"),
        ("README.ru.md", RU_LAYOUT_HEADING, RU_SERVICE_CLAIM, RU_ENTRY_CLAIM),
    ):
        block = _section(_read(doc), heading)
        assert "vibeforma/" in block
        main_line = _line_with(block, "main.py ")
        assert claim not in main_line
        assert entry in main_line


def test_readme_format_lists_cover_every_supported_media() -> None:
    # F92: both file-mode format lists carry all of SUPPORTED_MEDIA.
    match = re.search(r"SUPPORTED_MEDIA = \(([^)]*)\)", _read("app/file_jobs.py"))
    assert match, "SUPPORTED_MEDIA tuple not found in app/file_jobs.py"
    extensions = re.findall(r'"\.([a-z0-9]+)"', match.group(1))
    assert len(extensions) == 10
    en_line = _line_with(_read("README.md"), "go through the same engine")
    ru_line = _line_with(_read("README.ru.md"), RU_MEDIA_LINE_PREFIX)
    for ext in extensions:
        assert ext in en_line
        assert ext in ru_line


def test_cli_help_builds_formats_from_supported_media() -> None:
    # F92: the transcribe help must not hardcode a shorter list.
    source = _read("app/vibeforma/app.py")
    start = source.index("def transcribe_help")
    body = source[start : source.index("\ndef ", start + 1)]
    assert "SUPPORTED_MEDIA" in body
    assert "mp4, mkv" not in body
