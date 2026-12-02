"""Guard: the repository carries no board card references or chronicle traces.

Code, comments and docstrings must describe what the software does and why,
never board card numbers, measurement dates or protocol-node chronicles.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_code_cleanliness  # noqa: E402


def test_repository_code_is_clean() -> None:
    findings = check_code_cleanliness.scan_repo(REPO_ROOT)
    formatted = [f"{item.path}:{item.line}: {item.message}" for item in findings]
    assert not formatted, (
        "Board card references or chronicle traces found in code:\n"
        + "\n".join(formatted[:50])
    )


def test_scanner_catches_card_refs_dates_and_chronicle_phrases(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    tools_dir = tmp_path / "tools"
    app_dir.mkdir()
    tools_dir.mkdir()

    card_tag = "card-" + "123"
    date_tag = "202" + "6-11-26"
    ru_phrase = "\u0440\u0435\u0448\u0435\u043d\u0438\u0435 \u0447\u0435\u043b\u043e\u0432\u0435\u043a\u0430"

    (app_dir / "sample.py").write_text(
        "\n".join(
            [
                f'"""Module docstring ({card_tag})."""',
                "",
                f"# {ru_phrase}",
                f"def fn() -> int:  # measured {date_tag}",
                f'    """Docstring dated {date_tag}."""',
                "    return 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tools_dir / "helper.ps1").write_text(
        f"# {card_tag}: helper script ({date_tag})\nWrite-Host 'ok'\n",
        encoding="utf-8",
    )

    findings = check_code_cleanliness.scan_repo(tmp_path)
    rules = {item.rule for item in findings}
    assert {"card-ref", "chronicle-date", "chronicle-phrase"} <= rules
    assert any(item.path == "tools/helper.ps1" for item in findings)


def test_scanner_ignores_data_fixtures_and_skipped_dirs(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    gigaam_dir = tmp_path / "app" / "gigaam"
    locales_dir = tmp_path / "app" / "locales"
    venv_dir = tmp_path / ".venv"
    for directory in (tests_dir, gigaam_dir, locales_dir, venv_dir):
        directory.mkdir(parents=True)

    iso_ts = "202" + "6-11-26T00:00:00Z"
    date_str = "202" + "6-11-22"
    card_tag = "card-" + "398"

    (tests_dir / "test_fixture.py").write_text(
        "\n".join(
            [
                f'STAMP = "{iso_ts}"',
                f'ROWS = {{"{date_str}": 2}}',
                f'FOLDER = "{date_str}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (gigaam_dir / "vendored.py").write_text(f"# {card_tag}\n", encoding="utf-8")
    (locales_dir / "ru.py").write_text(f"# {card_tag}\n", encoding="utf-8")
    (venv_dir / "ignored.py").write_text(f"# {card_tag}\n", encoding="utf-8")

    assert check_code_cleanliness.scan_repo(tmp_path) == []


def test_fix_strips_traces_and_preserves_valid_syntax(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()

    card_a = "card-" + "251"
    card_b = "Card-" + "400"
    date_tag = "202" + "6-11-26"

    target = app_dir / "clean_me.py"
    target.write_text(
        "\n".join(
            [
                f'"""Profiles ({card_a})."""',
                "",
                f"# {card_b}: keep the explanation (measured {date_tag}).",
                f"VALUE = 42  # ({card_a})",
                f"OTHER = 7  # keep note ({card_a})",
                "",
                "def greet() -> str:",
                f'    """Return greeting (measured in Chromium {date_tag})."""',
                '    return "hi"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = check_code_cleanliness.main(["--fix", "--root", str(tmp_path)])
    assert rc == 0
    fixed = target.read_text(encoding="utf-8")
    ast.parse(fixed)
    assert "Profiles." in fixed
    assert "keep the explanation." in fixed
    assert fixed.splitlines()[3] == "VALUE = 42"
    assert fixed.splitlines()[4] == "OTHER = 7  # keep note"
    assert check_code_cleanliness.scan_repo(tmp_path) == []
