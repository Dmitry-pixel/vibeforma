#!/usr/bin/env python
"""Verify and optionally clean board/chronicle traces in the codebase.

Scans VibeForma source, tools, tests and root scripts for:
  1. Board card references (``card-NNN``, case-insensitive) in code, comments
     and docstrings.
  2. Chronicle/measurement dates (``measured YYYY-MM-DD`` or standalone
     ``202X-XX-XX``) inside ``#`` comments and Python docstrings, excluding
     legitimate data fixtures and ISO timestamps.
  3. Protocol-node / human-decision chronicle phrases in comments/docstrings.

Run:
  python tools/check_code_cleanliness.py --check   # exit 1 on findings
  python tools/check_code_cleanliness.py --fix     # strip traces safely
"""

from __future__ import annotations

import argparse
import ast
import io
import os
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent.parent

SCAN_DIRS = ("app", "tools", "tests")
ROOT_SUFFIXES = {".py", ".ps1", ".in"}
SCAN_SUFFIXES = {".py", ".ps1", ".in"}
SKIP_DIRS = {".git", ".venv", "__pycache__", "build", "dist", "models", "logs"}
SKIP_PREFIXES = ("app/gigaam/", "app/locales/")

CARD_RE = re.compile(r"\bcard-\d+\b", re.IGNORECASE)
MEASURED_DATE_RE = re.compile(
    r"\bmeasured\s+(?:in\s+\S+\s+)?202\d-\d{2}-\d{2}\b",
    re.IGNORECASE,
)
COMMENT_DATE_RE = re.compile(r"(?<!\d)202\d-\d{2}-\d{2}(?![T\d])")

# Protocol-node / human-decision chronicle phrases (ASCII \u escapes only).
CHRONICLE_PHRASE_RE = re.compile(
    "|".join(
        (
            r"\u0440\u0435\u0448\u0435\u043d\u0438[\u0435\u044f\u044e\u0438]\s+"
            r"\u0447\u0435\u043b\u043e\u0432\u0435\u043a\u0430",
            r"\u0440\u0430\u0441\u043f\u043e\u0440\u044f\u0436\u0435\u043d\u0438"
            r"[\u0435\u044f\u044e\u0438]\s+\u0447\u0435\u043b\u043e\u0432\u0435\u043a\u0430",
            r"\u0443\u043a\u0430\u0437\u0430\u043d\u0438[\u0435\u044f\u044e\u0438]\s+"
            r"\u0447\u0435\u043b\u043e\u0432\u0435\u043a\u0430",
            r"\u043a\u0430\u0440\u0442\u043e\u0447\u043a[\u0430\u0438\u0435\u0443]"
            r"\s*\u2116?\s*\d+",
        )
    ),
    re.IGNORECASE,
)

# Auto-fix patterns for comments and docstrings.
_FIX_CARD_PAREN_RE = re.compile(
    r"\s*\([^()]*\bcard-\d+\b[^()]*\)",
    re.IGNORECASE,
)
_FIX_CARD_COLON_RE = re.compile(r"\bcard-\d+\s*:\s*", re.IGNORECASE)
_FIX_CARD_COMMA_RE = re.compile(
    r"(?:,\s*\bcard-\d+\b|\bcard-\d+\b,\s*)",
    re.IGNORECASE,
)
_FIX_MEASURED_PAREN_RE = re.compile(
    r"\s*\([^()]*\bmeasured\s+(?:in\s+\S+\s+)?202\d-\d{2}-\d{2}[^()]*\)",
    re.IGNORECASE,
)
_FIX_MEASURED_RE = re.compile(
    r"\bmeasured\s+(?:in\s+\S+\s+)?202\d-\d{2}-\d{2}\b",
    re.IGNORECASE,
)
_FIX_DATE_PAREN_RE = re.compile(r"\s*\(\s*202\d-\d{2}-\d{2}\s*\)")
_FIX_DATE_RE = re.compile(r"(?<!\d)202\d-\d{2}-\d{2}(?![T\d])")


@dataclass(frozen=True)
class Finding:
    """Single cleanliness violation in a source file."""

    path: str
    line: int
    rule: str
    message: str
    text: str


def iter_target_files(root: Path) -> list[Path]:
    """Return sorted target files under ``root`` matching the scan scope."""
    found: list[Path] = []
    for entry in sorted(root.iterdir()):
        if entry.is_file() and entry.suffix.lower() in ROOT_SUFFIXES:
            found.append(entry)

    for folder in SCAN_DIRS:
        base = root / folder
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                candidate = Path(dirpath) / name
                if candidate.suffix.lower() not in SCAN_SUFFIXES:
                    continue
                rel = candidate.relative_to(root).as_posix()
                if any(rel.startswith(prefix) for prefix in SKIP_PREFIXES):
                    continue
                found.append(candidate)
    return found


def _docstring_ranges(source: str) -> list[tuple[int, int]]:
    """Return 1-based inclusive (start, end) line ranges of Python docstrings."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    ranges: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            end = first.end_lineno if first.end_lineno is not None else first.lineno
            ranges.append((first.lineno, end))
    return ranges


def _python_comment_and_docstring_lines(source: str) -> dict[int, str]:
    """Map 1-based line numbers to comment/docstring text for a Python file."""
    doc_lines: set[int] = set()
    for start, end in _docstring_ranges(source):
        doc_lines.update(range(start, end + 1))

    lines = source.splitlines()
    result: dict[int, str] = {}
    for lineno in doc_lines:
        if 1 <= lineno <= len(lines):
            result[lineno] = lines[lineno - 1]

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                lineno = tok.start[0]
                existing = result.get(lineno, "")
                result[lineno] = f"{existing} {tok.string}".strip()
    except tokenize.TokenError:
        for idx, line in enumerate(lines, start=1):
            if "#" in line and idx not in result:
                result[idx] = line[line.index("#") :]
    return result


def _hash_comment_lines(source: str) -> dict[int, str]:
    """Map 1-based line numbers to ``#`` comment text for non-Python files."""
    result: dict[int, str] = {}
    for idx, line in enumerate(source.splitlines(), start=1):
        match = re.search(r"(?:^|\s)(#.*)$", line)
        if match:
            result[idx] = match.group(1)
    return result


def scan_text(rel_path: str, source: str, suffix: str) -> list[Finding]:
    """Scan ``source`` text and return all cleanliness findings."""
    findings: list[Finding] = []
    lines = source.splitlines()
    for idx, line in enumerate(lines, start=1):
        card_match = CARD_RE.search(line)
        if card_match:
            findings.append(
                Finding(
                    path=rel_path,
                    line=idx,
                    rule="card-ref",
                    message=f"board card reference: {card_match.group(0)}",
                    text=line.strip()[:120],
                )
            )

    if suffix == ".py":
        comment_map = _python_comment_and_docstring_lines(source)
    else:
        comment_map = _hash_comment_lines(source)

    for idx in sorted(comment_map):
        segment = comment_map[idx]
        measured_match = MEASURED_DATE_RE.search(segment)
        if measured_match:
            findings.append(
                Finding(
                    path=rel_path,
                    line=idx,
                    rule="chronicle-date",
                    message=f"chronicle measurement date: {measured_match.group(0)}",
                    text=segment.strip()[:120],
                )
            )
        else:
            date_match = COMMENT_DATE_RE.search(segment)
            if date_match:
                findings.append(
                    Finding(
                        path=rel_path,
                        line=idx,
                        rule="chronicle-date",
                        message=f"chronicle date in comment/docstring: {date_match.group(0)}",
                        text=segment.strip()[:120],
                    )
                )

        phrase_match = CHRONICLE_PHRASE_RE.search(segment)
        if phrase_match:
            findings.append(
                Finding(
                    path=rel_path,
                    line=idx,
                    rule="chronicle-phrase",
                    message="protocol-node or human-decision chronicle phrase in comment",
                    text=segment.strip()[:120],
                )
            )

    return findings


def scan_repo(root: Path = DEFAULT_ROOT) -> list[Finding]:
    """Scan all target files under ``root`` and return findings."""
    findings: list[Finding] = []
    for path in iter_target_files(root):
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = path.relative_to(root).as_posix()
        findings.extend(scan_text(rel, source, path.suffix.lower()))
    return findings


def _strip_traces_from_fragment(fragment: str) -> str:
    """Strip card references and chronicle dates from a comment/docstring fragment."""
    cleaned = _FIX_CARD_PAREN_RE.sub("", fragment)
    cleaned = _FIX_MEASURED_PAREN_RE.sub("", cleaned)
    cleaned = _FIX_DATE_PAREN_RE.sub("", cleaned)
    cleaned = _FIX_CARD_COLON_RE.sub("", cleaned)
    cleaned = _FIX_CARD_COMMA_RE.sub("", cleaned)
    cleaned = _FIX_MEASURED_RE.sub("", cleaned)
    cleaned = _FIX_DATE_RE.sub("", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,:;!?])", r"\1", cleaned)
    return cleaned.rstrip()


def _clean_comment_text(comment: str) -> str:
    """Clean a ``# ...`` comment string, returning ``""`` if nothing remains."""
    body = comment[1:]
    cleaned_body = _strip_traces_from_fragment(body).strip()
    if not cleaned_body or not re.search(r"[A-Za-z0-9]", cleaned_body):
        return ""
    return f"# {cleaned_body}"


def fix_python_source(source: str) -> str:
    """Strip cleanliness traces from Python comments and docstrings safely."""
    lines = source.splitlines(keepends=True)
    doc_lines: set[int] = set()
    for start, end in _docstring_ranges(source):
        doc_lines.update(range(start, end + 1))

    comments_by_line: dict[int, tuple[int, str]] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                comments_by_line[tok.start[0]] = (tok.start[1], tok.string)
    except tokenize.TokenError:
        return source

    new_lines: list[str] = []
    for idx, raw_line in enumerate(lines, start=1):
        eol = "\r\n" if raw_line.endswith("\r\n") else ("\n" if raw_line.endswith("\n") else "")
        line = raw_line[: len(raw_line) - len(eol)]

        if idx in comments_by_line:
            col, comment_str = comments_by_line[idx]
            prefix = line[:col]
            cleaned_comment = _clean_comment_text(comment_str)
            if not cleaned_comment:
                if not prefix.strip():
                    continue
                line = prefix.rstrip()
            else:
                line = f"{prefix}{cleaned_comment}"

        if idx in doc_lines:
            indent_len = len(line) - len(line.lstrip(" \t"))
            indent = line[:indent_len]
            body = line[indent_len:]
            if body.startswith('"""') or body.startswith("'''"):
                quote = body[:3]
                inner = body[3:]
                if inner.endswith(quote) and len(inner) >= 3:
                    mid = _strip_traces_from_fragment(inner[:-3]).strip()
                    line = f"{indent}{quote}{mid}{quote}"
                else:
                    mid = _strip_traces_from_fragment(inner).lstrip()
                    line = f"{indent}{quote}{mid}".rstrip()
            elif body.endswith('"""') or body.endswith("'''"):
                quote = body[-3:]
                mid = _strip_traces_from_fragment(body[:-3]).strip()
                line = f"{indent}{mid}{quote}" if mid else f"{indent}{quote}"
            else:
                cleaned_body = _strip_traces_from_fragment(body).strip()
                if not cleaned_body and body.strip():
                    continue
                line = f"{indent}{cleaned_body}" if cleaned_body else ""

        new_lines.append(line + eol)

    updated = "".join(new_lines)
    ast.parse(updated)
    return updated


def fix_hash_comment_source(source: str) -> str:
    """Strip cleanliness traces from ``#`` comments in non-Python files."""
    new_lines: list[str] = []
    for raw_line in source.splitlines(keepends=True):
        eol = "\r\n" if raw_line.endswith("\r\n") else ("\n" if raw_line.endswith("\n") else "")
        line = raw_line[: len(raw_line) - len(eol)]
        match = re.search(r"(^|\s)(#.*)$", line)
        if match:
            col = match.start(2)
            prefix = line[:col]
            cleaned_comment = _clean_comment_text(match.group(2))
            if not cleaned_comment:
                if not prefix.strip():
                    continue
                line = prefix.rstrip()
            else:
                line = f"{prefix}{cleaned_comment}"
        new_lines.append(line + eol)
    return "".join(new_lines)


def fix_repo(root: Path = DEFAULT_ROOT) -> int:
    """Apply safe auto-fixes across ``root``; return count of modified files."""
    modified = 0
    for path in iter_target_files(root):
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        suffix = path.suffix.lower()
        try:
            updated = fix_python_source(source) if suffix == ".py" else fix_hash_comment_source(
                source
            )
        except SyntaxError as exc:
            rel = path.relative_to(root).as_posix()
            print(f"{rel}: skipped --fix due to syntax error: {exc}", file=sys.stderr)
            continue
        if updated != source:
            path.write_text(updated, encoding="utf-8")
            modified += 1
    return modified


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for checking or fixing code cleanliness."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify cleanliness and exit 1 on any violation (default)",
    )
    mode.add_argument(
        "--fix",
        action="store_true",
        help="strip card references and chronicle dates from comments/docstrings",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="repository root to scan (defaults to project/soft)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.fix:
        modified = fix_repo(root)
        remaining = scan_repo(root)
        print(f"code-cleanliness: fixed {modified} file(s), {len(remaining)} remaining finding(s)")
        for item in remaining:
            print(f"{item.path}:{item.line}: {item.message}")
        return 1 if remaining else 0

    findings = scan_repo(root)
    if findings:
        for item in findings:
            print(f"{item.path}:{item.line}: {item.message}")
        print(f"code-cleanliness: {len(findings)} finding(s)", file=sys.stderr)
        return 1
    print("code-cleanliness: OK (0 findings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
