"""Automated compliance, licensing, English-only, word-count, and hygiene checks."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Vietnamese diacritic characters that must not appear in English docs/README.
VIETNAMESE_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")

SECRET_RE = re.compile(r"sk_live_[A-Za-z0-9]+|sk_test_[A-Za-z0-9]{10,}|TURNSTILE_SECRET\s*=\s*\S+")


def _iter_code_files(dirs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            parts = set(p.parts)
            if parts & {"node_modules", "__pycache__", ".next", "out", ".wrangler"}:
                continue
            if any(part.endswith(".egg-info") for part in p.parts):
                continue
            if p.suffix.lower() in {".py", ".ts", ".tsx", ".js", ".mjs", ".sql", ".toml"}:
                files.append(p)
    return files


def test_required_docs_and_licenses_exist() -> None:
    required = [
        "README.md",
        "LICENSE",
        "LICENSE-docs",
        "docs/WRITEUP.md",
        "docs/VIDEO_SCRIPT.md",
        "docs/COST_MODEL.md",
        "docs/DATA_SOURCES.md",
    ]
    for rel in required:
        assert (REPO_ROOT / rel).exists(), f"Missing required file: {rel}"

    assert "MIT License" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "CC BY 4.0" in (REPO_ROOT / "LICENSE-docs").read_text(encoding="utf-8")


def test_docs_are_english_only_and_writeup_under_1500_words() -> None:
    doc_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs/WRITEUP.md",
        REPO_ROOT / "docs/VIDEO_SCRIPT.md",
        REPO_ROOT / "docs/COST_MODEL.md",
        REPO_ROOT / "docs/DATA_SOURCES.md",
    ]
    for path in doc_files:
        text = path.read_text(encoding="utf-8")
        assert not VIETNAMESE_RE.search(text), f"Non-English Vietnamese characters found in {path.name}"

    writeup_text = (REPO_ROOT / "docs/WRITEUP.md").read_text(encoding="utf-8")
    words = re.findall(r"\S+", writeup_text)
    assert len(words) <= 1500, f"docs/WRITEUP.md has {len(words)} words (limit is 1500)"

    # Verify required writeup disclosures
    lower = writeup_text.lower()
    assert "simulated" in lower
    assert "1,000 mau" in lower
    assert "groupkfold" in lower
    assert "mongrel jedi" in lower and "martyna plomecka" in lower


def test_dataset_terms_and_risks_documented() -> None:
    for rel in ("README.md", "docs/DATA_SOURCES.md"):
        lower = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
        assert "petfinder-adoption-prediction" in lower
        assert "petfinder-pawpularity-score" in lower
        assert "non-commercial" in lower
        assert "redistribution" in lower


def test_no_unverified_photo_tip_donation_claims() -> None:
    targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs/WRITEUP.md",
        REPO_ROOT / "docs/VIDEO_SCRIPT.md",
        REPO_ROOT / "web/src/app/page.tsx",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower().replace("*", "")
        if "increase donations" in text:
            assert (
                "not claim" in text
                or "never claim" in text
                or "not proven to increase donations" in text
            ), f"Unqualified photo-tip donation claim in {path}"


def test_zero_live_petfinder_calls_and_zero_secrets() -> None:
    for path in _iter_code_files(("src", "scripts", "worker/src", "web/src")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "petfinder.my" not in text.lower(), f"Live petfinder.my reference in {path}"
        assert not SECRET_RE.search(text), f"Possible secret committed in {path}"

    for doc in (REPO_ROOT / "README.md", REPO_ROOT / "docs/WRITEUP.md", REPO_ROOT / "docs/COST_MODEL.md"):
        text = doc.read_text(encoding="utf-8")
        assert not SECRET_RE.search(text), f"Possible secret in {doc}"


def test_gitignore_excludes_competition_datasets() -> None:
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "petfinder-adoption-prediction/" in gi
    assert "petfinder-pawpularity-score/" in gi
