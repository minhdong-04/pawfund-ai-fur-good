"""PawFund ML package."""

from __future__ import annotations

from pathlib import Path

__all__ = ["resolve_dataset_dir"]


def resolve_dataset_dir(dataset_name: str, explicit: str | Path | None = None) -> Path:
    """Resolve dataset directory across local and Kaggle input paths.

    Search order:
      1. `explicit` if provided and exists
      2. `./{dataset_name}` (local workspace)
      3. `/kaggle/input/{dataset_name}`
      4. `/kaggle/input/petfinder-ai-fur-good/{dataset_name}`
      5. `/kaggle/input/competitions/petfinder-ai-fur-good/{dataset_name}`
    """
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            Path.cwd() / dataset_name,
            Path("/kaggle/input") / dataset_name,
            Path("/kaggle/input/petfinder-ai-fur-good") / dataset_name,
            Path("/kaggle/input/competitions/petfinder-ai-fur-good") / dataset_name,
        ]
    )

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Dataset '{dataset_name}' not found. Searched: {searched}")
