"""Load and validate the verse dataset."""
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["chapter", "verse", "sanskrit", "english_meaning", "themes"]


class DatasetError(Exception):
    """Raised when the verse dataset is missing or malformed."""


def theme_list(themes):
    """Turn 'fear;motivation' into ['fear', 'motivation']."""
    return [t.strip().lower() for t in str(themes).split(";") if t.strip()]


def _build_search_text(row):
    tags = ", ".join(theme_list(row["themes"]))
    return f"{row['english_meaning']} Themes: {tags}"


def load_verses(path=None):
    """Load the CSV, validate it, and add verse_id and search_text columns."""
    from config import DATA_PATH

    path = Path(path or DATA_PATH)
    if not path.exists():
        raise DatasetError(f"Verse dataset not found at {path}")

    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception as exc:
        raise DatasetError(f"Could not read {path.name}: {exc}") from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(f"Dataset is missing columns: {', '.join(missing)}")

    df["chapter"] = pd.to_numeric(df["chapter"], errors="coerce")
    df["verse"] = pd.to_numeric(df["verse"], errors="coerce")
    if df[["chapter", "verse"]].isna().any().any():
        raise DatasetError("Every row needs a numeric chapter and verse number.")
    df["chapter"] = df["chapter"].astype(int)
    df["verse"] = df["verse"].astype(int)

    df = df[df["english_meaning"].str.strip() != ""].copy()
    if df.empty:
        raise DatasetError("No rows contain an English meaning.")

    df["verse_id"] = df["chapter"].astype(str) + "." + df["verse"].astype(str)
    if df["verse_id"].duplicated().any():
        dupes = df.loc[df["verse_id"].duplicated(), "verse_id"].unique().tolist()
        raise DatasetError(f"Duplicate verse references: {', '.join(dupes)}")

    df["search_text"] = df.apply(_build_search_text, axis=1)
    return df.reset_index(drop=True)
