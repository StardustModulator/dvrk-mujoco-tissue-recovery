"""Package resources for editable installs and unpacked wheels."""
from importlib.resources import files
from pathlib import Path

# MuJoCo resolves <include>, <model> and meshdir relative to these files.
# Keep the installed directory intact instead of extracting single XMLs.
ASSET_DIR = Path(files("dvrk_tissue_recovery.assets"))
PSM_CLASSIC = ASSET_DIR / "psm_classic.xml"
TISSUE_FAST = ASSET_DIR / "tissue_fast.xml"
TISSUE_HIRES = ASSET_DIR / "tissue_hires.xml"
SCENE = ASSET_DIR / "scene.xml"


def asset_paths() -> dict[str, Path]:
    """Return the PSM, both specimens and the assembled scene keyed by stem."""
    return {p.stem: p for p in (PSM_CLASSIC, TISSUE_FAST, TISSUE_HIRES, SCENE)}


def tissue_path(tissue_mode: str = "fast") -> Path:
    if tissue_mode not in ("fast", "hires"):
        raise ValueError("tissue_mode must be 'fast' or 'hires'")
    return asset_paths()[f"tissue_{tissue_mode}"]
