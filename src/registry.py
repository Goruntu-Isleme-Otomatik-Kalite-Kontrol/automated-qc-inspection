"""Central category registry: which MVTec AD categories exist, their labels, kinds and configs."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

REGISTRY_PATH = Path("configs/categories.yaml")
KINDS = ("object", "texture")


@dataclass(frozen=True)
class Category:
    name: str
    label: str
    kind: str

    @property
    def display_label(self) -> str:
        """HMI label, e.g. 'Şişe (bottle)'."""
        return f"{self.label} ({self.name})"

    def config_path(self, track: str, config_dir: str | Path = "configs") -> Path:
        return Path(config_dir) / f"{self.name}_{track}.yaml"


@lru_cache(maxsize=None)
def _load(path: str) -> tuple[tuple[Category, ...], tuple[str, ...]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cats = tuple(Category(c["name"], c["label"], c["kind"]) for c in data["categories"])
    names = [c.name for c in cats]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate category names in {path}")
    bad = [c.name for c in cats if c.kind not in KINDS]
    if bad:
        raise ValueError(f"Unknown kind for {bad} in {path}; expected one of {KINDS}")
    return cats, tuple(data.get("tracks", ["cv", "nn"]))


def categories(path: str | Path = REGISTRY_PATH) -> tuple[Category, ...]:
    return _load(str(path))[0]


def tracks(path: str | Path = REGISTRY_PATH) -> tuple[str, ...]:
    return _load(str(path))[1]


def get_category(name: str, path: str | Path = REGISTRY_PATH) -> Category:
    for c in categories(path):
        if c.name == name:
            return c
    raise KeyError(f"Unknown category {name!r}; see {path}")


def config_status(config_path: str | Path) -> str:
    """'pending_calibration' for a config whose thresholds are not calibrated yet, else 'ready'."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return "pending_calibration" if cfg.get("status") == "pending_calibration" else "ready"


def benchmark_configs(
    names: list[str] | None = None,
    track_filter: list[str] | None = None,
    path: str | Path = REGISTRY_PATH,
    config_dir: str | Path = "configs",
    require_existing: bool = True,
    include_pending: bool = False,
) -> list[str]:
    """Config paths in registry order (category, then track). Missing files are skipped unless
    require_existing is False; an explicitly requested category without configs raises.
    Configs pending calibration are left out unless include_pending is True (calibration)."""
    wanted = list(names) if names else [c.name for c in categories(path)]
    use_tracks = list(track_filter) if track_filter else list(tracks(path))
    known = {c.name for c in categories(path)}
    unknown = [n for n in wanted if n not in known]
    if unknown:
        raise KeyError(f"Unknown categories {unknown}; see {path}")
    out = []
    for c in categories(path):
        if c.name not in wanted:
            continue
        found = [c.config_path(t, config_dir) for t in use_tracks]
        existing = [p for p in found if p.exists()]
        if names and require_existing and len(existing) < len(found):
            missing = [str(p) for p in found if not p.exists()]
            raise FileNotFoundError(f"Requested category {c.name!r} has no config: {missing}")
        chosen = existing if require_existing else found
        if not include_pending:
            pending = [p for p in chosen if p.exists() and config_status(p) == "pending_calibration"]
            if names and pending:
                raise ValueError(f"Requested configs are pending calibration: {[str(p) for p in pending]}")
            chosen = [p for p in chosen if p not in pending]
        out.extend(str(p) for p in chosen)
    return out


def hmi_categories(path: str | Path = REGISTRY_PATH, config_dir: str | Path = "configs") -> list[Category]:
    """Categories the HMI offers: both tracks have a config and neither is pending calibration."""
    out = []
    for c in categories(path):
        paths = [c.config_path(t, config_dir) for t in tracks(path)]
        if all(p.exists() and config_status(p) == "ready" for p in paths):
            out.append(c)
    return out
