"""Loads config/station.yaml (or $IMITATE_DEPLOY_CONFIG). Relative paths resolve against packages/deploy/.

A config file may start from another one: `extends: station.yaml` (relative to the file's own folder) loads that
first and merges this file's keys over it, nested mappings key by key, everything else (lists, values) replaced.
So a variant (e.g. config/station_palm_grasp.yaml) holds only what differs from station.yaml.
"""
import os
from pathlib import Path

import yaml

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = DEPLOY_ROOT / "config" / "station.yaml"


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_file(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"config extends loop: {' -> '.join(map(str, (*seen, path)))}")
    with open(path) as f:
        conf = yaml.safe_load(f) or {}
    parent = conf.pop("extends", None)
    if parent is None:
        return conf
    return _merge(_load_file(path.parent / parent, (*seen, path)), conf)


def current_path():
    """The config this process started with, as given ($IMITATE_DEPLOY_CONFIG, e.g. config/station_scripted.yaml)."""
    return os.environ.get("IMITATE_DEPLOY_CONFIG") or "config/station.yaml"


def profiles(conf):
    """station.profiles: {label: config path} (the GUI's object choice; the tracker and the policy reload)."""
    return dict((conf.get("station") or {}).get("profiles") or {})


def load(path=None):
    path = Path(path or os.environ.get("IMITATE_DEPLOY_CONFIG") or DEFAULT_CONFIG).expanduser()
    if not path.is_absolute() and not path.exists():
        path = DEPLOY_ROOT / path          # e.g. IMITATE_DEPLOY_CONFIG=config/station_palm_grasp.yaml from anywhere
    return _load_file(path)


def resolve(p):
    """Absolute path for a config entry given relative to packages/deploy/."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else DEPLOY_ROOT / p
