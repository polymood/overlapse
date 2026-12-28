"""What is remembered from one start to the next."""
import json
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QSettings

MOST_RECENT = 8
PER_PROJECT = "folder", "name"          # export options that are not remembered


def recall(name, otherwise=None):
    try:
        return json.loads(QSettings("overlapse", "overlapse").value(name))
    except (TypeError, ValueError):
        return otherwise


def remember(name, value):
    QSettings("overlapse", "overlapse").setValue(name, json.dumps(value))


def remember_export(options):
    remember("export", {name: value for name, value in asdict(options).items() if name not in PER_PROJECT})


def recall_export(options):
    """Fill in the choices made last time."""
    for name, value in recall("export", {}).items():
        if name not in PER_PROJECT and type(value) is type(getattr(options, name, None)):
            setattr(options, name, value)


def recent_projects():
    return [path for path in recall("recent", []) if Path(path).exists()]


def remember_project(path):
    path = str(Path(path).resolve())
    remember("recent", [path, *(p for p in recent_projects() if p != path)][:MOST_RECENT])
