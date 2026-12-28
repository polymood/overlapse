"""Saving and opening projects: a JSON file with every setting and the solved cameras, but not the photos."""
import json
import os
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from .alignment.background import subject_mask
from .alignment.cameras import FlatCameras, PanoramaCameras
from .alignment.frames import load_frames
from .draft import make_draft
from .export import ExportOptions
from .outline import Outline
from .progress import silent
from .rendering.cutouts import Cut
from .rendering.tone import Tone

EXTENSION = ".overlapse"
VERSION = 1
PLAIN_FIELDS = ("paths", "turns", "kind", "background", "background_tolerance", "background_confirmed",
                "locked_fits", "mode", "keep_whole", "holes", "trim")


def save_project(project, path):
    data = {name: getattr(project, name) for name in PLAIN_FIELDS}
    data.update(version=VERSION, tone=asdict(project.tone), export_options=asdict(project.export_options), cameras=None,
                cuts=[asdict(cut) for cut in project.cuts])
    if project.is_aligned:
        data.update(cameras={"panorama": project.is_scenery, **_to_plain(project.cameras)},
                    placed=[int(i) for i in project.placed],
                    outline=_to_plain(project.outline),
                    marks_outline=_to_plain(project.marks_outline), raised=[_to_plain(area) for area in project.raised])
    unfinished = Path(f"{path}.part")
    unfinished.write_text(json.dumps(data))
    os.replace(unfinished, path)


def open_project(project, path, report=silent):
    """Fill `project` from a file. Leaves it as it was if that fails."""
    try:
        data = json.loads(Path(path).read_text())
        version = data.get("version")
    except (ValueError, AttributeError):
        raise ValueError(f"{Path(path).name} is not an Overlapse project.") from None
    if version != VERSION:
        raise ValueError("This project was made by a different version of Overlapse.")
    missing = [p for p in data["paths"] if not Path(p).exists()]
    if missing:
        raise ValueError(f"{len(missing)} photos are missing, first one: {missing[0]}")
    frames = load_frames(data["paths"], report, data["turns"])

    project._reset()
    for name in PLAIN_FIELDS:
        setattr(project, name, data[name])
    project.frames = frames
    project.holes = [tuple(hole) for hole in data["holes"]]
    project.keep_whole = [tuple(box) for box in data["keep_whole"]]
    project.tone, project.export_options = Tone(**data["tone"]), ExportOptions(**data["export_options"])
    if data["cameras"]:
        model = PanoramaCameras if data["cameras"].pop("panorama") else FlatCameras
        project.cameras = _from_plain(model, data["cameras"])
        project.placed = data["placed"]
        project.placed_frames = [frames[i] for i in project.placed]
        for frame in frames:
            frame.mask = subject_mask(frame.image, project.background, project.background_tolerance)
        project.outline = _from_plain(Outline, data["outline"])
        project.cuts = [Cut(**cut) for cut in data.get("cuts", [])]                 # not in older files
        if data.get("marks_outline"):
            project.marks_outline = _from_plain(Outline, data["marks_outline"])
        project.raised = [_from_plain(Outline, area) for area in data["raised"]]
        project.draft = make_draft(project.placed_frames, project.cameras)


def _to_plain(value):
    """Dataclasses and arrays -> what JSON can hold."""
    if hasattr(value, "__dataclass_fields__"):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {key: _to_plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


def _from_plain(cls, data):
    """Rebuild a dataclass; its fields say which values are arrays."""
    values = {}
    for f in fields(cls):
        value = data[f.name]
        if f.name == "curves":
            value = {side: np.array(curve) for side, curve in value.items()}
        elif f.type is np.ndarray and value is not None:
            value = np.array(value)
        values[f.name] = value
    return cls(**values)
