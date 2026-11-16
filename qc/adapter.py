"""CVAT adapter: CVAT API (via cvat-sdk) -> common data structures (qc.model).

Two stages, so that conversion can be tested offline:
  1. ``fetch_raw(client, job_id)``  -> plain dict (JSON-serializable dump of the API responses)
  2. ``from_raw(raw)``              -> JobData (pure function, no network)

Tracks are expanded into one Shape per frame. The API only returns keyframes, so
in-between frames are linearly interpolated here.
"""

from __future__ import annotations

import bisect
import json
import math
import os
from pathlib import Path
from typing import Any

from qc.model import AttributeSpec, FrameInfo, JobData, LabelSpec, Point, Shape

RAW_FORMAT = "cvat-auto-qc/raw-v1"


# ---------------------------------------------------------------------------------
# Stage 1: fetch from CVAT
# ---------------------------------------------------------------------------------


def connect(url: str | None = None, user: str | None = None, password: str | None = None,
            access_token: str | None = None):
    """Create a cvat-sdk client. Missing arguments are read from the environment (.env)."""
    from cvat_sdk import make_client

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    url = url or os.getenv("CVAT_URL", "http://localhost:8080")
    access_token = access_token or os.getenv("CVAT_ACCESS_TOKEN") or None
    if access_token:
        return make_client(url, access_token=access_token)
    user = user or os.getenv("CVAT_USER")
    password = password or os.getenv("CVAT_PASSWORD")
    if not user or not password:
        raise RuntimeError("Thiếu thông tin đăng nhập CVAT: đặt CVAT_USER/CVAT_PASSWORD trong .env")
    return make_client(url, credentials=(user, password))


def fetch_raw(client, job_id: int) -> dict[str, Any]:
    job = client.jobs.retrieve(job_id)
    raw = {
        "format": RAW_FORMAT,
        "job": job._model.to_dict(),
        "meta": job.get_meta().to_dict(),
        "labels": [lb.to_dict() for lb in job.get_labels()],
        "annotations": job.get_annotations().to_dict(),
    }
    # Round-trip through JSON so the result is plain data (dates -> str).
    return json.loads(json.dumps(raw, default=str))


def save_raw(raw: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")


def load_raw(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------
# Stage 2: convert
# ---------------------------------------------------------------------------------


class _Schema:
    def __init__(self, labels_raw: list[dict]):
        self.label_name: dict[int, str] = {}
        self.attr_name: dict[int, str] = {}
        self.specs: dict[str, LabelSpec] = {}
        children: list[dict] = []

        for lb in labels_raw:
            self.label_name[lb["id"]] = lb["name"]
            for a in lb.get("attributes") or []:
                self.attr_name[a["id"]] = a["name"]
            for sl in lb.get("sublabels") or []:
                self.label_name[sl["id"]] = sl["name"]
                for a in sl.get("attributes") or []:
                    self.attr_name[a["id"]] = a["name"]
            if lb.get("parent_id") or lb.get("has_parent"):
                children.append(lb)
                continue
            self.specs[lb["name"]] = LabelSpec(
                name=lb["name"],
                type=lb.get("type") or "any",
                attributes={
                    a["name"]: AttributeSpec(
                        name=a["name"],
                        input_type=a.get("input_type", "text"),
                        values=[str(v) for v in a.get("values") or []],
                        default=str(a.get("default_value", "")),
                        mutable=bool(a.get("mutable", False)),
                    )
                    for a in lb.get("attributes") or []
                },
                sublabels=[sl["name"] for sl in lb.get("sublabels") or []],
            )

        # Sublabels may also be listed as separate labels with parent_id.
        parents = {lb["id"]: lb["name"] for lb in labels_raw}
        for ch in children:
            pname = parents.get(ch.get("parent_id"))
            if pname in self.specs and ch["name"] not in self.specs[pname].sublabels:
                self.specs[pname].sublabels.append(ch["name"])

    def label(self, label_id: int) -> str:
        return self.label_name.get(label_id, f"<unknown label {label_id}>")

    def attrs(self, items: list[dict] | None) -> dict[str, str]:
        out = {}
        for a in items or []:
            out[self.attr_name.get(a["spec_id"], f"<unknown attr {a['spec_id']}>")] = str(a["value"])
        return out


def _frames(job: dict, meta: dict) -> dict[int, FrameInfo]:
    start, stop = int(job["start_frame"]), int(job["stop_frame"])
    fm = meta.get("frames") or []
    deleted = set(meta.get("deleted_frames") or [])
    included = meta.get("included_frames")
    n = stop - start + 1

    if len(fm) == n:
        indexed = {start + i: f for i, f in enumerate(fm)}
    elif len(fm) == 1:  # video: one entry for every frame
        indexed = {start + i: fm[0] for i in range(n)}
    else:  # meta covers a wider range (e.g. whole task)
        base = int(meta.get("start_frame", 0))
        indexed = {base + i: f for i, f in enumerate(fm) if start <= base + i <= stop}

    out = {}
    for idx, f in indexed.items():
        if idx in deleted or (included is not None and idx not in included):
            continue
        out[idx] = FrameInfo(index=idx, name=f.get("name", str(idx)),
                             width=int(f.get("width", 0)), height=int(f.get("height", 0)))
    return out


def _lerp(a: list[float], b: list[float], t: float) -> list[float]:
    return [x + (y - x) * t for x, y in zip(a, b)]


class _Keyframes:
    """Keyframes of one (sub)track, queried per frame like CVAT does."""

    def __init__(self, shapes: list[dict], interpolable: bool):
        self.kfs = sorted(shapes, key=lambda s: s["frame"])
        self.frames = [k["frame"] for k in self.kfs]
        self.interpolable = interpolable

    @property
    def first(self) -> int | None:
        return self.frames[0] if self.frames else None

    def at(self, frame: int) -> dict | None:
        """State at ``frame``: dict with points/occluded/outside/rotation/keyframe/index, or None."""
        i = bisect.bisect_right(self.frames, frame) - 1
        if i < 0:
            return None
        prev = self.kfs[i]
        state = {
            "points": list(prev.get("points") or []),
            "occluded": bool(prev.get("occluded", False)),
            "outside": bool(prev.get("outside", False)),
            "rotation": float(prev.get("rotation", 0.0) or 0.0),
            "keyframe": prev["frame"] == frame,
            "index": i,
        }
        if state["keyframe"] or state["outside"] or not self.interpolable:
            return state
        if i + 1 < len(self.kfs):
            nxt = self.kfs[i + 1]
            # CVAT keeps the previous position when the next keyframe hides the object.
            if not nxt.get("outside", False):
                pa, pb = prev.get("points") or [], nxt.get("points") or []
                t = (frame - prev["frame"]) / (nxt["frame"] - prev["frame"])
                if len(pa) == len(pb):  # polygons with different vertex counts: hold (approximation)
                    state["points"] = _lerp(pa, pb, t)
                state["rotation"] = state["rotation"] + (float(nxt.get("rotation", 0.0) or 0.0) - state["rotation"]) * t
        return state

    def attrs_until(self, index: int, schema: _Schema) -> dict[str, str]:
        """Mutable attributes: the latest value from keyframes up to ``index``."""
        out: dict[str, str] = {}
        for k in self.kfs[: index + 1]:
            out.update(schema.attrs(k.get("attributes")))
        return out


def _expand_track(tr: dict, schema: _Schema, frames: dict[int, FrameInfo]) -> list[Shape]:
    label = schema.label(tr["label_id"])
    shapes = tr.get("shapes") or []
    ttype = shapes[0]["type"] if shapes else ("skeleton" if tr.get("elements") else "points")
    interpolable = ttype not in ("mask",)
    parent = _Keyframes(shapes, interpolable)
    elements = [
        (schema.label(el["label_id"]), _Keyframes(el.get("shapes") or [], True)) for el in tr.get("elements") or []
    ]
    track_attrs = schema.attrs(tr.get("attributes"))

    out: list[Shape] = []
    for f in sorted(frames):
        st = parent.at(f)
        if parent.first is None:  # skeleton track without own keyframes: visible if any element is
            el_states = [k.at(f) for _, k in elements]
            if not any(s and not s["outside"] for s in el_states):
                continue
            st = {"points": [], "occluded": False, "outside": False, "rotation": 0.0, "keyframe": False, "index": -1}
        if st is None or st["outside"]:
            continue

        points: list[Point] = []
        any_el_key = False
        for name, kf in elements:
            es = kf.at(f)
            if es is None:
                points.append(Point(name, math.nan, math.nan, outside=True))
                continue
            x, y = (es["points"] + [math.nan, math.nan])[:2]
            points.append(Point(name, x, y, occluded=es["occluded"], outside=es["outside"]))
            any_el_key = any_el_key or es["keyframe"]

        attrs = dict(track_attrs)
        if st["index"] >= 0:
            attrs.update(parent.attrs_until(st["index"], schema))
        out.append(
            Shape(
                uid=f"t{tr.get('id')}",
                frame=f,
                label=label,
                type=ttype,
                coords=st["points"] if ttype != "skeleton" else [],
                attributes=attrs,
                occluded=st["occluded"],
                outside=False,
                rotation=st["rotation"],
                points=points,
                track_id=tr.get("id"),
                group=tr.get("group") or None,
                keyframe=st["keyframe"] or any_el_key,
                cvat_id=tr.get("id"),
            )
        )
    return out


def from_raw(raw: dict[str, Any]) -> JobData:
    job, meta, ann = raw["job"], raw["meta"], raw["annotations"]
    schema = _Schema(raw["labels"])
    frames = _frames(job, meta)

    shapes: list[Shape] = []
    for i, sh in enumerate(ann.get("shapes") or []):
        if sh["frame"] not in frames:
            continue
        sid = sh.get("id")
        pts = []
        for el in sh.get("elements") or []:
            x, y = (list(el.get("points") or []) + [math.nan, math.nan])[:2]
            pts.append(Point(schema.label(el["label_id"]), x, y,
                             occluded=bool(el.get("occluded", False)), outside=bool(el.get("outside", False))))
        shapes.append(
            Shape(
                uid=f"s{sid if sid is not None else f'#{i}'}",
                frame=sh["frame"],
                label=schema.label(sh["label_id"]),
                type=sh["type"],
                coords=list(sh.get("points") or []) if sh["type"] != "skeleton" else [],
                attributes=schema.attrs(sh.get("attributes")),
                occluded=bool(sh.get("occluded", False)),
                outside=bool(sh.get("outside", False)),
                rotation=float(sh.get("rotation", 0.0) or 0.0),
                points=pts,
                group=sh.get("group") or None,
                cvat_id=sid,
            )
        )

    for i, tg in enumerate(ann.get("tags") or []):
        if tg["frame"] not in frames:
            continue
        tid = tg.get("id")
        shapes.append(
            Shape(
                uid=f"g{tid if tid is not None else f'#{i}'}",
                frame=tg["frame"],
                label=schema.label(tg["label_id"]),
                type="tag",
                attributes=schema.attrs(tg.get("attributes")),
                cvat_id=tid,
            )
        )

    for tr in ann.get("tracks") or []:
        shapes.extend(_expand_track(tr, schema, frames))

    assignee = job.get("assignee")
    return JobData(
        job_id=job.get("id"),
        task_id=job.get("task_id"),
        task_name=job.get("task_name"),
        project_id=job.get("project_id"),
        project_name=job.get("project_name"),
        frames=frames,
        shapes=shapes,
        labels=schema.specs,
        assignee=assignee.get("username") if isinstance(assignee, dict) else None,
        stage=job.get("stage"),
        state=job.get("state"),
    )


def load_job(client, job_id: int) -> JobData:
    return from_raw(fetch_raw(client, job_id))
