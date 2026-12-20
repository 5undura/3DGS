"""Project and section folder paths (CONTRACT.md section 2). Paths are built only here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config as config_mod


@dataclass(frozen=True)
class SectionPaths:
    root: Path

    @property
    def path_json(self) -> Path: return self.root / "path.json"
    @property
    def frames(self) -> Path: return self.root / "frames"
    @property
    def frames_done(self) -> Path: return self.frames / "done.json"
    @property
    def colmap(self) -> Path: return self.root / "colmap"
    @property
    def priors(self) -> Path: return self.colmap / "priors.json"
    @property
    def db(self) -> Path: return self.colmap / "db.db"
    @property
    def sparse(self) -> Path: return self.colmap / "sparse"
    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def data_model(self) -> Path: return self.data / "sparse" / "0"
    @property
    def diagnose(self) -> Path: return self.root / "diagnose.json"
    @property
    def data_clean(self) -> Path: return self.root / "data_clean"
    @property
    def data_eval(self) -> Path: return self.root / "data_eval"      # train.eval_list: link folder pinning evaluation images
    @property
    def walls(self) -> Path: return self.root / "walls"
    @property
    def planes_json(self) -> Path: return self.walls / "planes.json"
    @property
    def textures(self) -> Path: return self.walls / "tex"
    @property
    def data_seed(self) -> Path: return self.root / "data_seed"
    @property
    def train(self) -> Path: return self.root / "train"
    def train_run(self, trainer: str, preset: str) -> Path: return self.train / f"{trainer}_{preset}"

    def train_runs(self, trainer: str, preset: str) -> list[tuple[int, Path]]:
        """Existing training folders [(number, path)] by number. <trainer>_<preset> = 1, _2, _3 ...
        Failed (_failed_<time>) and previous (_prev_<time>) folders are excluded since their names don't end in a number."""
        base = self.train_run(trainer, preset)
        out = []
        if self.train.is_dir():
            for d in self.train.iterdir():
                if not d.is_dir():
                    continue
                if d.name == base.name:
                    out.append((1, d))
                elif d.name.startswith(base.name + "_") and d.name[len(base.name) + 1:].isdigit():
                    n = int(d.name[len(base.name) + 1:])
                    if n >= 2:
                        out.append((n, d))
        return sorted(out)

    def latest_train_run(self, trainer: str, preset: str) -> Path:
        """Latest training folder (shared by fill, merge, report, train): highest number with splat.ply.
        A run with a launch record (train_run.json, 12-20) also needs stats.json, which train writes last: one that
        crashed before it is not finished. Runs of earlier versions have no record and count as before.
        Else the highest-numbered folder (unfinished); else the default folder (may not exist yet)."""
        runs = self.train_runs(trainer, preset)
        done = [d for _, d in runs if (d / "splat.ply").exists()
                and ((d / "stats.json").exists() or not (d / "train_run.json").exists())]
        if done:
            return done[-1]
        return runs[-1][1] if runs else self.train_run(trainer, preset)

    def new_train_run(self, trainer: str, preset: str) -> Path:
        """New folder for retraining: highest existing number + 1 (default folder if none). Existing folders untouched."""
        runs = self.train_runs(trainer, preset)
        if not runs:
            return self.train_run(trainer, preset)
        return self.train / f"{trainer}_{preset}_{runs[-1][0] + 1}"
    @property
    def scope_json(self) -> Path: return self.root / "scope.json"
    @property
    def fill(self) -> Path: return self.root / "fill"
    @property
    def fill_ply(self) -> Path: return self.fill / "holes_backdrop.ply"


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.cfg = config_mod.load(self.config_path)
        for sec in self.cfg.sections:          # relative video / photo paths are relative to the project folder
            for attr in ("video", "images"):
                v = getattr(sec, attr, None)
                if v and not Path(v).is_absolute():
                    here = self.root / v
                    if here.exists() or not Path(v).exists():     # (old projects run from their own folder still work)
                        setattr(sec, attr, str(here))

    @property
    def config_path(self) -> Path: return self.root / "project.yaml"
    @property
    def plan_json(self) -> Path: return self.root / "floorplan" / "plan.json"
    @property
    def plan_image(self) -> Path: return self.root / "floorplan" / "plan.png"
    @property
    def merged(self) -> Path: return self.root / "merged"
    @property
    def building_ply(self) -> Path: return self.merged / "building.ply"
    @property
    def layout_json(self) -> Path: return self.merged / "layout.json"
    @property
    def link(self) -> Path: return self.root / "link"                        # stages/link.py work folder
    @property
    def link_json(self) -> Path: return self.link / "link.json"              # per-section matrices + report
    @property
    def link_model(self) -> Path: return self.link / "building" / "sparse" / "0"   # all images, building coords
    @property
    def joint(self) -> Path: return self.root / "joint"
    @property
    def joint_ply(self) -> Path: return self.joint / "building.ply"          # final whole-building training
    @property
    def qa_json(self) -> Path: return self.root / "qa.json"

    def final_ply(self) -> Path:
        """joint/building.ply if joint applies (on, 2+ sections) and its result is at least as new as
        merged/building.ply, else merged/building.ply. An old joint result is not the final one after joint was
        turned off, a section was dropped, or merge was rebuilt (e.g. run --until merge)."""
        j, b = self.joint_ply, self.building_ply
        if not (self.cfg.joint.enabled and len(self.cfg.sections) > 1 and j.exists()):
            return b
        return j if not b.exists() or j.stat().st_mtime >= b.stat().st_mtime else b

    @property
    def report(self) -> Path: return self.root / "report.html"
    @property
    def logs(self) -> Path: return self.root / "logs"

    @property
    def has_space(self) -> bool:
        return self.plan_json.exists()

    def plan_problem(self) -> str | None:
        """'plan.json is invalid: <reason>. Fix it …' when plan.json exists but cannot be used, else None."""
        from . import schemas
        why = schemas.plan_problem(self.plan_json)
        return schemas.plan_invalid_message(why) if why else None

    def section(self, name: str) -> SectionPaths:
        names = [s.name for s in self.cfg.sections]
        if name not in names:
            raise KeyError(f"no section: {name} (available: {names})")
        return SectionPaths(self.root / "sections" / name)

    def sections(self) -> list[tuple[config_mod.Section, SectionPaths]]:
        return [(s, self.section(s.name)) for s in self.cfg.sections]

    def warnings(self) -> list[str]:
        out = []
        if not str(self.root).isascii():
            out.append(f"project path has non-ASCII characters: {self.root} (COLMAP/OpenCV may fail)")
        out += self.scope_warnings()
        out += self.plan_warnings()
        return out

    # splats are stored as float32: ~1e4 m from the origin a position step is ~1 mm, 4e6 m (UTM) ~0.5 m
    FAR_PLAN_M = 1e4

    def plan_warnings(self) -> list[str]:
        """Floor plans in survey coordinates (review 12-19: float32 splats lose cm-level precision far away)."""
        from . import schemas
        try:
            plan = schemas.load_plan(self.plan_json) if self.has_space else None
        except Exception:  # noqa: BLE001  (floor plan errors are reported elsewhere)
            return []
        far = max((max(abs(x), abs(y)) for r in (plan.rooms if plan else []) for x, y in r.floor), default=0.0)
        if far > self.FAR_PLAN_M:
            return [f"plan.json coordinates reach {far:,.0f} m from the origin: splats are stored as 32-bit floats, "
                    f"so positions there lose precision. Move the plan near (0, 0) (re-import with recenter)"]
        return []

    def scope_warnings(self) -> list[str]:
        """Check section capture scope (project.yaml rooms, scope.json): rooms not in the floor plan, conflicting entries."""
        from . import schemas, scope
        out = []
        unreadable = False
        try:
            plan = schemas.load_plan(self.plan_json) if self.has_space else None
        except Exception:  # noqa: BLE001  (floor plan errors are reported elsewhere: check, run, plan_problem)
            plan, unreadable = None, True
        for s, sp in self.sections():
            try:
                rooms, origin = scope.manual_rooms(s, sp)
            except scope.ScopeError as e:
                out.append(str(e))
                continue
            if not rooms:
                continue
            if plan is None:
                why = "plan.json unreadable (see the plan.json message)" if unreadable else "no plan.json"
                out.append(f"section {s.name}: capture scope ({origin}) {rooms} set but {why}; ignored")
                continue
            _, bad = scope.check_rooms(plan, rooms)
            if bad:
                out.append(f"section {s.name}: capture scope ({origin}) rooms {bad} not in plan.json")
        return out
