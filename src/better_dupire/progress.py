"""Terminal progress and atomic, machine-readable status for long PowerShell jobs."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json, os, time
from tqdm import tqdm


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.03)


def save_csv(df, path):
    temp = path.with_name("_" + path.name)
    df.to_csv(temp, index=False)
    os.replace(temp, path)


class Progress:
    def __init__(self, path, stages, show):
        self.path = Path(path)
        self.start = time.monotonic()
        self.stages = stages
        self.no = 0
        self.show = show
        self.state = {}
        self.bar = None
        self.last = 0.0

    def log(self, status):
        now = time.monotonic()
        self.state.update(
            status=status,
            updated_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_s=round(now - self.start, 2),
            pid=os.getpid(),
            stage=self.no,
            stages=self.stages,
        )
        write_json(self.path / "status.json", self.state)
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.state, ensure_ascii=False) + "\n")
        self.last = now

    @contextmanager
    def stage(self, title, total=1, unit="lot"):
        self.no += 1
        label = f"[{self.no:02d}/{self.stages:02d}] {title}"
        self.state = dict(
            title=title, done=0, total=total, detail="", stage_pct=0.0, stage_eta_s=None
        )
        self.t0 = time.monotonic()
        self.log("running")
        if not self.show:
            print(label, flush=True)
        self.bar = tqdm(
            total=total,
            desc=label,
            unit=unit,
            dynamic_ncols=True,
            ascii=os.name == "nt",
            mininterval=0.25,
            disable=not self.show,
            leave=True,
        )
        try:
            yield self.tick
            if self.state["done"] != total:
                raise RuntimeError("Incomplete progress count for " + title)
            self.log("stage_complete")
        finally:
            self.bar.close()
            self.bar = None

    def tick(self, n=1, detail=""):
        done = self.state["done"] + n
        total = self.state["total"]
        elapsed = time.monotonic() - self.t0
        self.state.update(
            done=done,
            stage_pct=round(100 * done / max(total, 1), 2),
            detail=str(detail),
            stage_eta_s=round(elapsed * (total - done) / done, 1) if done else None,
        )
        if detail:
            self.bar.set_postfix_str(str(detail), refresh=False)
        self.bar.update(n)
        if time.monotonic() - self.last > 0.6 or done == total:
            self.log("running")

    def walk(self, seq):
        for x in seq:
            yield x
            self.tick(1, x[0])
