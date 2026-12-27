"""What can my PC do?, on the Check this PC page: starts the test (`nitro.pc_power`, as a program of its own),
says how far it is and hands over its answer."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from nitro import pc_power, update
from nitro.dashboard.jobs import Jobs
from nitro.dashboard.jobs import ending as job_ending
from nitro.dashboard.safe import safe as _safe

TEST = ".pc-test"  # the jobs list's name


class PcApi:
    """Mixed into `Api`: every public method is callable from the page."""

    _project: Path
    _runs: Path
    _jobs: Jobs

    @_safe
    def pc_test_start(self) -> dict[str, Any]:
        """Starts the test. Refused while a bot trains or the ladder plays: each would slow the other, and
        the answer would be too low."""
        job = self._jobs.get(TEST, "test")
        if job is not None and not job.done:
            return {"started": True}
        if names := update.trainers(self._runs):
            who = names[0] if len(names) == 1 else f"{len(names)} bots"
            return {
                "error": f"{who} {'is' if len(names) == 1 else 'are'} training now. The test would slow "
                "that down, and its own answer would be too low. Stop and save first, or test later"
            }
        if busy := update.busy(self._runs):
            return {"error": busy}
        folder = pc_power.folder_of(self._runs)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / pc_power.PROGRESS).unlink(missing_ok=True)
        self._start_fresh(TEST, pc_power.FOLDER, ["pc-test", "--runs", str(self._runs)], "test")  # type: ignore[attr-defined]
        return {"started": True}

    @_safe
    def pc_test_state(self) -> dict[str, Any]:
        """{"state": "none", "running" or "failed", "result": the newest answer or None}; while it runs what
        it does and how far it is, and why it failed."""
        out: dict[str, Any] = {"state": "none", "result": pc_power.result(self._runs)}
        job = self._jobs.get(TEST, "test")
        if job is None or job.stopped:
            return out
        if not job.done:
            return out | {"state": "running"} | pc_power.progress(self._runs)
        if job.code == 0:
            return out
        return out | {"state": "failed"} | job_ending(job).view("why")

    @_safe
    def pc_test_stop(self) -> dict[str, Any]:
        job = self._jobs.get(TEST, "test")
        if job is not None and not job.done:
            job.stopped = True
            job.process.terminate()
            job.process.wait(timeout=20)
        folder = pc_power.folder_of(self._runs)
        shutil.rmtree(folder / "bots", ignore_errors=True)
        (folder / pc_power.PROGRESS).unlink(missing_ok=True)
        return {"stopped": True}
