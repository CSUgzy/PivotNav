"""Import an SFT optimizer checkpoint without publishing a partial run."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from qwen_vl.memory.contract import canonical_sha256

RUNTIME_ARGS = frozenset(("frame_workers", "prefetch_steps", "prefetch_host_mib", "activation_checkpoint"))


def training_contract(run):
    """Hardware and read concurrency can change without changing optimizer semantics."""
    contract = {key: value for key, value in run.items() if key != "gpu"}
    if "args" in contract:
        contract["args"] = {key: value for key, value in run["args"].items()
                            if key not in RUNTIME_ARGS}
    return contract


def checkpoint_digest(run):
    return canonical_sha256(training_contract(run))


def validate_state_contract(state, run):
    version = state["version"]
    if version == 2:
        expected = canonical_sha256(run)
    elif version == 3:
        expected = checkpoint_digest(run)
    else:
        raise ValueError(f"Unsupported SFT training checkpoint version: {version}")
    if state["run_sha256"] != expected:
        raise ValueError("Training checkpoint and run configuration differ")


def resume_origin(source):
    if not source.is_file():
        raise FileNotFoundError(source)
    for parent in source.resolve().parents:
        if (parent / "run.json").is_file():
            return parent
    raise ValueError("Could not locate the originating SFT run")


def copy_journal(stream, target, size):
    with target.open("wb") as dest:
        while size:
            chunk = stream.read(min(size, 1 << 20))
            if not chunk:
                raise ValueError("Training journal is shorter than the saved checkpoint")
            dest.write(chunk)
            size -= len(chunk)


def published_snapshot(origin, run, step):
    """Resolve a completed export here or an export inherited from an earlier import."""
    snap = origin / "snapshots" / f"step_{step:06d}" / "checkpoint"
    if all((snap / name).is_file() for name in
           ("model.safetensors", "navigation.json", "calibration.json", "sft_run.json")):
        metadata = json.loads((snap / "sft_run.json").read_text())
        metadata.pop("shared_text_weights", None)
        if metadata == (run | {"step": step}):
            return True
    previous = origin / "resume_import.json"
    if previous.is_file():
        record = json.loads(previous.read_text())
        return record["published_step"] == step and record["run_sha256"] == canonical_sha256(run)
    return False


def import_state(source, origin, out, run, limit):
    """The caller holds the destination run lock. Publish run.json last."""
    if (out / "run.json").exists():
        raise FileExistsError(f"Resume destination already contains a run: {out}")
    original = json.loads((origin / "run.json").read_text())
    if training_contract(original) != training_contract(run):
        raise ValueError("Training checkpoint and run configuration differ")
    digest = canonical_sha256(original)
    pending = out / ".resume-import-pending.json"
    transaction = dict(source=str(source.resolve()), run_sha256=digest)
    if pending.exists():
        if json.loads(pending.read_text()) != transaction:
            raise ValueError("A different checkpoint import is pending in this destination")
    elif any((out / name).exists() for name in ("training.pt", "training_metrics.jsonl", "calibration.json",
                                                 "resume_import.json", "snapshots", "checkpoint")):
        raise FileExistsError(f"Resume destination already contains training artifacts: {out}")
    with source.open("rb") as state_file:
        state = torch.load(state_file, weights_only=True, map_location="cpu")
        validate_state_contract(state, original)
        step, size = state["step"], state["journal_bytes"]
        if not 0 <= step <= limit or size < 0:
            raise ValueError("Invalid checkpoint step or journal length for this run")
        del state
        state_file.seek(0)
        with (origin / "training_metrics.jsonl").open("rb") as journal, TemporaryDirectory(dir=out) as tmp:
            if os.fstat(journal.fileno()).st_size < size:
                raise ValueError("Training journal is shorter than the saved checkpoint")
            stage = Path(tmp)
            copy_journal(journal, stage / "training_metrics.jsonl", size)
            with (stage / "training.pt").open("wb") as dest:
                shutil.copyfileobj(state_file, dest, length=4 << 20)
            for name in ("calibration.json", "run.json"):
                shutil.copyfile(origin / name, stage / name)
            (stage / "resume_import.json").write_text(json.dumps(dict(
                source=str(source.resolve()), run_sha256=digest, step=step,
                published_step=step if published_snapshot(origin, original, step) else None)))
            for milestone in (200, 400, 600):
                report = origin / f"dev_step_{milestone:06d}.json"
                if milestone < step and report.is_file():
                    shutil.copyfile(report, stage / report.name)
                    drift = origin / f"drift_step_{milestone:06d}.json"
                    if drift.is_file():
                        shutil.copyfile(drift, stage / drift.name)
            # A retry may replace only the files from this same interrupted import.
            marker = stage / pending.name
            marker.write_text(json.dumps(transaction))
            marker.replace(pending)
            for file in stage.iterdir():
                if file.name != "run.json":
                    file.replace(out / file.name)
            (stage / "run.json").replace(out / "run.json")
            pending.unlink()
