"""Opt-in, committed group-boundary state for the existing Phase C trainer.

Only checkpoints written by this project in a trusted local output directory
may be loaded: state.pt includes Python/NumPy state and uses torch's pickle
loader (weights_only=False). This is not an untrusted model import facility.
There is no scheduler in Phase C: the constant learning rate and the explicit
``scheduler=None`` marker are part of the resume contract.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import tempfile
import uuid


SCHEMA = "phase_c_group_boundary_v1"
LOG_SCHEMA = "committed_append_prefix_v1"
BOUNDARY_NAME = re.compile(r"group_([0-9]{6,})(?:_([0-9a-f]{32}))?")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(path: Path, length: int | None = None):
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as handle:
        while remaining is None or remaining:
            block = handle.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not block:
                if remaining:
                    raise ValueError(f"Missing committed log prefix: {path.name}")
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    return digest.hexdigest()


def _fsync_directory(path: Path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json_new(path: Path, value):
    with path.open("xb") as handle:
        handle.write(_json(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _local_file(output: Path, value) -> tuple[str, Path]:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = output / candidate
    # No symlinked log/checkpoint inputs: a resume operation only owns output.
    if candidate.is_symlink():
        raise ValueError("Symlinked resume/log input is forbidden")
    resolved = candidate.resolve()
    try:
        rel = str(resolved.relative_to(output.resolve()))
    except ValueError as exc:
        raise ValueError("Resume/log input must be inside this output") from exc
    if rel == ".":
        raise ValueError("Expected a file inside output")
    return rel, resolved


def _validate_progress(progress):
    if not isinstance(progress, dict):
        raise ValueError("Missing resume progress")
    groups = progress.get("completed_groups")
    steps = progress.get("optimizer_steps")
    if (type(groups) is not int or groups < 1 or type(steps) is not int
            or not 0 <= steps <= groups or "next_group" not in progress):
        raise ValueError("Invalid completed-group/update/next-group state")
    _json(progress)


def capture_rng(device):
    """Capture only actual device RNGs; CPU calls do not initialize MPS/CUDA."""
    import numpy as np
    import torch

    kind = str(device).split(":", 1)[0]
    if kind not in {"cpu", "cuda", "mps"}:
        raise ValueError("Resume requires a resolved cpu/cuda/mps device")
    value = {"schema": "python_numpy_torch_rng_v1", "device_type": kind,
             "python_version": platform.python_version(),
             "torch_version": torch.__version__, "numpy_version": np.__version__,
             "python": random.getstate(), "numpy": np.random.get_state(),
             "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": None,
             "torch_mps": None}
    if torch.cuda.is_initialized():
        value["torch_cuda"] = [state.clone().cpu() for state in torch.cuda.get_rng_state_all()]
    if kind == "cuda" and value["torch_cuda"] is None:
        raise ValueError("CUDA policy has no initialized RNG state")
    if kind == "mps":
        if not (hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state")
                and hasattr(torch.mps, "set_rng_state")):
            raise ValueError("MPS RNG get/set unsupported; cannot promise resume")
        value["torch_mps"] = torch.mps.get_rng_state().clone().cpu()
    return value


def _validate_rng(value, device=None):
    import numpy as np
    import torch

    required = {"schema", "device_type", "python_version", "torch_version",
                "numpy_version", "python", "numpy", "torch_cpu", "torch_cuda", "torch_mps"}
    if not isinstance(value, dict) or not required <= value.keys():
        raise ValueError("Incomplete RNG state; weight-only recovery is forbidden")
    if value["schema"] != "python_numpy_torch_rng_v1":
        raise ValueError("Unknown RNG state schema")
    if (value["python_version"] != platform.python_version()
            or value["torch_version"] != torch.__version__
            or value["numpy_version"] != np.__version__):
        raise ValueError("Resume RNG library versions differ")
    if device is not None and value["device_type"] != str(device).split(":", 1)[0]:
        raise ValueError("Resume RNG device differs")
    if value["device_type"] not in {"cpu", "cuda", "mps"}:
        raise ValueError("Unknown RNG device")
    # Validate without changing the current process's random streams.
    try:
        random.Random().setstate(value["python"])
        np.random.RandomState(0).set_state(value["numpy"])
    except Exception as exc:
        raise ValueError("Invalid Python/NumPy RNG state") from exc
    states = [value["torch_cpu"]]
    if value["torch_cuda"] is not None:
        if not isinstance(value["torch_cuda"], list) or not value["torch_cuda"]:
            raise ValueError("Invalid CUDA RNG states")
        states.extend(value["torch_cuda"])
    if value["torch_mps"] is not None:
        states.append(value["torch_mps"])
    if any(not isinstance(s, torch.Tensor) or s.dtype != torch.uint8
           or s.ndim != 1 or s.numel() == 0 for s in states):
        raise ValueError("Invalid Torch RNG tensor")
    try:
        torch.Generator(device="cpu").set_state(value["torch_cpu"])
    except Exception as exc:
        raise ValueError("Invalid CPU Torch generator state") from exc
    if value["device_type"] == "cuda" and value["torch_cuda"] is None:
        raise ValueError("Missing policy CUDA RNG state")
    if value["device_type"] == "mps" and value["torch_mps"] is None:
        raise ValueError("Missing policy MPS RNG state")


def restore_rng(value, device):
    """Call last, after constructing/loading the model and optimizer."""
    import numpy as np
    import torch

    _validate_rng(value, device)
    if value["torch_cuda"] is not None:
        if not torch.cuda.is_available() or len(value["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count unavailable/different")
    if value["torch_mps"] is not None and not (
            hasattr(torch, "mps") and hasattr(torch.mps, "set_rng_state")
            and torch.backends.mps.is_available()):
        raise ValueError("MPS RNG restoration unavailable")
    torch.set_rng_state(value["torch_cpu"])
    if value["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(value["torch_cuda"])
    if value["torch_mps"] is not None:
        torch.mps.set_rng_state(value["torch_mps"])
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])


def _log_metadata(output, log_paths):
    values = log_paths.values() if isinstance(log_paths, dict) else log_paths
    result = {}
    for path in values:
        relative, resolved = _local_file(output, path)
        if relative in result or not resolved.is_file():
            raise ValueError("Missing/duplicate append log")
        with resolved.open("rb") as handle:
            os.fsync(handle.fileno())
        size = resolved.stat().st_size
        if size:
            with resolved.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    raise ValueError("Checkpoint log must end at a complete JSONL row")
        result[relative] = {"schema": LOG_SCHEMA, "bytes": size, "sha256": _sha(resolved)}
    if not result:
        raise ValueError("Resume requires committed append logs")
    return result


def _check_logs(output, commits):
    if not isinstance(commits, dict) or not commits:
        raise ValueError("Missing committed log prefixes")
    tails = {}
    for name, record in commits.items():
        rel, path = _local_file(output, name)
        if rel != name or not path.is_file():
            raise ValueError("Missing committed log prefix")
        size = record.get("bytes")
        if record.get("schema") != LOG_SCHEMA or type(size) is not int or size < 0:
            raise ValueError("Invalid committed log offset")
        actual_size = path.stat().st_size
        if actual_size < size:
            raise ValueError(f"Missing committed log prefix: {name}")
        if _sha(path, size) != record.get("sha256"):
            raise ValueError(f"Changed committed log prefix: {name}")
        tails[name] = actual_size - size
    return tails


def _committed_metadata(root, contract):
    """Read the one committed generation; orphan directories are not commits."""
    pointer_path = root / "LATEST.json"
    if pointer_path.is_symlink():
        raise ValueError("Symlinked checkpoint pointer is forbidden")
    pointer = json.loads(pointer_path.read_text())
    name = pointer.get("checkpoint", "")
    matched = BOUNDARY_NAME.fullmatch(name)
    if pointer.get("schema") != SCHEMA or matched is None:
        raise ValueError("Invalid checkpoint commit pointer")
    directory = root / name
    if directory.is_symlink():
        raise ValueError("Symlinked checkpoint boundary is forbidden")
    meta_path = directory / "metadata.json"
    if meta_path.is_symlink():
        raise ValueError("Symlinked checkpoint metadata is forbidden")
    if _sha(meta_path) != pointer.get("metadata_sha256"):
        raise ValueError("Checkpoint metadata does not match committed pointer")
    meta = json.loads(meta_path.read_text())
    if meta.get("schema") != SCHEMA or meta.get("checkpoint") != name:
        raise ValueError("Invalid checkpoint metadata schema/identity")
    expected = hashlib.sha256(_json(contract)).hexdigest()
    if meta.get("contract_sha256") != expected or _json(meta.get("contract")) != _json(contract):
        raise ValueError("Resume contract/config/ordered data mismatch")
    _validate_progress(meta.get("progress"))
    if int(matched.group(1)) != meta["progress"]["completed_groups"]:
        raise ValueError("Checkpoint directory/group offset differs")
    if meta.get("lr_policy") != "constant_no_scheduler" or meta.get("scheduler", "missing") is not None:
        raise ValueError("Resume scheduler/learning-rate policy differs")
    return directory, meta


def save_boundary(output, model, optimizer, contract, progress, initial_hash, log_paths):
    """Durably write immutable state, then atomically advance the commit pointer.

    Callers must first flush all Python append handles. Failure before pointer
    replacement leaves LATEST on the previous commit; an orphan immutable
    generation is retained and is never overwritten. A later retry at that
    uncommitted group writes a fresh generation. No claim of power-loss
    durability beyond the host FS; concurrent writers are unsupported.
    """
    import torch

    output = Path(output).resolve()
    _validate_progress(progress)
    _json(contract)
    if not isinstance(initial_hash, str) or not initial_hash:
        raise ValueError("Missing original parameter identity")
    root = output / "resume"
    if root.is_symlink():
        raise ValueError("Symlinked checkpoint directory is forbidden")
    pointer_path = root / "LATEST.json"
    if pointer_path.is_symlink():
        raise ValueError("Symlinked checkpoint pointer is forbidden")
    if pointer_path.exists():
        _, committed = _committed_metadata(root, contract)
        if progress["completed_groups"] <= committed["progress"]["completed_groups"]:
            raise ValueError("Checkpoint commit must advance completed groups; duplicate/rollback forbidden")
        if initial_hash != committed.get("initial_hash"):
            raise ValueError("Checkpoint original parameter identity changed")
    root.mkdir(exist_ok=True)
    # uuid4 uses OS entropy, never the Python/NumPy/Torch policy RNG streams.
    # A crash after directory rename but before LATEST replacement must not
    # make the same consumed-group boundary permanently unsaveable.
    name = f"group_{progress['completed_groups']:06d}_{uuid.uuid4().hex}"
    target = root / name
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite boundary/orphan {target}")
    logs = _log_metadata(output, log_paths)
    # Obtain the actual resolved policy device from the model parameters.
    device = next(model.parameters()).device
    state = {"schema": SCHEMA, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "rng": capture_rng(device),
             "scheduler": None, "lr_policy": "constant_no_scheduler",
             "progress": progress, "initial_hash": initial_hash}
    temp = Path(tempfile.mkdtemp(prefix=".group-tmp-", dir=root))
    renamed = False
    pointer_temp = None
    try:
        payload = temp / "state.pt"
        with payload.open("xb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        meta = {"schema": SCHEMA, "checkpoint": name, "contract": contract,
                "contract_sha256": hashlib.sha256(_json(contract)).hexdigest(),
                "progress": progress, "initial_hash": initial_hash,
                "lr_policy": "constant_no_scheduler", "scheduler": None,
                "log_commits": logs, "payload_bytes": payload.stat().st_size,
                "payload_sha256": _sha(payload)}
        _write_json_new(temp / "metadata.json", meta)
        _fsync_directory(temp)
        # Root owns this output; no concurrent trainers are supported.
        if target.exists():
            raise FileExistsError(f"Boundary appeared while saving: {target}")
        os.rename(temp, target)
        renamed = True
        _fsync_directory(root)
        pointer = {"schema": SCHEMA, "checkpoint": name,
                   "metadata_sha256": _sha(target / "metadata.json")}
        fd, temp_name = tempfile.mkstemp(prefix=".LATEST-", dir=root)
        os.close(fd)
        pointer_temp = Path(temp_name)
        pointer_temp.unlink()
        _write_json_new(pointer_temp, pointer)
        os.replace(pointer_temp, root / "LATEST.json")
        _fsync_directory(root)
        return meta
    finally:
        if not renamed:
            shutil.rmtree(temp, ignore_errors=True)
        if pointer_temp is not None and pointer_temp.exists():
            pointer_temp.unlink()


def load_boundary(output, contract):
    """Read/validate the committed prefix without creating or mutating files."""
    import torch

    output = Path(output).resolve()
    root = output / "resume"
    if root.is_symlink():
        raise ValueError("Symlinked checkpoint directory is forbidden")
    directory, meta = _committed_metadata(root, contract)
    payload = directory / "state.pt"
    if payload.is_symlink():
        raise ValueError("Symlinked checkpoint payload is forbidden")
    if payload.stat().st_size != meta.get("payload_bytes") or _sha(payload) != meta.get("payload_sha256"):
        raise ValueError("Checkpoint state bytes/hash differ")
    tails = _check_logs(output, meta.get("log_commits"))
    # Only trusted self-produced checkpoints. Never accept arbitrary downloads.
    state = torch.load(payload, map_location="cpu", weights_only=False)
    required = {"schema", "model", "optimizer", "rng", "scheduler", "lr_policy", "progress", "initial_hash"}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError("Incomplete checkpoint; weight-only recovery is forbidden")
    if (state["schema"] != SCHEMA or state["progress"] != meta["progress"]
            or state["initial_hash"] != meta.get("initial_hash")
            or state["scheduler"] is not None or state["lr_policy"] != "constant_no_scheduler"):
        raise ValueError("Checkpoint payload progress/config differs from commit")
    if not isinstance(state["initial_hash"], str) or not state["initial_hash"]:
        raise ValueError("Missing original parameter identity")
    if not isinstance(state["model"], dict) or not state["model"]:
        raise ValueError("Missing model state")
    optimizer = state["optimizer"]
    if not isinstance(optimizer, dict) or not {"param_groups", "state"} <= optimizer.keys() or not optimizer["param_groups"]:
        raise ValueError("Missing optimizer state")
    if (not isinstance(optimizer["state"], dict)
            or any(not isinstance(g, dict) or not {"lr", "params"} <= g.keys()
                   for g in optimizer["param_groups"])):
        raise ValueError("Invalid optimizer parameter-group state")
    if state["progress"]["optimizer_steps"] > 0 and not optimizer["state"]:
        raise ValueError("Optimizer moments missing after committed updates")
    _validate_rng(state["rng"])
    return {"state": state, "meta": meta, "extra_tails": tails}


def align_logs(output, bundle):
    """After all checks, discard only uncommitted tails; reject missing prefixes."""
    output = Path(output).resolve()
    commits = bundle["meta"]["log_commits"]
    # Validate *all* prefixes again before truncating even the first file.
    _check_logs(output, commits)
    for name, record in commits.items():
        _, path = _local_file(output, name)
        if path.stat().st_size > record["bytes"]:
            with path.open("r+b") as handle:
                handle.truncate(record["bytes"])
                handle.flush()
                os.fsync(handle.fileno())
