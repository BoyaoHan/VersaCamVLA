"""Record one successful demo per task; rerun with a larger --max-attempts to resume.

A seed is retried only with --retry-blocked after an infrastructure error or an
interrupted attempt. Policy failures and infeasible expert seeds advance normally.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

TASKS = [
    "stack_blocks_three",
    "stack_bowls_three",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "open_microwave",
    "open_laptop",
    "place_burger_fries",
    "place_empty_cup",
    "place_object_basket",
    "move_stapler_pad",
    "pick_diverse_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_dual_shoes",
]
ATTEMPT_RE = re.compile(r"attempt_(\d+)_seed_(\d+)$")
EXPORT_FILES = ("composite.mp4", "observer.mp4", "preview.png", "run.json", "summary.json")


def read_json(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def inspect_attempt(path, returncode=None):
    """Only ordinary unsuccessful rollouts / infeasible seeds permit next seed."""
    try:
        run = read_json(path / "run.json")
        error = run.get("error")
        if error:
            if re.fullmatch(r"Expert cannot complete seed \d+; choose another seed", error) or re.fullmatch(
                r"Objects is unstable in seed\(\d+\), unstable objects: .+", error
            ):
                return "infeasible", error
            return "blocked", error
        summary = read_json(path / "summary.json")
        codes = summary.get("ffmpeg_exit_codes", {})
        if (
            returncode not in (None, 0)
            or set(codes) != {"composite", "observer"}
            or any(c != 0 for c in codes.values())
            or summary.get("capture_error")
        ):
            return "blocked", "Recorder failed; inspect trial.log and FFmpeg logs"
        for name in ("composite.mp4", "observer.mp4"):
            if not (path / name).is_file() or (path / name).stat().st_size == 0:
                return "blocked", f"Missing or empty {name}"
        if run.get("success") is True and summary.get("success") is True:
            return "success", None
        if run.get("success") is False and summary.get("success") is False:
            return "policy_failed", None
        return "blocked", "Missing or inconsistent success values"
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return "blocked", f"Incomplete or invalid attempt: {error}"


def run_batch(opts, runner=None):
    requested_seed_map = read_json(opts.seed_map) if opts.seed_map is not None else {}
    if not isinstance(requested_seed_map, dict) or any(
        task not in TASKS or type(seed) is not int or seed < 0 for task, seed in requested_seed_map.items()
    ):
        raise ValueError("--seed-map must contain known task names mapped to nonnegative integer seeds")
    root = opts.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_file = (root / ".batch.lock").open("a+")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        raise RuntimeError(f"A batch is already running in {root}") from None
    runner = runner or Path(__file__).with_name("record_versacam_demo.py")
    manifest_file = root / "manifest.json"
    manifest = read_json(manifest_file) if manifest_file.exists() else {"tasks": {}}
    # An existing output keeps its original seed baselines even if the map is omitted on resume.
    fallback_start_seed = manifest.get("start_seed", opts.start_seed)
    seed_map = {**manifest.get("seed_map", {}), **requested_seed_map}
    task_start_seeds = {}
    for task in opts.tasks:
        previous = manifest["tasks"].get(task)
        saved_start = (
            previous.get("start_seed", manifest.get("seed_map", {}).get(task, fallback_start_seed))
            if previous is not None
            else None
        )
        if saved_start is not None and task in requested_seed_map and requested_seed_map[task] != saved_start:
            lock_file.close()
            raise ValueError(f"{task}: start seed changed from {saved_start}; use a new output directory")
        task_start_seeds[task] = saved_start if saved_start is not None else seed_map.get(task, fallback_start_seed)
    manifest.update(
        output=str(root),
        max_attempts=opts.max_attempts,
        start_seed=fallback_start_seed,
        seed_map=seed_map,
        gpus=opts.gpus,
        host=opts.host,
        port=opts.port,
        action_steps=opts.action_steps,
        period=opts.period,
        max_sim_seconds=opts.max_sim_seconds,
    )
    lock = threading.Lock()
    stop = threading.Event()
    processes = {}
    pending = queue.Queue()
    for task in opts.tasks:
        pending.put(task)

    def update(task, **fields):
        with lock:
            manifest["tasks"].setdefault(task, {}).update(copy.deepcopy(fields))
            manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            atomic_json(manifest_file, manifest)
        if "status" in fields:
            print(f"{task}: {fields['status']}" + (f" ({fields['error']})" if fields.get("error") else ""), flush=True)

    def export(task, attempt):
        target = root / "success" / task
        if target.exists():
            if inspect_attempt(target)[0] != "success" or read_json(target / "run.json")["seed"] != attempt["seed"]:
                raise RuntimeError(f"Existing export does not match successful attempt: {target}")
            return target
        target.parent.mkdir(exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{task}-", dir=target.parent))
        for name in EXPORT_FILES:
            source = Path(attempt["path"]) / name
            if source.is_file():
                try:
                    os.link(source, temporary / name)
                except OSError:
                    shutil.copy2(source, temporary / name)
        atomic_json(temporary / "source.json", attempt)
        temporary.rename(target)
        return target

    def run_task(task, gpu):
        start_seed = task_start_seeds[task]
        parent = root / "attempts" / task
        parent.mkdir(parents=True, exist_ok=True)
        attempts = []
        for path in sorted(parent.iterdir()):
            match = ATTEMPT_RE.fullmatch(path.name)
            if not path.is_dir() or not match:
                continue
            record = read_json(path / "attempt.json") if (path / "attempt.json").exists() else {}
            status, error = inspect_attempt(path, record.get("returncode"))
            record.update(index=int(match[1]), seed=int(match[2]), path=str(path), status=status, error=error)
            attempts.append(record)
        attempts.sort(key=lambda attempt: attempt["index"])
        update(task, status="resuming", gpu=gpu, start_seed=start_seed, attempts=attempts, error=None)
        successful = next((a for a in attempts if a["status"] == "success"), None)
        if successful:
            target = export(task, successful)
            update(
                task,
                status="success",
                seed=successful["seed"],
                success_path=str(target),
                attempt_path=successful["path"],
                error=None,
            )
            return
        if attempts and attempts[-1]["status"] == "blocked" and not opts.retry_blocked:
            update(task, status="blocked", seed=attempts[-1]["seed"], error=attempts[-1]["error"])
            return
        completed_seeds = [a["seed"] for a in attempts if a["status"] in ("infeasible", "policy_failed")]
        seed = max(start_seed, max(completed_seeds, default=start_seed - 1) + 1)
        if attempts and attempts[-1]["status"] == "blocked":
            seed = attempts[-1]["seed"]
        if seed < start_seed:
            raise ValueError(f"{task}: saved seed {seed} precedes task start seed {start_seed}")
        while seed < start_seed + opts.max_attempts and not stop.is_set():
            index = max((a["index"] for a in attempts), default=0) + 1
            path = parent / f"attempt_{index:04d}_seed_{seed}"
            path.mkdir()  # Never overwrite previous media or logs.
            record = {
                "index": index,
                "seed": seed,
                "start_seed": start_seed,
                "path": str(path),
                "gpu": gpu,
                "status": "running",
            }
            attempts.append(record)
            atomic_json(path / "attempt.json", record)
            update(task, status="running", seed=seed, attempt_path=str(path), attempts=attempts, error=None)
            command = [
                sys.executable,
                str(runner),
                "--task",
                task,
                "--seed",
                str(seed),
                "--host",
                opts.host,
                "--port",
                str(opts.port),
                "--action-steps",
                str(opts.action_steps),
                "--max-sim-seconds",
                str(opts.max_sim_seconds),
                "--output",
                str(path),
            ]
            if opts.period is not None:
                command.extend(["--period", str(opts.period)])
            record["command"] = command
            atomic_json(path / "attempt.json", record)
            environment = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                PYTHONUNBUFFERED="1",
                VERSACAM_RENDER_DEVICE="cuda:0",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            started = time.monotonic()
            with (path / "trial.log").open("w") as log:
                with lock:
                    if stop.is_set():
                        return
                    process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                    processes[task] = process
                returncode = process.wait()
                with lock:
                    processes.pop(task, None)
            status, error = inspect_attempt(path, returncode)
            record.update(status=status, error=error, returncode=returncode, wall_seconds=time.monotonic() - started)
            atomic_json(path / "attempt.json", record)
            update(task, attempts=attempts)
            if status == "success":
                target = export(task, record)
                update(task, status="success", success_path=str(target), error=None)
                return
            if status == "blocked":
                update(task, status="blocked", error=error)
                return
            print(f"{task}: seed {seed} {status}; advancing seed", flush=True)
            seed += 1
        update(task, status="interrupted" if stop.is_set() else "exhausted", error=None)

    def worker(gpu):
        while not stop.is_set():
            try:
                task = pending.get_nowait()
            except queue.Empty:
                return
            try:
                run_task(task, gpu)
            except Exception as error:
                update(task, status="blocked", error=f"Batch error: {error}")
            finally:
                pending.task_done()

    executor = ThreadPoolExecutor(max_workers=len(opts.gpus))
    try:
        futures = [executor.submit(worker, gpu) for gpu in opts.gpus]
        for future in futures:
            future.result()
    except BaseException:
        stop.set()
        with lock:
            children = list(processes.values())
        for process in children:
            process.terminate()
        for process in children:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
        raise
    finally:
        executor.shutdown(wait=True)
        lock_file.close()
    return manifest


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path)
    result.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    result.add_argument("--gpus", default="1,2,3,4,5,6", help="Comma-separated GPU IDs; one simulator each")
    result.add_argument("--start-seed", type=int, default=100000)
    result.add_argument(
        "--seed-map", type=Path, help="JSON file mapping task names to starting seeds; preserved on resume"
    )
    result.add_argument(
        "--max-attempts", type=int, default=8, help="Total seed budget per task, including previous runs"
    )
    result.add_argument(
        "--retry-blocked", action="store_true", help="Retry interrupted/blocked seed after fixing its cause"
    )
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--port", type=int, default=8765)
    result.add_argument("--action-steps", type=int, default=10)
    result.add_argument(
        "--period", type=float, default=None, help="Override each task trajectory period only when supplied"
    )
    result.add_argument("--max-sim-seconds", type=float, default=360.0)
    result.add_argument("--self-check", action="store_true")
    return result


def self_check():
    assert len(TASKS) == 14 and "hanging_mug" not in TASKS and "scan_object" not in TASKS
    with tempfile.TemporaryDirectory(prefix="versacam-batch-check-") as temporary:
        root = Path(temporary)
        fake = root / "fake_runner.py"
        fake.write_text("""import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--output', type=Path); p.add_argument('--task'); p.add_argument('--seed', type=int)
a, _ = p.parse_known_args()
r = {'task': a.task, 'seed': a.seed, 'success': a.seed > 100004 or a.task == 'open_laptop'}
if a.task == 'open_laptop' and not (Path(__file__).parent / 'fixed').exists():
    r['error'] = 'Connection refused'
(a.output / 'run.json').write_text(json.dumps(r))
(a.output / 'summary.json').write_text(json.dumps({'success': r['success'], 'ffmpeg_exit_codes': {'composite': 0, 'observer': 0}}))
for name in ['composite.mp4', 'observer.mp4', 'preview.png']:
    (a.output / name).write_bytes(b'fake media for scheduling check')
raise SystemExit(1 if 'error' in r else 0)
""")
        seed_map_file = root / "seed_map.json"
        seed_map_file.write_text(json.dumps({"stack_blocks_three": 100004, "open_laptop": 100012}))
        opts = parser().parse_args(
            [
                "--output",
                str(root / "batch"),
                "--tasks",
                "stack_blocks_three",
                "open_laptop",
                "--gpus",
                "1,2",
                "--max-attempts",
                "1",
                "--seed-map",
                str(seed_map_file),
            ]
        )
        opts.gpus = opts.gpus.split(",")
        first = run_batch(opts, fake)
        assert first["tasks"]["stack_blocks_three"]["status"] == "exhausted"
        assert first["tasks"]["open_laptop"]["status"] == "blocked"
        assert first["tasks"]["stack_blocks_three"]["start_seed"] == 100004
        assert first["tasks"]["open_laptop"]["start_seed"] == 100012
        assert first["seed_map"] == {"stack_blocks_three": 100004, "open_laptop": 100012}
        assert opts.period is None
        for task in opts.tasks:
            assert "--period" not in read_json(Path(first["tasks"][task]["attempt_path"]) / "attempt.json")["command"]
        opts.max_attempts = 2
        opts.seed_map = None  # A plain resume must retain each task's original mapped baseline.
        second = run_batch(opts, fake)
        assert second["tasks"]["stack_blocks_three"]["seed"] == 100005
        assert second["tasks"]["stack_blocks_three"]["status"] == "success"
        assert len(second["tasks"]["open_laptop"]["attempts"]) == 1
        (root / "fixed").touch()
        opts.retry_blocked = True
        opts.period = 24.0
        third = run_batch(opts, fake)
        assert all(task["status"] == "success" for task in third["tasks"].values())
        assert len(third["tasks"]["stack_blocks_three"]["attempts"]) == 2
        assert [a["seed"] for a in third["tasks"]["open_laptop"]["attempts"]] == [100012, 100012]
        assert third["period"] == 24.0
        command = third["tasks"]["open_laptop"]["attempts"][-1]["command"]
        assert command[command.index("--period") + 1] == "24.0"
        seed_map_file.write_text(json.dumps({"open_laptop": 100013}))
        opts.seed_map = seed_map_file
        try:
            run_batch(opts, fake)
        except ValueError as error:
            assert "start seed changed" in str(error)
        else:
            raise AssertionError("Resume accepted an incompatible seed baseline")
        exported = Path(third["tasks"]["open_laptop"]["success_path"])
        (exported / "composite.mp4").unlink()
        assert inspect_attempt(exported)[0] == "blocked"
        orphan = root / "orphan"
        orphan.mkdir()
        assert inspect_attempt(orphan)[0] == "blocked"
        (orphan / "run.json").write_text(
            json.dumps({"error": "Expert cannot complete seed 100000; choose another seed"})
        )
        assert inspect_attempt(orphan)[0] == "infeasible"
        (orphan / "run.json").write_text(
            json.dumps({"error": "Objects is unstable in seed(100002), unstable objects: 001_bottle"})
        )
        assert inspect_attempt(orphan)[0] == "infeasible"
        (orphan / "run.json").write_text(json.dumps({"error": "Connection refused"}))
        assert inspect_attempt(orphan)[0] == "blocked"
    print("Batch self-check passed", flush=True)


if __name__ == "__main__":
    argument_parser = parser()
    options = argument_parser.parse_args()
    if options.self_check:
        self_check()
        raise SystemExit(0)
    if options.output is None:
        argument_parser.error("--output is required")
    options.gpus = options.gpus.split(",")
    if not all(gpu.isdigit() for gpu in options.gpus) or len(set(options.gpus)) != len(options.gpus):
        argument_parser.error("--gpus must contain distinct integer GPU IDs")
    if len(set(options.tasks)) != len(options.tasks):
        argument_parser.error("--tasks must not contain duplicates")
    if (
        options.max_attempts < 1
        or options.start_seed < 0
        or options.max_sim_seconds <= 0
        or (options.period is not None and options.period <= 0)
    ):
        argument_parser.error("attempts, duration and period must be positive; start seed must be nonnegative")
    if not 1 <= options.action_steps <= 50:
        argument_parser.error("--action-steps must be between 1 and 50")

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    results = run_batch(options)
    raise SystemExit(0 if all(results["tasks"][task]["status"] == "success" for task in options.tasks) else 1)
