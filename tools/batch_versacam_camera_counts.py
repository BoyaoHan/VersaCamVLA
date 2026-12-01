"""Record successful 3/4/5/6-camera rollouts with resumable cases.

Schema: manifest.json has `cases` keyed by task--cameras-N; recordings live in
attempts/<task>/cameras_N/attempt_XXXX_seed_SEED and success/<task>/cameras_N.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from batch_versacam_demo import ATTEMPT_RE
from batch_versacam_demo import EXPORT_FILES
from batch_versacam_demo import atomic_json
from batch_versacam_demo import inspect_attempt
from batch_versacam_demo import read_json

START_SEEDS = {
    "open_laptop": 100000,
    "place_empty_cup": 100000,
    "place_burger_fries": 100001,
    "stack_blocks_three": 100000,
}
CAMERA_COUNTS = (3, 4, 5, 6)


def case_id(task, count):
    if task not in START_SEEDS or count not in CAMERA_COUNTS:
        raise ValueError("Unknown task/camera-count combination")
    return f"{task}--cameras-{count}"


def inspect_case(path, task, count, returncode=None):
    status, error = inspect_attempt(path, returncode)
    if status not in ("success", "policy_failed"):
        return status, error
    try:
        run, summary = read_json(path / "run.json"), read_json(path / "summary.json")
        if run.get("task") != task or len(run.get("policy_cameras", [])) != count:
            return "blocked", "Recorded task or actual policy camera list differs from case"
        if run.get("camera_count", count) != count or summary.get("camera_count", count) != count:
            return "blocked", "Recorded camera count differs from case"
        if "camera_order" in summary and len(summary["camera_order"]) != count:
            return "blocked", "Recorded input-pane count differs from case"
        return status, error
    except (OSError, ValueError, TypeError, KeyError):
        return "blocked", "Cannot validate recorded camera configuration"


def run_batch(opts, runner=None):
    root = opts.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_file = (root / ".batch.lock").open("a+")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        raise RuntimeError(f"Another batch is already running in {root}") from None
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {"cases": {}}
    if "cases" not in manifest:
        lock_file.close()
        raise ValueError("Output belongs to another batch schema; select a new directory")
    cases = [(task, count) for task in opts.tasks for count in opts.camera_counts]
    manifest.update(
        schema="versacam_camera_counts_v1",
        output=str(root),
        task_start_seeds=START_SEEDS,
        camera_counts=opts.camera_counts,
        max_attempts=opts.max_attempts,
        gpus=opts.gpus,
        host=opts.host,
        port=opts.port,
        action_steps=opts.action_steps,
        period_override=opts.period,
        max_sim_seconds=opts.max_sim_seconds,
    )
    for task, count in cases:
        name = case_id(task, count)
        previous = manifest["cases"].setdefault(name, {"status": "queued", "attempts": []})
        if previous.get("start_seed", START_SEEDS[task]) != START_SEEDS[task]:
            lock_file.close()
            raise ValueError(f"{name}: existing seed baseline differs; select a new directory")
        previous.update(task=task, camera_count=count, start_seed=START_SEEDS[task])
    atomic_json(manifest_path, manifest)
    runner = runner or Path(__file__).with_name("record_versacam_demo.py")
    pending = queue.Queue()
    for case in cases:
        pending.put(case)
    lock, stop, processes = threading.Lock(), threading.Event(), {}

    def update(name, **fields):
        with lock:
            manifest["cases"][name].update(copy.deepcopy(fields))
            manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            atomic_json(manifest_path, manifest)
        if "status" in fields:
            print(f"{name}: {fields['status']}" + (f" ({fields['error']})" if fields.get("error") else ""), flush=True)

    def export(task, count, attempt):
        target = root / "success" / task / f"cameras_{count}"
        if target.exists():
            if (
                inspect_case(target, task, count)[0] != "success"
                or read_json(target / "run.json")["seed"] != attempt["seed"]
            ):
                raise RuntimeError(f"Existing success export does not match this case: {target}")
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".cameras_{count}-", dir=target.parent))
        for filename in EXPORT_FILES:
            source = Path(attempt["path"]) / filename
            if source.is_file():
                try:
                    os.link(source, temporary / filename)
                except OSError:
                    shutil.copy2(source, temporary / filename)
        atomic_json(temporary / "source.json", attempt)
        temporary.rename(target)
        return target

    def run_case(task, count, gpu):
        name, start_seed = case_id(task, count), START_SEEDS[task]
        directory = root / "attempts" / task / f"cameras_{count}"
        directory.mkdir(parents=True, exist_ok=True)
        attempts = []
        for path in directory.iterdir():
            match = ATTEMPT_RE.fullmatch(path.name)
            if not path.is_dir() or not match:
                continue
            record = read_json(path / "attempt.json") if (path / "attempt.json").exists() else {}
            status, error = inspect_case(path, task, count, record.get("returncode"))
            record.update(index=int(match[1]), seed=int(match[2]), path=str(path), status=status, error=error)
            attempts.append(record)
        attempts.sort(key=lambda record: record["index"])
        update(name, status="resuming", gpu=gpu, attempts=attempts, error=None)
        successful = next((record for record in attempts if record["status"] == "success"), None)
        if successful:
            target = export(task, count, successful)
            update(
                name,
                status="success",
                seed=successful["seed"],
                success_path=str(target),
                attempt_path=successful["path"],
                error=None,
            )
            return
        if attempts and attempts[-1]["status"] == "blocked" and not opts.retry_blocked:
            update(name, status="blocked", seed=attempts[-1]["seed"], error=attempts[-1]["error"])
            return
        completed = [record["seed"] for record in attempts if record["status"] in ("infeasible", "policy_failed")]
        seed = max(start_seed, max(completed, default=start_seed - 1) + 1)
        if attempts and attempts[-1]["status"] == "blocked":
            seed = attempts[-1]["seed"]
        if seed < start_seed:
            raise ValueError("Saved attempt precedes the case's starting seed")
        while seed < start_seed + opts.max_attempts and not stop.is_set():
            index = max((record["index"] for record in attempts), default=0) + 1
            path = directory / f"attempt_{index:04d}_seed_{seed}"
            path.mkdir()
            command = [
                sys.executable,
                str(runner),
                "--task",
                task,
                "--camera-count",
                str(count),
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
            record = {
                "case": name,
                "task": task,
                "camera_count": count,
                "index": index,
                "seed": seed,
                "start_seed": start_seed,
                "path": str(path),
                "gpu": gpu,
                "command": command,
                "status": "running",
            }
            attempts.append(record)
            atomic_json(path / "attempt.json", record)
            update(name, status="running", seed=seed, attempt_path=str(path), attempts=attempts, error=None)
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
                    processes[name] = process
                returncode = process.wait()
                with lock:
                    processes.pop(name, None)
            status, error = inspect_case(path, task, count, returncode)
            record.update(status=status, error=error, returncode=returncode, wall_seconds=time.monotonic() - started)
            atomic_json(path / "attempt.json", record)
            update(name, attempts=attempts)
            if status == "success":
                target = export(task, count, record)
                update(name, status="success", success_path=str(target), error=None)
                return
            if status == "blocked":
                update(name, status="blocked", error=error)
                return
            print(f"{name}: seed {seed} {status}; advancing seed", flush=True)
            seed += 1
        update(name, status="interrupted" if stop.is_set() else "exhausted", error=None)

    def worker(gpu):
        while not stop.is_set():
            try:
                task, count = pending.get_nowait()
            except queue.Empty:
                return
            try:
                run_case(task, count, gpu)
            except Exception as error:
                update(case_id(task, count), status="blocked", error=f"Batch error: {error}")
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
    result.add_argument(
        "--tasks", nargs="+", choices=START_SEEDS, default=["open_laptop", "place_empty_cup", "place_burger_fries"]
    )
    result.add_argument("--camera-counts", nargs="+", type=int, choices=CAMERA_COUNTS, default=list(CAMERA_COUNTS))
    result.add_argument("--gpus", default="2,4,6")
    result.add_argument(
        "--max-attempts", type=int, default=8, help="Total seed budget per case, including previous runs"
    )
    result.add_argument("--retry-blocked", action="store_true")
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--port", type=int, default=8765)
    result.add_argument("--action-steps", type=int, default=10)
    result.add_argument("--period", type=float, default=None)
    result.add_argument("--max-sim-seconds", type=float, default=360.0)
    result.add_argument("--self-check", action="store_true")
    return result


def self_check():
    with tempfile.TemporaryDirectory(prefix="versacam-counts-test-") as temporary:
        root = Path(temporary)
        fake = root / "fake_runner.py"
        fake.write_text("""import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--output',type=Path); p.add_argument('--task'); p.add_argument('--seed',type=int); p.add_argument('--camera-count',type=int)
a,_=p.parse_known_args()
r={'task':a.task,'seed':a.seed,'camera_count':a.camera_count,'policy_cameras':list(range(a.camera_count)), 'success':a.camera_count!=6 or a.seed>100000}
if a.camera_count==4 and not (Path(__file__).parent/'fixed').exists(): r['error']='Connection refused'
(a.output/'run.json').write_text(json.dumps(r))
(a.output/'summary.json').write_text(json.dumps({'success':r['success'],'camera_count':a.camera_count,'camera_order':list(range(a.camera_count)),'ffmpeg_exit_codes':{'composite':0,'observer':0}}))
for n in ['composite.mp4','observer.mp4']: (a.output/n).write_bytes(b'temporary scheduling-test fixture')
raise SystemExit(1 if 'error' in r else 0)
""")
        opts = parser().parse_args(
            [
                "--output",
                str(root / "batch"),
                "--tasks",
                "open_laptop",
                "--camera-counts",
                "3",
                "4",
                "6",
                "--max-attempts",
                "1",
            ]
        )
        opts.gpus = ["2", "4"]
        first = run_batch(opts, fake)["cases"]
        assert first[case_id("open_laptop", 3)]["status"] == "success"
        assert first[case_id("open_laptop", 4)]["status"] == "blocked"
        assert first[case_id("open_laptop", 6)]["status"] == "exhausted"
        opts.max_attempts = 2
        second = run_batch(opts, fake)["cases"]
        assert second[case_id("open_laptop", 6)]["seed"] == 100001
        assert len(second[case_id("open_laptop", 3)]["attempts"]) == 1
        assert len(second[case_id("open_laptop", 4)]["attempts"]) == 1
        (root / "fixed").touch()
        opts.retry_blocked = True
        third = run_batch(opts, fake)["cases"]
        assert all(case["status"] == "success" for case in third.values())
        assert [a["seed"] for a in third[case_id("open_laptop", 4)]["attempts"]] == [100000, 100000]
        for count in (3, 4, 6):
            case = third[case_id("open_laptop", count)]
            assert (
                Path(case["success_path"]).relative_to(opts.output.resolve())
                == Path("success/open_laptop") / f"cameras_{count}"
            )
            command = case["attempts"][-1]["command"]
            assert "--period" not in command
            assert command[command.index("--camera-count") + 1] == str(count)
    print("Camera-count batch scheduling self-check passed", flush=True)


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
    if len(set(options.tasks)) != len(options.tasks) or len(set(options.camera_counts)) != len(options.camera_counts):
        argument_parser.error("Tasks and camera counts must not contain duplicates")
    if options.max_attempts < 1 or options.max_sim_seconds <= 0 or (options.period is not None and options.period <= 0):
        argument_parser.error("Attempt budget, duration and explicit period must be positive")
    if not 1 <= options.action_steps <= 50:
        argument_parser.error("--action-steps must be between 1 and 50")

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    result = run_batch(options)
    raise SystemExit(
        0
        if all(
            result["cases"][case_id(task, count)]["status"] == "success"
            for task in options.tasks
            for count in options.camera_counts
        )
        else 1
    )
