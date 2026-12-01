"""Share one task's official RoboTwin eval seeds between concurrent eval_policy.py workers.

A sequential run expert-checks seeds st_seed, st_seed+1, ... and evaluates the policy on the first test_num
seeds that pass. Concurrent workers claim seeds from one counter in run_dir instead, so together they
evaluate exactly those seeds; a valid seed found after test_num smaller valid seeds is skipped.

Once every worker of the run has exited cleanly:  python script/seed_pool.py RUN_DIR
"""

import fcntl
import json
import os
import sys
from contextlib import contextmanager


class SeedPool:
    def __init__(self, run_dir, st_seed, test_num):
        self.path = os.path.join(run_dir, "seed_pool.json")
        self.test_num = test_num
        with self._state() as state:
            for key, value in (("st_seed", st_seed), ("test_num", test_num)):
                if state.setdefault(key, value) != value:
                    raise ValueError(f"{self.path} belongs to a run with {key}={state[key]}, not {value}")
            state.setdefault("next_seed", st_seed)
            state.setdefault("valid", [])
            state.setdefault("results", {})

    @contextmanager
    def _state(self):
        with open(self.path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = {}
            if os.path.exists(self.path):
                with open(self.path) as f:
                    state = json.load(f)
            yield state
            with open(self.path + ".tmp", "w") as f:
                json.dump(state, f)
            os.replace(self.path + ".tmp", self.path)

    def claim(self):
        """Next seed to expert-check, or None once test_num valid seeds are known."""
        with self._state() as state:
            if len(state["valid"]) >= self.test_num:
                return None
            state["next_seed"] += 1
            return state["next_seed"] - 1

    def add_valid(self, seed):
        """Record an expert-valid seed; False if test_num smaller valid seeds already exist."""
        with self._state() as state:
            state["valid"] = sorted(state["valid"] + [seed])
            return state["valid"].index(seed) < self.test_num

    def record(self, seed, success):
        with self._state() as state:
            state["results"][str(seed)] = bool(success)


def summarize(run_dir):
    """Score the first test_num valid seeds, write _result.txt, and return (seeds, successes)."""
    with open(os.path.join(run_dir, "seed_pool.json")) as f:
        state = json.load(f)
    test_num = state["test_num"]
    seeds = state["valid"][:test_num]
    missing = [seed for seed in seeds if str(seed) not in state["results"]]
    if len(seeds) < test_num or missing:
        raise SystemExit(f"{run_dir}: incomplete, {len(seeds)}/{test_num} valid seeds, no result for {missing}")
    success = sum(state["results"][str(seed)] for seed in seeds)
    with open(os.path.join(run_dir, "_result.txt"), "w") as f:
        f.write(f"Run: {os.path.basename(os.path.normpath(run_dir))}\n\n")
        f.write(f"Seeds: first {test_num} expert-valid seeds from {state['st_seed']} ({seeds[0]}..{seeds[-1]})\n\n")
        f.write(str(success / test_num))
    return seeds, success


if __name__ == "__main__":
    run_dir = sys.argv[1]
    seeds, success = summarize(run_dir)
    task = os.path.normpath(run_dir).split(os.sep)[-5]  # eval_result/<task>/<policy>/<config>/<ckpt>/<run>
    print(f"EVAL_RESULT task={task} success={success} total={len(seeds)} rate={success / len(seeds):.6f}")
