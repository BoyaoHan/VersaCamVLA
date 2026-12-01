"""Concurrent SeedPool workers must score exactly the seeds one sequential run would.

Run on the filesystem the eval writes to (flock must work there):  python script/test_seed_pool.py DIR
"""

import multiprocessing as mp
import random
import sys
import tempfile
import time

from seed_pool import SeedPool
from seed_pool import summarize

ST_SEED, TEST_NUM, WORKERS = 100000, 40, 8


def expert_ok(seed):
    return seed % 7 != 3 and seed % 11 != 5


def worker(run_dir):
    # Mirrors eval_policy.eval_policy: claim -> expert check -> (add_valid) -> rollout -> record.
    pool, rng = SeedPool(run_dir, ST_SEED, TEST_NUM), random.Random()
    seed = pool.claim()
    while seed is not None:
        time.sleep(rng.random() * 0.01)
        if expert_ok(seed) and pool.add_valid(seed):
            time.sleep(rng.random() * 0.05)
            pool.record(seed, seed % 3 == 0)
        seed = pool.claim()


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()  # pass an NFS dir to test its locks
    procs = [mp.Process(target=worker, args=(run_dir,)) for _ in range(WORKERS)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    expected = [s for s in range(ST_SEED, ST_SEED + 10 * TEST_NUM) if expert_ok(s)][:TEST_NUM]
    seeds, success = summarize(run_dir)
    assert seeds == expected, (seeds, expected)
    assert success == sum(s % 3 == 0 for s in expected), success
    print(f"seed_pool OK: {WORKERS} workers scored seeds {seeds[0]}..{seeds[-1]}, {success}/{TEST_NUM}")
