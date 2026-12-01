import itertools

import torch

from openpi.training.robotwin_dataset import SceneBatchSampler


def test_two_hosts_match_global_shuffle_and_replay_across_epochs():
    frames = range(783)  # Three full global batches and a tail.

    def batches(devices, hosts, host, start, *, sample_views=True):
        sampler = SceneBatchSampler(
            torch.utils.data.RandomSampler(frames),
            256 // hosts,
            devices,
            0,
            42,
            pad=True,
            host_count=hosts,
            host_index=host,
            sample_views=sample_views,
        )
        sampler.start_step = start
        return itertools.chain.from_iterable(iter(sampler) for _ in range(2))

    global_batches = list(batches(16, 1, 0, 0))
    for host in (0, 1):
        baseline = batches(8, 2, host, 2, sample_views=False)
        for frames_only, with_views in zip(baseline, global_batches[2:], strict=True):
            assert frames_only == [item[0] for item in with_views[128 * host : 128 * (host + 1)]]
    split = zip(batches(8, 2, 0, 2), batches(8, 2, 1, 2), strict=True)
    for expected, (left, right) in zip(global_batches[2:], split, strict=True):
        assert len(left) == len(right) == 128
        assert left + right == expected
        assert len({index for index, *_ in expected}) == 256
        for group in range(0, 256, 16):
            cameras = [views for _, views, slots, _ in expected[group : group + 16] if slots == 6]
            assert len(cameras) == 16
            assert len({len(views) for views in cameras}) == 1
            assert 1 <= len(cameras[0]) <= 6
            assert len(set(cameras)) > 1
            assert all(len(set(views)) == len(views) for views in cameras)
