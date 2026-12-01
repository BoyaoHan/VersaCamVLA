import dataclasses
import threading

import jax
import numpy as np
import pytest

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_device_prefetch_looks_one_batch_ahead():
    second = threading.Event()
    third = threading.Event()

    class Samples:
        def __len__(self):
            return 3

        def __getitem__(self, index):
            if index == 1:
                second.set()
            if index == 2:
                third.set()
                raise ValueError("failed to load batch")
            return {"image": {}, "image_mask": {}, "state": np.zeros(4, np.float32), "actions": index}

    def loader(count):
        raw = _data_loader.TorchDataLoader(Samples(), local_batch_size=1, num_batches=count)
        return _data_loader.DataLoaderImpl(_config.DataConfig(), raw, jax_prefetch=True)

    iterator = iter(loader(3))
    assert next(iterator)[1].item() == 0
    assert second.wait(5)
    assert not third.is_set()
    assert next(iterator)[1].item() == 1
    with pytest.raises(ValueError, match="failed to load batch"):
        next(iterator)
    assert list(loader(0)) == []


@pytest.mark.parametrize("jax_prefetch", [False, True])
def test_with_fake_dataset(jax_prefetch):
    config = dataclasses.replace(_config.get_config("debug"), jax_prefetch=jax_prefetch)

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)
