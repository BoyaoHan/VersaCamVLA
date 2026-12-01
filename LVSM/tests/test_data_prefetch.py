import unittest

import torch
from torch.utils.data import DataLoader

from utils.training_utils import iter_device_batches


class DeviceBatchTest(unittest.TestCase):
    def check_batches(self, device, cuda_prefetch):
        for size in (0, 1, 5):
            with self.subTest(size=size):
                samples = [{"index": torch.tensor(i), "scene_name": str(i)} for i in range(size)]
                loader = DataLoader(samples, batch_size=2, pin_memory=cuda_prefetch)
                names, indices = [], []
                for batch in iter_device_batches(loader, device, cuda_prefetch=cuda_prefetch):
                    self.assertEqual(batch["index"].device, device)
                    names.extend(batch["scene_name"])
                    indices.append(batch["index"] + 1)
                self.assertEqual(names, [str(i) for i in range(size)])
                observed = [index for values in indices for index in values.cpu().tolist()]
                self.assertEqual(observed, list(range(1, size + 1)))

    def test_synchronous_batches(self):
        for cuda_prefetch in (False, True):
            with self.subTest(cuda_prefetch=cuda_prefetch):
                self.check_batches(torch.device("cpu"), cuda_prefetch)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_prefetched_batches_on_consumer_stream(self):
        device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            self.check_batches(device, True)
