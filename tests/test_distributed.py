"""Verify device setup and evaluation sharding."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from minitrain.runtime import distributed


class DistributedDeviceTests(unittest.TestCase):
    def test_cuda_kernel_failure_names_the_gpu_and_build(self) -> None:
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.set_device"),
            patch("torch.cuda.get_device_name", return_value="Tesla V100"),
            patch("torch.cuda.get_device_capability", return_value=(7, 0)),
            patch("torch.zeros", side_effect=RuntimeError("no kernel image")),
        ):
            with self.assertRaisesRegex(
                RuntimeError, r"Tesla V100 \(sm_70\) with PyTorch"
            ):
                with distributed("cuda:0"):
                    self.fail("A broken CUDA device entered the training context")

    def test_nccl_group_binds_the_local_device(self) -> None:
        from os import environ

        import torch

        local = torch.device("cuda:1")
        with (
            patch.dict(environ, {"WORLD_SIZE": "2", "LOCAL_RANK": "1"}),
            patch("minitrain.runtime._cuda_device", return_value=local),
            patch("minitrain.runtime.is_distributed", return_value=False),
            patch("torch.distributed.init_process_group") as initialize,
            patch("torch.distributed.destroy_process_group") as destroy,
        ):
            with distributed("cuda") as device:
                self.assertEqual(device, local)
        initialize.assert_called_once_with("nccl", device_id=local)
        destroy.assert_called_once()

    def test_evaluation_batches_cover_uneven_splits_without_padding(self) -> None:
        from minitrain.trainers.loaders import EvaluationBatches

        batches = [[0, 1], [2, 3], [4]]
        self.assertEqual(list(EvaluationBatches(batches, 0, 2)), [[0, 1], [4]])
        self.assertEqual(list(EvaluationBatches(batches, 1, 2)), [[2, 3]])
        empty_rank = EvaluationBatches([[0]], 1, 2)
        self.assertEqual(len(empty_rank), 0)
        self.assertEqual(list(empty_rank), [])

    def test_cuda_bfloat16_auto_and_explicit_precision_selection(self) -> None:
        from contextlib import nullcontext

        import torch

        from minitrain.trainers.precision import resolve_precision

        device = torch.device("cuda:0")
        with (
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.is_bf16_supported", return_value=True) as native,
        ):
            self.assertEqual(resolve_precision("auto", device), "bf16")
            self.assertEqual(resolve_precision("bf16", device), "bf16")
            native.assert_called_with(including_emulation=False)
            native.return_value = False
            self.assertEqual(resolve_precision("auto", device), "fp32")
            with self.assertRaisesRegex(ValueError, "native support"):
                resolve_precision("bf16", device)
        self.assertEqual(resolve_precision("fp16", device), "fp16")
