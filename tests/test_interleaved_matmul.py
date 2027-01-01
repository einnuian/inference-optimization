"""Exercise the projection launch and tile addresses on a CPU with a Triton stub."""
import importlib.util
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch


class Pointer:
    def __init__(self, tensor, index=0):
        self.data, self.index = tensor.view(-1), index

    def __add__(self, offset):
        return Pointer(self.data, self.index + offset)


def load_matmul(launches, stores):
    """Run each program with CPU tensor operations and record its first output index."""
    def load(ptr, mask=None, other=0.):
        data, index = ptr.data, ptr.index
        if mask is None:
            return data[index].float()
        return torch.where(mask, data[index.masked_fill(~mask, 0)].float(), other)

    def store(ptr, value, mask=None):
        data, index = ptr.data, ptr.index
        if mask is not None:
            stores.append(index[0, 0].item())
            index, value = index[mask.expand_as(index)], value[mask.expand_as(value)]
        data[index] = value.to(data.dtype)

    tl = SimpleNamespace(constexpr=int, arange=torch.arange, zeros=torch.zeros, float32=torch.float32,
                         load=load, store=store, trans=torch.t,
                         dot=lambda a, b, acc: torch.addmm(acc, a, b))

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def run(*args, **opts):
                tensors = 3 if self.fn.__name__ == "_dot" else 2
                launches.append((self.fn.__name__, grid, args[tensors:], opts))
                pointers = [Pointer(t) for t in args[:tensors]]
                for ids in product(*map(range, grid[::-1])):
                    tl.program_id = ids[::-1].__getitem__
                    self.fn(*pointers, *args[tensors:])
            return run

    triton = SimpleNamespace(jit=Kernel, language=tl, cdiv=lambda a, b: -(-a // b))
    path = Path(__file__).resolve().parents[1] / "training/reuse/matmul.py"
    spec = importlib.util.spec_from_file_location("cpu_matmul", path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"triton": triton, "triton.language": tl}):
        spec.loader.exec_module(mod)
    return mod


class InterleavedMatmulTest(TestCase):
    def setUp(self):
        self.launches, self.stores = [], []
        self.matmul = load_matmul(self.launches, self.stores)

    def check_projection(self, rows, width, bm, **kwargs):
        self.launches.clear()
        self.stores.clear()
        rng = torch.Generator().manual_seed(123)
        # Small integer inputs keep every FP32 partial sum exact.
        shape = (rows//31, 31, 256) if rows % 31 == 0 else (1, rows, 256)
        x = torch.randint(-2, 3, shape, generator=rng).bfloat16()
        w = torch.randint(-2, 3, (width, 256), generator=rng).bfloat16()
        y = self.matmul.linear(x, SimpleNamespace(weight=w, bias=None), **kwargs)
        self.assertTrue(torch.equal(y, (x.float() @ w.float().T).bfloat16()))
        self.assertEqual(y.dtype, torch.bfloat16)

        parts = 4 if width < 8192 else 1
        paired = kwargs.get("interleave", False) and rows > 64
        grid = (width//32, parts, 1) if paired else (width//64, parts, (rows+bm-1)//bm)
        expected = [("_dot", grid, (rows, width, 256, parts, 64, 64, bm, paired),
                     dict(num_warps=8 if bm == 128 else 4, num_stages=3))]
        if parts == 4:
            expected.append(("_sum_parts", (rows*width//256,), (rows*width, 256), {}))
        self.assertEqual(self.launches, expected)
        starts = [(p*rows+r)*width+c for r in range(0, rows, bm)
                  for p in range(parts) for c in range(0, width, 64)]
        if paired:
            first, second = starts[:len(starts)//2], starts[len(starts)//2:]
            starts = [offset for pair in zip(first, second) for offset in pair]
        self.assertEqual(self.stores, starts)

    def test_one_tile_controls(self):
        for rows, bm in [(1, 16), (16, 16), (17, 32), (31, 32), (32, 32),
                         (33, 64), (62, 64), (64, 64)]:
            with self.subTest(rows=rows):
                self.check_projection(rows, 256, bm)
                self.check_projection(rows, 256, bm, interleave=True)

    def test_two_tiles(self):
        for rows, width in [(65, 256), (93, 256), (124, 8192), (128, 256)]:
            with self.subTest(rows=rows, width=width):
                self.check_projection(rows, width, 64)
                self.check_projection(rows, width, 64, interleave=True)

    def test_three_and_four_owner_tile(self):
        for rows in (65, 96, 128):
            for width in (1024, 4096, 12288):
                with self.subTest(rows=rows, width=width):
                    self.check_projection(rows, width, 64 if width == 1024 else 128, wide=True)

    def test_one_and_two_owner_controls(self):
        for rows, bm in ((1, 16), (32, 32), (64, 64)):
            with self.subTest(rows=rows):
                self.check_projection(rows, 4096, bm, wide=True)

    def test_alternatives_are_exclusive(self):
        layer = SimpleNamespace(weight=torch.empty(4096, 256, dtype=torch.bfloat16), bias=None)
        for opts in (dict(wide=True, interleave=True), dict(wide=1), dict(interleave="no")):
            with self.assertRaisesRegex(ValueError, "at most one"):
                self.matmul.linear(layer.weight[:128], layer, **opts)
        self.assertFalse(self.launches)

    def test_row_limit(self):
        layer = SimpleNamespace(weight=torch.empty(256, 256, dtype=torch.bfloat16), bias=None)
        with self.assertRaises(ValueError):
            self.matmul.linear(layer.weight[:129], layer, interleave=True)
        self.assertFalse(self.launches)
