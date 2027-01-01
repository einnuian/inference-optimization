"""Check the production launch arguments and address arithmetic on CPU."""
import inspect
import sys
from importlib import import_module
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from training.reuse import packet_layout


def load_kernels():
    # Isolate the stub imports even when another test already loaded Triton.
    package = NS(__spec__=None, __path__=sys.modules["training.reuse"].__path__)
    tl = NS(constexpr=int, int64=torch.int64)
    triton = NS(jit=lambda f: f, language=tl, next_power_of_2=lambda n: 1 << (n-1).bit_length())
    with patch.dict(sys.modules, {"_cpu": package, "_cpu.compile_ordered": NS(check=MagicMock()),
                                  "triton": triton, "triton.language": tl}):
        return import_module("_cpu.private_kernels"), import_module("_cpu.compile_private")


def inputs(owners):
    def bf(*shape):
        return torch.empty(shape, dtype=torch.bfloat16)

    n = len(owners)*32
    norm = NS(weight=bf(128), variance_epsilon=1e-6)
    key, value = bf(4, 3, 2, 1, 8, 192, 128)[:, 1].unbind(1)
    return dict(q=bf(1, n, 4096), k=bf(1, n, 1024), v=bf(1, n, 1024),
                attn=NS(q_norm=norm, k_norm=norm), cos=bf(1, 1, n, 128), sin=bf(1, 1, n, 128),
                slots=torch.arange(n), key=key, value=value, positions=torch.arange(n),
                route=torch.empty(n, 32, dtype=torch.long), owners=owners)


class PrivateKernels(TestCase):
    @patch.object(torch.Tensor, "is_cuda", True)
    def test_launch_and_owner_offsets(self):
        mod, _ = load_kernels()
        for owners in ((1, 0), (3, 1), (2, 0, 3), (3, 1, 0, 2)):
            x = inputs(owners)
            n = 32*len(owners)
            with patch.object(mod, "_private_cache") as cache, patch.object(mod, "_private_partial") as partial, \
                    patch.object(mod, "_combine") as combine:
                result = mod.attend(**x)
            cache.__getitem__.assert_called_once_with((n*40,))
            partial.__getitem__.assert_called_once_with((11, 8, n//4))
            combine.__getitem__.assert_called_once_with((n*32,))
            a, b, c = [k.__getitem__.return_value.call_args.args for k in (cache, partial, combine)]
            self.assertIs(a[8], b[0])
            self.assertIs(c[4], result)
            self.assertEqual(c[5:], (3, 4))
            self.assertEqual(a[11], b[8])
            self.assertGreater(a[11], 1)
            # Triton pointer arithmetic counts elements. Probe both ends of each request.
            def ptr(t):
                return t.data_ptr()//t.element_size()

            bits = torch.tensor(a[11], dtype=torch.int32)
            mod._cache, mod._partial_unit = MagicMock(), MagicMock()
            for i, owner in enumerate(owners):
                key, value = ptr(x["key"][owner]), ptr(x["value"][owner])
                row = i*32
                start = row*32*3
                for warp, unit in ((0, 0), (32*40-1, 7)):
                    mod.tl.program_id = (row*40+warp, 0, 8*i+unit).__getitem__
                    mod._private_cache(*map(ptr, a[:11]), bits, *a[12:])
                    self.assertEqual(mod._cache.call_args.args[9:11], (key, value))
                    mod._private_partial(*map(ptr, b[:8]), bits, *b[9:])
                    mod._partial_unit.assert_called_with(
                        ptr(a[8])+row*4096, key, value, ptr(x["positions"])+row, ptr(x["route"])+row*32,
                        ptr(c[1])+start*128, ptr(c[2])+start, ptr(c[3])+start, 32, 192, True, True, unit)

    @patch.object(torch.Tensor, "is_cuda", True)
    def test_invalid_layouts(self):
        mod, _ = load_kernels()
        x = inputs((2, 0))
        for invalid in (dict(owners=(1, 1)), dict(owners=(False, 3)), dict(owners=(4, 2)),
                        dict(q=x["q"][:, :-1]), dict(route=x["route"][:, :31]),
                        dict(slots=x["slots"].int()), dict(value=x["key"]),
                        dict(key=x["key"][:1].expand_as(x["key"])),
                        dict(value=x["value"].contiguous()), dict(key=x["key"].transpose(-1, -2))):
            with self.subTest(fields=list(invalid)), self.assertRaises(ValueError):
                mod.attend(**(x | invalid))

    def test_compiler_signatures(self):
        _, compiler = load_kernels()
        compiler.main()
        coverage = []
        for call in compiler.check.call_args_list:
            arch, kernel, sig, constants, warps, stages = call.args
            coverage.append((arch, kernel))
            self.assertEqual(list(inspect.signature(kernel).parameters), [*sig, *constants])
            if kernel in (compiler._private_cache, compiler._private_partial):
                self.assertEqual(sig["owner_bits"], "i32")
                self.assertEqual(constants["owner_stride"], 36*2*8*packet_layout.CAPACITY*128)
                self.assertEqual((warps, stages), (1, 3) if kernel is compiler._private_cache else (4, 2))
        self.assertCountEqual(coverage, [(arch, kernel) for arch in (86, 89, 90)
                                       for kernel in (compiler._cache, compiler._private_cache, compiler._partial,
                                                      compiler._partial, compiler._private_partial, compiler._combine)])
