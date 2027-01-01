"""Check the CPU preflight's Triton arguments without invoking the compiler."""
import runpy
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from training import reuse
from training.reuse import packet_layout


def compile_plan(*args):
    calls = []
    ordered = Mock()

    def record(source, *, target, options):
        name, signature, constants = source
        calls.append((target, name, signature["out"], constants, options))
        return NS(metadata=NS(shared=0))

    modules = {
        "triton": NS(compile=record, next_power_of_2=lambda n: 1 << (n-1).bit_length()),
        "triton.compiler": NS(ASTSource=lambda fn, signature, constexprs: (fn.__name__, signature, constexprs)),
        "triton.backends.compiler": NS(GPUTarget=lambda backend, arch, warp: arch),
        "training.reuse.matmul": NS(_dot=NS(__name__="_dot"), _sum_parts=NS(__name__="_sum_parts")),
        "training.reuse.compile_ordered": NS(_combine="combine", _partial="partial", _search="search", check=ordered),
    }
    with (patch.dict(sys.modules, modules), patch.dict(vars(reuse)),
          patch.object(sys, "argv", ["compile_groups", *args]),
          patch("builtins.print"), patch("sys.stderr")):
        sys.modules.pop("training.reuse.compile_kernels", None)
        runpy.run_module("training.reuse.compile_groups", run_name="__main__")
    return calls, ordered.call_args_list


class WidePreflight(TestCase):
    def test_extra_products(self):
        base, attention = compile_plan()
        wide, wide_attention = compile_plan("--wide")
        self.assertEqual(wide_attention, attention)
        self.assertEqual(len(base), 3*(5*4+1))
        self.assertTrue(all(options == dict(num_warps=4, num_stages=3) for *_, options in base))
        self.assertEqual([call for call in wide if call[3].get("bm") != 128], base)
        expected = [
            (arch, "_dot", "*fp32" if parts == 4 else "*bf16",
             dict(n=n, k=k, parts=parts, bn=64, bk=64, bm=128, interleave=False),
             dict(num_warps=8, num_stages=3))
            for arch in (86, 89, 90)
            for n, k, parts in [(4096, 4096, 4), (12288, 4096, 1), (4096, 12288, 4), (151936, 4096, 1)]
        ]
        self.assertEqual([call for call in wide if call[3].get("bm") == 128], expected)

    def test_switching_remains_separate(self):
        products, attention = compile_plan("--switching")
        self.assertEqual(products, compile_plan()[0])
        partials = [call.args[3]["rows"] for call in attention if call.args[1] == "partial"]
        self.assertEqual(partials, [n for n, _ in packet_layout.SWITCH_LAYOUTS]*3)
        with self.assertRaises(SystemExit) as error:
            compile_plan("--switching", "--wide")
        self.assertEqual(error.exception.code, 2)
