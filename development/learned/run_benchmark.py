"""
run_benchmark.py
----------------
Scores the learned experts with the shared harness (eval/benchmark.py): same
seeded test mixtures, same metrics, plus noisy / rnnoise / DSP MoE references.
Imports benchmark as a module (not __main__) so that learned.methods registers
into the same METHODS table the worker processes use.

  python learned/run_benchmark.py --split test --tag test_learned
  python learned/run_benchmark.py --set xsource --tag test_xsource --methods ...
  (--set xsource: unseen VCTK speakers + unseen noise sources, learned/data_v2.py)
"""
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ROOT, os.path.join(_ROOT, "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)
import benchmark  # noqa: E402
import learned.methods  # noqa: E402,F401

METHODS = ["noisy", "rnnoise", "moe_manager_fb", "learned_gen_small", "learned_gen_large",
           "learned_spec_1", "learned_spec_2", "learned_spec_3", "learned_spec_4",
           "learned_moe_oracle", "learned_moe_manager"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--set", default="standard", choices=["standard", "xsource"])
    a = ap.parse_args()
    if a.set == "xsource":
        from learned.data_v2 import build_xsource_set
        benchmark.build_set = lambda root, split, seed, **kw: build_xsource_set(root, seed)
    benchmark.summarize(benchmark.run(a.methods, a.split, 0, tag=a.tag,
                                      extra_module="learned.methods", ood=a.ood))
