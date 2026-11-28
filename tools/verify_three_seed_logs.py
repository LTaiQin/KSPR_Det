#!/usr/bin/env python3
"""
Verify all 18 complete Detectron2 multi-seed training/evaluation logs in
`logs_three_seeds/` (ZSFooD and UEC FOOD 256 x 3 methods x seeds {9, 99, 999}).

Reproduces:
  - Main Paper Tables 1 & 2 (exact 3-seed means and sample SDs, ddof=1)
  - Main Paper Tables 4, 5, and 6 (exact canonical fixed-seed run: seed=99)
"""

from collections import defaultdict
from pathlib import Path
import re
import statistics


def main() -> None:
    log_dir = Path(__file__).resolve().parent.parent / "logs_three_seeds"
    logs = sorted(log_dir.glob("*.txt"))
    assert len(logs) == 18, f"Expected 18 logs in {log_dir}, found {len(logs)}"

    groups = defaultdict(list)
    for path in logs:
        txt = path.read_text(encoding="utf-8", errors="replace")
        seens = [float(x) for x in re.findall(r"Seen bbox AP50:\s*([0-9.]+)", txt)]
        unseens = [float(x) for x in re.findall(r"Unseen bbox AP50:\s*([0-9.]+)", txt)]
        alls = [
            float(m.group(2))
            for m in re.finditer(
                r"copypaste: AP,AP50,AP75[^\n]*\n[^\n]*copypaste:\s*([0-9.]+),([0-9.]+),([0-9.]+)",
                txt,
            )
        ]
        best_idx = max(range(len(unseens)), key=lambda i: unseens[i])
        m = re.match(r"^(zsfood|uec)_(classname|kspr_recon|kspr_det)_seed(\d+)\.txt$", path.name)
        assert m, f"Unexpected log filename: {path.name}"
        ds, method, seed = m.group(1), m.group(2), int(m.group(3))
        groups[(ds, method)].append((seed, unseens[best_idx], seens[best_idx], alls[best_idx]))

    print("=" * 98)
    print(f"{'Dataset':<10} {'Method':<12} {'Seed 9 (N/B/All)':<22} {'Seed 99 (N/B/All)':<22} {'Seed 999 (N/B/All)':<22}")
    print("-" * 98)
    for ds in ("zsfood", "uec"):
        for method in ("classname", "kspr_recon", "kspr_det"):
            rows = sorted(groups[(ds, method)], key=lambda x: x[0])
            s = {r[0]: f"{r[1]:.2f}/{r[2]:.2f}/{r[3]:.2f}" for r in rows}
            print(f"{ds:<10} {method:<12} {s[9]:<22} {s[99]:<22} {s[999]:<22}")

    print("\n" + "=" * 98)
    print(f"{'Dataset':<10} {'Method':<12} {'AP50-N (Mean ± SD)':<24} {'AP50-B (Mean ± SD)':<24} {'AP50-All (Mean ± SD)':<24}")
    print("-" * 98)
    for ds in ("zsfood", "uec"):
        for method in ("classname", "kspr_recon", "kspr_det"):
            rows = groups[(ds, method)]
            ns, bs, als = [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]
            print(
                f"{ds:<10} {method:<12} "
                f"{statistics.mean(ns):6.2f} ± {statistics.stdev(ns):.2f}           "
                f"{statistics.mean(bs):6.2f} ± {statistics.stdev(bs):.2f}           "
                f"{statistics.mean(als):6.2f} ± {statistics.stdev(als):.2f}"
            )
    print("=" * 98)


if __name__ == "__main__":
    main()
