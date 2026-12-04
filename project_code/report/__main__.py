"""Build the bundle, the thesis figures and the dashboard folder from committed results.

    python -m project_code.report --output results/figures/<YYYY-MM-DD>

Writes ``<output>/bundle`` (tidy CSVs, manifest.json, bundle.js), ``<output>/figures``
(PNG and SVG) and ``<output>/dashboard`` (index.html + bundle.js). Refuses an existing folder.
Validation split only; see docs/figures.md.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from . import bundle, figures

DASHBOARD = Path(__file__).parent / "dashboard" / "index.html"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"{output} already exists; choose a fresh folder")
    if bundle.ROOT / "results/final-test" in output.parents:
        raise SystemExit("figures are validation-only; do not write under results/final-test")
    torch.set_num_threads(4)
    command = "python -m project_code.report " + " ".join(argv if argv is not None else sys.argv[1:])
    tables, meta = bundle.build(output / "bundle", command=command)
    written = figures.render(output / "bundle", output / "figures")
    (output / "dashboard").mkdir()
    shutil.copy2(DASHBOARD, output / "dashboard" / "index.html")
    shutil.copy2(output / "bundle" / "bundle.js", output / "dashboard" / "bundle.js")
    print(json.dumps({"output": str(output), "arms": meta["arms"], "comparisons": meta["comparisons"],
                      "max_logQ_difference_from_comparisons": meta["max_logQ_difference_from_comparisons"],
                      "rows": meta["rows"], "figures": len(written)}))


if __name__ == "__main__":
    main()
