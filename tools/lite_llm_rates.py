"""Compare eight independent synchronized decode measurements, in milliseconds."""
import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(rows):
    if len(rows) != 8:
        raise ValueError("Expected eight independent runs")
    rates = []
    for row in rows:
        ms = row["decode_ms"]
        if not math.isfinite(ms) or ms <= 0 or row["decode_steps"] != 127:
            raise ValueError("Expected 127 timed forwards and positive elapsed milliseconds")
        rates.append(127000 / ms)
    median = statistics.median(rates)
    return dict(tok_s=rates, minimum=min(rates), median=median, maximum=max(rates),
                delta_vs_claim_pct=100 * (median / 97.19 - 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.runs.read_text(encoding="utf-8-sig"))), indent=2))
