"""Check verbose OMG logs for synthetic D1 Gate only. No device claims."""
from pathlib import Path
import re
import sys

def check(log, unsigned=False):
    if "not in the graph" in log:
        return "REJECT unmatched quantization parameters"
    for node in (["0", "0.offset.lora_A"] if unsigned else ["0"]):
        for i in (0, 1):
            if f"nodeName:{node}, inputIndex: {i}." not in log:
                return f"REJECT missing {node} input {i}"
    if "offline model success" not in log or "cannot find a valid kernel" in log:
        return "REJECT compiler failure"
    if not re.search(r"kernelBin:.*QuantBatchMatmulV3_", log):
        return "REJECT missing quantized matrix kernel"
    return "MATCHED only; verify weight bit depth and device execution separately"

if __name__ == "__main__":
    result = check(Path(sys.argv[1]).read_text(errors="replace"), "--unsigned" in sys.argv)
    print(result)
    sys.exit(int(result.startswith("REJECT")))
