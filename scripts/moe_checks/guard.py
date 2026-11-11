"""Run a command and kill it before macOS runs out of memory.

usage: python guard.py <label> -- <command...>

Stops the process group at memory pressure level 4 (critical) or when swap
grows by more than GUARD_SWAP_GB (default 3), then prints one JSON line.
"""

import json
import os
import signal
import subprocess
import sys
import time

import psutil

SWAP_LIMIT = int(float(os.environ.get("GUARD_SWAP_GB", "3")) * 1024**3)


def pressure() -> int:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    except Exception:
        return 0


label = sys.argv[1]
command = sys.argv[sys.argv.index("--") + 1:]
swap_start = psutil.swap_memory().used
start = time.time()
child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
worst, swap_peak, killed = 1, 0, None
while child.poll() is None:
    level = pressure()
    grown = psutil.swap_memory().used - swap_start
    worst = max(worst, level)
    swap_peak = max(swap_peak, grown)
    if level >= 4 or grown > SWAP_LIMIT:
        killed = f"pressure {level}, swap +{grown / 2**30:.1f} GB"
        os.killpg(child.pid, signal.SIGKILL)
        break
    time.sleep(0.5)
out, err = child.communicate()
print(json.dumps({
    "label": label,
    "seconds": round(time.time() - start, 1),
    "returncode": child.returncode,
    "killed": killed,
    "worst_pressure": worst,
    "swap_growth_gb": round(swap_peak / 2**30, 2),
    "stdout_tail": out[-3000:],
    "stderr_tail": err[-800:],
}), flush=True)
