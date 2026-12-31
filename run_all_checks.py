"""Runs every computational check reported in the paper and its supplement.
Usage: python run_all_checks.py   (about two minutes; output also saved to checks_output.txt)"""
import platform, subprocess, sys, time
import numpy
scripts = ["pcea_reference.py", "verify_all.py", "price_check.py", "capture_check.py", "priority_check.py", "curve_check.py", "curve_trading_check.py", "sequential_check.py", "primary_check.py"]
with open("checks_output.txt", "w") as log:
    head = f"Python {platform.python_version()}, NumPy {numpy.__version__}\n"; print(head); log.write(head + "\n")
    for s in scripts:
        t = time.time()
        out = subprocess.run([sys.executable, s], capture_output=True, text=True)
        block = f"===== {s} ({time.time()-t:.0f}s, exit {out.returncode}) =====\n{out.stdout}{out.stderr}\n"
        print(block); log.write(block); log.flush()
