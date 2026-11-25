#!/usr/bin/env python3
"""CPU binding for scripts/bench_mpi_scan.sh: one MPI task per physical core, whatever the scheduler would do with
hardware threads. Prints the value for srun --cpu-bind=...
usage: bench_cores.py <tasks> <threads per task> [one]
  threads = 1:        map_cpu:<first hardware thread of each of the first <tasks> cores>
  threads > 1:        mask_cpu:<mask of <threads> whole cores per task>
  one:                every task on the first hardware thread of one core, however many threads it runs (oversubscribed)
  cores               prints the number of usable cores
Only CPUs this process may use are taken (so it works inside a job on a shared node)."""
import os
import subprocess
import sys

allowed = os.sched_getaffinity(0)
cores = {}
for line in subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET"], capture_output=True, text=True).stdout.splitlines():
    if line.startswith("#"):
        continue
    cpu, core, socket = (int(x) for x in line.split(",")[:3])
    if cpu in allowed:
        cores.setdefault((socket, core), []).append(cpu)
first = sorted(min(c) for c in cores.values())
if sys.argv[1] == "cores":
    print(len(first))
    sys.exit(0)
tasks, threads = int(sys.argv[1]), int(sys.argv[2])
one = len(sys.argv) > 3 and sys.argv[3] == "one"
need = tasks if (threads == 1 or one) else tasks * threads
if need > len(first):
    sys.exit(f"bench_cores: {need} cores needed, {len(first)} usable")
if threads == 1 or one:
    print("map_cpu:" + ",".join(str(c) for c in first[:tasks]))
else:
    masks = []
    for t in range(tasks):
        m = 0
        for c in first[t * threads:(t + 1) * threads]:
            m |= 1 << c
        masks.append(hex(m))
    print("mask_cpu:" + ",".join(masks))
