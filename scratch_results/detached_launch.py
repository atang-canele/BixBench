"""Double-fork daemonizer so run_study.py survives the launching session/terminal closing.

Usage: python3 scratch_results/detached_launch.py <logfile> <cmd...>
"""
import os
import sys

logfile = sys.argv[1]
cmd = sys.argv[2:]

pid = os.fork()
if pid > 0:
    os.waitpid(pid, 0)
    sys.exit(0)

os.setsid()

pid2 = os.fork()
if pid2 > 0:
    os._exit(0)

with open(logfile, "ab") as f:
    os.dup2(f.fileno(), 1)
    os.dup2(f.fileno(), 2)
devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(devnull, 0)

pidfile = logfile + ".pid"
with open(pidfile, "w") as f:
    f.write(str(os.getpid()))

os.execvp(cmd[0], cmd)
