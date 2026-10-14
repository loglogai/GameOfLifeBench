"""Run a command and, when it ends, kill every process it left behind (Linux).

    python3 reap.py [--cpus 0,1] -- <command> [args...]

This process becomes a child subreaper, so descendants orphaned by the
command (nohup, setsid, double forks) are re-parented to it instead of init.
When the command exits, or this process gets SIGTERM, all of them are killed.
With --cpus, the whole tree is pinned to those cores. Stdin, stdout and
stderr pass straight through.
"""

import ctypes
import os
import signal
import subprocess
import sys

PR_SET_CHILD_SUBREAPER = 36


def descendants(root: int) -> list:
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                # the command name may contain spaces; ppid is the 2nd field after it
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    found, stack = [], [root]
    while stack:
        for child in children.get(stack.pop(), []):
            found.append(child)
            stack.append(child)
    return found


def kill_descendants() -> None:
    for _ in range(3):  # a dying process may fork once more; repeat until nothing is left
        pids = descendants(os.getpid())
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        while True:  # reap the zombies re-parented to us
            try:
                if os.waitpid(-1, os.WNOHANG) == (0, 0):
                    break
            except ChildProcessError:
                break


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--cpus"]:
        os.sched_setaffinity(0, {int(c) for c in args[1].split(",")})  # inherited by every child
        args = args[2:]
    if args[:1] == ["--"]:
        args = args[1:]
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        sys.exit("reap.py: prctl(PR_SET_CHILD_SUBREAPER) failed")

    def on_term(signum, frame):
        kill_descendants()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)
    code = subprocess.call(args)
    kill_descendants()
    sys.exit(code)


if __name__ == "__main__":
    main()
