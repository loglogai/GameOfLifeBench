"""Run a model on Game of Life inversion tasks and score its answers.

    python run_eval.py tasks/pilot_m5_n10.jsonl --model claude-opus-5-5
    python run_eval.py tasks/pilot_m5_n10.jsonl --model cli:claude-opus-5-5 --tools code   # via `claude -p`
    python run_eval.py tasks/pilot_m5_n10.jsonl --model codex:gpt-6-astra --tools code     # via `codex exec`
    python run_eval.py tasks/pilot_m5_n10.jsonl --model baseline:oracle   # harness check, no API

Results are appended to results/<tasks>__<model>.jsonl, one line per task.
Re-running skips tasks that already have a result (failed API calls are retried).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from life import bbox, parse, verify

MAX_ANSWER_SIDE = 100

PROMPT = """\
Conway's Game of Life is played on an infinite grid of cells, each either live or dead. Every cell has 8 neighbours (horizontal, vertical and diagonal). The whole grid updates simultaneously, one step at a time:
- a live cell with 2 or 3 live neighbours stays live; any other live cell dies;
- a dead cell with exactly 3 live neighbours becomes live; any other dead cell stays dead.

Here is a target pattern. `#` is a live cell and `.` is a dead cell; every cell outside the drawn rectangle is dead.

<target>
{target}
</target>

Find a starting pattern which becomes exactly the target pattern after exactly {n} steps. "Exactly" means the entire grid must match at step {n}: the target's live cells and no live cells anywhere else. Position does not matter: the target may appear anywhere on the grid. Only step {n} is checked; the earlier steps can be anything.

{guarantee}{notes}

Write your starting pattern in the same format (rows of `#` and `.`; surrounding dead cells may be omitted) inside <answer></answer> tags. Only the last <answer> block is graded."""

GUARANTEE = "At least one solution exists."
GUARANTEE_WITH_SIZE = "At least one solution exists that fits within a {m}x{m} square."


# Optional paragraph between the guarantee and the answer format.
BUDGET_NOTE = "You have {budget} to solve it."


def format_budget(hours: float) -> str:
    if hours == int(hours):
        return f"{int(hours)} hour{'s' if hours != 1 else ''}"
    return f"{round(hours * 60)} minutes"


def build_prompt(task: dict, reveal_size: bool = False, notes: tuple = ()) -> str:
    guarantee = (GUARANTEE_WITH_SIZE if reveal_size else GUARANTEE).format(m=task["m"], n=task["n"])
    return PROMPT.format(target=task["target"], n=task["n"], guarantee=guarantee,
                         notes="".join("\n\n" + note for note in notes))


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[^\n]*\n|\n?```\s*$")


def extract_answer(text: str) -> Optional[str]:
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return None
    return _FENCE_RE.sub("", matches[-1].strip()).strip()


def score(task: dict, response: str) -> dict:
    """Pass/fail plus diagnostics for one model response."""
    result = {"solved": False, "overlap": 0.0, "error": None}
    answer = extract_answer(response)
    if answer is None:
        result["error"] = "no <answer> block"
        return result
    try:
        candidate = parse(answer)
    except ValueError as e:
        result["error"] = f"unparseable answer: {e}"
        return result
    if max(bbox(candidate)) > MAX_ANSWER_SIDE:
        result["error"] = f"answer larger than {MAX_ANSWER_SIDE}x{MAX_ANSWER_SIDE}"
        return result
    solved, overlap = verify(candidate, parse(task["target"]), task["n"])
    result.update(solved=solved, overlap=round(overlap, 4), answer_live=len(candidate))
    return result


# --- models -----------------------------------------------------------------

def baseline(name: str):
    """Offline answerers for checking the harness: `oracle` submits the
    reference solution (should score 100%), `identity` submits the target
    itself (should score 0% since targets on a cycle are filtered out)."""
    answers = {
        "oracle": lambda task: task["reference"],
        "identity": lambda task: task["target"],
    }
    if name not in answers:
        sys.exit(f"unknown baseline {name!r}; choose from {sorted(answers)}")
    return lambda task, prompt: (f"<answer>\n{answers[name](task)}\n</answer>", {})


def claude(model: str, effort: Optional[str], max_tokens: int):
    import anthropic

    client = anthropic.Anthropic(max_retries=8)
    extra = {"output_config": {"effort": effort}} if effort else {}

    def ask(task: dict, prompt: str):
        # No refusal fallback on purpose: a fallback model answering would
        # silently change which model is being evaluated. Refusals are recorded.
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
            **extra,
        ) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        meta = {
            "stop_reason": msg.stop_reason,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
            "request_id": msg._request_id,
        }
        return text, meta

    return ask


# Paths a code-enabled CLI run must not read: this repo (tasks hold the
# reference solutions, results hold earlier answers) and Claude transcripts
# that may have discussed the tasks. Extend with --deny-read.
DEFAULT_DENY_READ = [
    os.path.dirname(os.path.abspath(__file__)),
    os.path.expanduser("~/.claude/projects"),
    os.path.expanduser("~/Library/Application Support/Claude"),
]
CODE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
# Replaces Claude Code's agentic system prompt when tools are off; with it the
# model wrote fake tool calls as text and reported results it never computed.
NO_TOOLS_SYSTEM = (
    "You have no tools in this conversation: you cannot run code, use a terminal, "
    "browse the web or read files. Work everything out yourself and answer in text."
)


def cli_settings(tools: str, deny_read: list) -> dict:
    if tools == "none":
        return {}
    # WebFetch(domain:*) in deny also bars every host for sandboxed Bash.
    deny = ["WebFetch", "WebFetch(domain:*)", "WebSearch"] + [f"Read(/{p.rstrip('/')}/**)" for p in deny_read]
    return {
        # -p mode can't ask for approval, so pre-approve the tools; deny wins over allow
        "permissions": {"allow": CODE_TOOLS.split(","), "deny": deny},
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "network": {"strictAllowlist": True},
            "filesystem": {"denyRead": deny_read},
        },
        "disableClaudeAiConnectors": True,
    }


def clean_env(**extra) -> dict:
    """A minimal environment, so nothing from a parent agent session leaks in."""
    keep = ("HOME", "USER", "LOGNAME", "PATH", "SHELL", "LANG", "TERM", "TMPDIR", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
    return {**{k: v for k, v in os.environ.items() if k in keep}, **extra}


def work_dir():
    """A fresh empty directory for one task, deleted afterwards."""
    import tempfile
    root = os.path.join(tempfile.gettempdir(), "golbench-work")
    os.makedirs(root, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def process_table() -> dict:
    """{pid: (ppid, start time)} for every process."""
    import subprocess
    table = {}
    for line in subprocess.run(["ps", "-Ao", "pid=,ppid=,lstart="], capture_output=True, text=True).stdout.splitlines():
        pid, ppid, start = line.split(None, 2)
        table[int(pid)] = (int(ppid), start)
    return table


def processes_in(directory: str) -> list:
    """Pids of processes whose working directory is inside `directory`."""
    import subprocess
    out = subprocess.run(["lsof", "-d", "cwd", "-Fpn"], capture_output=True, text=True).stdout
    pids, pid, prefix = [], None, os.path.realpath(directory) + "/"
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n") and (os.path.realpath(line[1:]) + "/").startswith(prefix):
            pids.append(pid)
    return pids


def descendants(root: int, table: dict) -> dict:
    """{pid: start time} for all descendants of root."""
    children = {}
    for pid, (ppid, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    found, stack = {}, [root]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found[child] = table[child][1]
                stack.append(child)
    return found


class CorePool:
    """Disjoint sets of CPU cores, one set per running task (Linux only), so
    parallel tasks can't take each other's compute."""

    def __init__(self, spec: str, per_task: int):
        cores = []
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            cores += range(int(lo), int(hi or lo) + 1)
        self.free = [tuple(cores[i:i + per_task]) for i in range(0, len(cores) - per_task + 1, per_task)]
        self.lock = threading.Condition()

    def acquire(self) -> tuple:
        with self.lock:
            while not self.free:
                self.lock.wait()
            return self.free.pop(0)

    def release(self, cores: tuple) -> None:
        with self.lock:
            self.free.append(cores)
            self.lock.notify()


CPU_POOL: Optional[CorePool] = None  # set from --cpus


def run_streaming(cmd: list, cwd: str, env: dict, prompt: str, timeout: int, on_event) -> tuple:
    """Run an agent CLI with the prompt on stdin, passing each JSON line it
    prints to on_event. Stops after `timeout` seconds. At the end, every
    process the agent spawned is killed: models start background solvers in
    their own process groups and directories, which otherwise outlive the
    task: anything seen as a descendant, and anything still working inside the
    task's directory (which catches jobs detached with nohup/setsid there).
    Returns (timed_out, returncode, non-JSON output)."""
    import signal
    import subprocess

    linux = sys.platform.startswith("linux")
    cores = CPU_POOL.acquire() if CPU_POOL else None
    if linux:  # reap.py is a child subreaper: it catches and kills even double-forked leftovers
        pin = ["--cpus", ",".join(map(str, cores))] if cores else []
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reap.py"), *pin, "--"] + cmd
    timed_out, stray, spawned = [], [], {}
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, start_new_session=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def track():  # elsewhere orphans go to launchd, so record descendants while they're attached
        while proc.poll() is None:
            spawned.update(descendants(proc.pid, process_table()))
            time.sleep(1)

    def kill_all():
        if linux and proc.poll() is None:
            proc.terminate()  # reap.py kills its descendants on SIGTERM
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if linux:
            return
        table = process_table()
        doomed = [pid for pid, start in spawned.items() if pid in table and table[pid][1] == start]  # not a reused pid
        for pid in doomed + processes_in(cwd):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def expire():
        timed_out.append(True)
        if not linux:
            spawned.update(descendants(proc.pid, process_table()))
        kill_all()

    proc.stdin.write(prompt)
    proc.stdin.close()
    if not linux:
        threading.Thread(target=track, daemon=True).start()
    timer = threading.Timer(timeout, expire)
    timer.start()
    try:
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                stray.append(line)
                continue
            on_event(event)
        proc.wait()
    finally:
        timer.cancel()
        kill_all()
        if cores:
            CPU_POOL.release(cores)
    return bool(timed_out), proc.returncode, "".join(stray)


def write_transcript(log, event: dict) -> None:
    """Append the readable parts of one stream-json event to a task transcript:
    streamed thinking summaries and text, tool calls and their results."""
    kind = event.get("type")
    if kind == "stream_event":
        ev = event["event"]
        if ev["type"] == "content_block_start" and ev["content_block"]["type"] in ("thinking", "text"):
            log.write(f"\n\n[{ev['content_block']['type']}]\n")
        elif ev["type"] == "content_block_delta":
            log.write(ev["delta"].get("thinking") or ev["delta"].get("text") or "")
    elif kind == "assistant":
        for b in event["message"]["content"]:
            if b["type"] == "tool_use":
                log.write(f"\n\n[tool {b['name']}] {json.dumps(b['input'])[:4000]}")
    elif kind == "user" and isinstance(event["message"].get("content"), list):
        for b in event["message"]["content"]:
            if b.get("type") == "tool_result":
                out = b.get("content")
                if isinstance(out, list):
                    out = "".join(x.get("text", "") for x in out)
                log.write(f"\n[result] {str(out)[:4000]}")
    elif kind == "system" and event.get("subtype") == "thinking_tokens":
        n, d = event.get("estimated_tokens", 0), event.get("estimated_tokens_delta", 0)
        if n // 10000 > (n - d) // 10000:
            log.write(f" [~{n // 1000}k thinking tokens] ")
    elif kind == "result":
        log.write(f"\n\n[done] {event.get('subtype')}, stop={event.get('stop_reason')}, turns={event.get('num_turns')}, "
                  f"output_tokens={(event.get('usage') or {}).get('output_tokens')}, {round((event.get('duration_ms') or 0) / 1000)}s\n")
    log.flush()



def claude_cli(model: str, effort: Optional[str], tools: str, timeout: int, deny_read: list, transcript_dir: str):
    """Run each task through `claude -p` in a fresh empty directory. tools="none" disables every
    tool; tools="code" allows Bash and file tools with web tools denied and
    Bash sandboxed with no network. A readable transcript with thinking
    summaries streams to <transcript_dir>/<task id>.txt."""
    import shutil

    binary = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not binary:
        sys.exit("claude CLI not found; put it on PATH or set CLAUDE_BIN")
    # Claude Code keeps Bash output files under /tmp/claude-<uid>; denying reads
    # there makes every non-builtin command's output silently disappear.
    cc_tmp = os.path.realpath(f"/tmp/claude-{os.getuid()}")
    for p in deny_read:
        if (cc_tmp + "/").startswith(os.path.realpath(p).rstrip("/") + "/"):
            sys.exit(f"--deny-read {p} covers {cc_tmp}, which Claude Code needs; deny a subdirectory instead")
    # --thinking-display is undocumented; "summarized" returns readable thinking
    # summaries instead of empty thinking blocks. It changes visibility only.
    cmd = [binary, "-p", "--model", model, "--output-format", "stream-json", "--verbose",
           "--include-partial-messages", "--thinking-display", "summarized",
           "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
           "--tools", "" if tools == "none" else CODE_TOOLS, "--disallowedTools", "mcp__*"]
    if effort:
        cmd += ["--effort", effort]
    if tools == "none":
        cmd += ["--system-prompt", NO_TOOLS_SYSTEM]
    else:
        # dontAsk: anything not pre-approved is refused (a -p run without a mode may start in auto)
        cmd += ["--permission-mode", "dontAsk", "--settings", json.dumps(cli_settings(tools, deny_read))]
    os.makedirs(transcript_dir, exist_ok=True)

    def ask(task: dict, prompt: str):
        env = clean_env(CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
        # Every text block the model writes is graded (last <answer> wins), so an
        # answer given before a timeout still counts.
        results, texts = [], []

        def on_event(event):
            write_transcript(log, event)
            if event.get("type") == "assistant":
                texts.extend(b["text"] for b in event["message"]["content"] if b["type"] == "text")
            elif event.get("type") == "result":
                results.append(event)

        t0 = time.time()
        with work_dir() as cwd, open(os.path.join(transcript_dir, f"{task['id']}.txt"), "w") as log:
            timed_out, code, stray = run_streaming(cmd, cwd, env, prompt, timeout, on_event)
        if timed_out:
            return "\n\n".join(texts), {"stop_reason": "timeout", "duration_s": round(time.time() - t0)}
        if not results:
            raise RuntimeError(f"claude exited {code}: {stray.strip()[:500]}")
        res = results[-1]
        total = lambda key: sum((r.get("usage") or {}).get(key) or 0 for r in results)
        refused = res.get("stop_reason") == "refusal" or "safeguards flagged" in str(res.get("result"))
        if not refused and (res.get("is_error") or res.get("subtype") != "success"):
            # usage limits, auth and API errors: recorded as api_error and retried on the next run
            raise RuntimeError(f"{res.get('subtype')}: {str(res.get('result'))[:500]}")
        meta = {
            "stop_reason": res.get("stop_reason"),
            "input_tokens": total("input_tokens") + total("cache_read_input_tokens") + total("cache_creation_input_tokens"),
            "output_tokens": total("output_tokens"),
            "thinking_tokens": sum(((r.get("usage") or {}).get("output_tokens_details") or {}).get("thinking_tokens") or 0
                                   for r in results),
            "num_turns": sum(r.get("num_turns") or 0 for r in results),
            "duration_s": round(time.time() - t0),
            "cost_usd": sum(r.get("total_cost_usd") or 0 for r in results),
        }
        if refused:
            # a safety-classifier stop is the model's outcome, scored as a failure, not retried
            return "\n\n".join(texts), {**meta, "stop_reason": "refusal", "refusal": str(res.get("result"))[:500]}
        return "\n\n".join(texts) or res.get("result") or "", meta

    return ask


CODEX_DISABLED_FEATURES = [
    # ChatGPT app connectors, browser/computer use and plugins act outside the
    # sandbox; goals, sub-agents and image generation have no Claude counterpart.
    "apps", "browser_use", "browser_use_external", "computer_use", "plugins", "remote_plugin",
    "tool_suggest", "skill_search", "hooks", "goals", "multi_agent", "image_generation",
]


# With --tools none: every way Codex can run something (shell, unified exec, the
# JavaScript code-mode host, sleep, image viewing). Code mode then fails closed.
CODEX_EXEC_FEATURES = ["shell_tool", "unified_exec", "unified_exec_tty", "code_mode_host", "sleep_tool",
                       "view_image", "workspace_dependencies"]


def toml_inline(value) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {toml_inline(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def write_codex_transcript(log, event: dict) -> None:
    """Append the readable parts of one `codex exec --json` event to a task
    transcript: reasoning summaries, messages, shell commands and their output."""
    kind, item = event.get("type"), event.get("item") or {}
    if kind == "item.started" and item.get("type") == "command_execution":
        log.write(f"\n\n[tool shell] {item.get('command')}")
    elif kind == "item.completed":
        t = item.get("type")
        if t == "reasoning":
            log.write(f"\n\n[thinking]\n{item.get('text', '')}")
        elif t == "agent_message":
            log.write(f"\n\n[text]\n{item.get('text', '')}")
        elif t == "command_execution":
            log.write(f"\n[result] (exit {item.get('exit_code')}) {item.get('aggregated_output', '')[-4000:]}")
        elif t == "file_change":
            log.write(f"\n\n[tool apply_patch] {json.dumps(item.get('changes'))[:4000]}")
        else:
            log.write(f"\n\n[{t}] {json.dumps(item)[:2000]}")
    elif kind in ("turn.completed", "turn.failed", "error"):
        log.write(f"\n\n[{kind}] {json.dumps({k: v for k, v in event.items() if k != 'type'})[:1000]}\n")
    log.flush()


def codex_cli(model: str, effort: Optional[str], timeout: int, deny_read: list, transcript_dir: str,
              tools: str = "code"):
    """Run each task through `codex exec` in a fresh empty directory, with the user's config,
    plugins, app connectors and web search off. Shell commands run in Codex's
    sandbox with no network and `deny_read` unreadable. Transcripts stream to
    <transcript_dir>/<task id>.txt."""
    import shutil

    binary = os.environ.get("CODEX_BIN") or shutil.which("codex")
    if not binary:
        sys.exit("codex CLI not found; put it on PATH or set CODEX_BIN")
    filesystem = {":workspace_roots": {".": "write"}, **{p: "deny" for p in deny_read}}
    cmd = [binary, "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
           "--ignore-rules", "-m", model]
    for feature in CODEX_DISABLED_FEATURES + (CODEX_EXEC_FEATURES if tools == "none" else []):
        cmd += ["--disable", feature]
    for key, value in [
        ("model_reasoning_effort", effort),
        ("model_reasoning_summary", "detailed"),  # readable reasoning in transcripts; visibility only
        ("web_search", "disabled"),
        ("approval_policy", "never"),
        ("default_permissions", "golbench"),
        ("permissions.golbench.extends", ":workspace"),
        ("permissions.golbench.network.enabled", False),
        ("permissions.golbench.filesystem", filesystem),
        ("developer_instructions", NO_TOOLS_SYSTEM if tools == "none" else None),
    ]:
        if value is not None:
            cmd += ["-c", f"{key}={toml_inline(value)}"]
    os.makedirs(transcript_dir, exist_ok=True)

    def ask(task: dict, prompt: str):
        env = clean_env()
        texts, usage, failures, commands = [], {}, [], []

        def on_event(event):
            write_codex_transcript(log, event)
            kind, item = event.get("type"), event.get("item") or {}
            if kind == "item.completed" and item.get("type") == "agent_message":
                texts.append(item.get("text", ""))
            elif kind == "item.completed" and item.get("type") == "command_execution":
                commands.append(item)
            elif kind == "turn.completed":
                usage.update(event.get("usage") or {})
            elif kind == "turn.failed":
                failures.append(event)

        t0 = time.time()
        with work_dir() as cwd, open(os.path.join(transcript_dir, f"{task['id']}.txt"), "w") as log:
            timed_out, code, stray = run_streaming(cmd + ["-C", cwd, "-"], cwd, env, prompt, timeout, on_event)
        meta = {"duration_s": round(time.time() - t0), "num_turns": len(commands)}
        if timed_out:
            return "\n\n".join(texts), {**meta, "stop_reason": "timeout"}
        if failures or not usage:
            # usage limits, auth and API errors: recorded as api_error and retried on the next run
            detail = json.dumps(failures[-1]) if failures else stray.strip()
            raise RuntimeError(f"codex exited {code}: {detail[:500]}")
        meta.update(
            stop_reason="end_turn",
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            thinking_tokens=usage.get("reasoning_output_tokens"),
        )
        return "\n\n".join(texts), meta

    return ask


# --- runner -----------------------------------------------------------------

def load_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_by_id(records: list) -> dict:
    return {r["id"]: r for r in records}


def summarize(records: list) -> str:
    n = len(records)
    if not n:
        return "no results"
    solved = sum(r["solved"] for r in records)
    api_errors = sum(1 for r in records if r.get("api_error"))
    no_answer = sum(1 for r in records if r.get("error") and not r.get("api_error"))
    stops = {}
    for r in records:
        s = r.get("stop_reason")
        if s and s != "end_turn":
            stops[s] = stops.get(s, 0) + 1
    out_tokens = sum(r.get("output_tokens") or 0 for r in records)
    lines = [
        f"solved          {solved}/{n} ({solved / n:.1%})",
        f"mean overlap    {sum(r['overlap'] for r in records) / n:.3f}  (Jaccard vs target at step N, best translation)",
        f"bad answers     {no_answer}  (missing/unparseable/oversized)",
        f"api errors      {api_errors}",
        f"odd stops       {stops or '-'}",
        f"output tokens   {out_tokens:,} total, {out_tokens // n:,} mean",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks")
    ap.add_argument("--model", default="claude-opus-5-5",
                    help="Claude model id (API), cli:<model id> (claude -p), or baseline:oracle / baseline:identity")
    ap.add_argument("--effort", default="high", help="low|medium|high|xhigh|max, or 'none' to omit")
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--reveal-size", action="store_true", help="tell the model a solution fits in MxM")
    ap.add_argument("--limit", type=int, help="only run the first N tasks")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tools", choices=["none", "code"], default="none",
                    help="cli:/codex: only. none = reasoning only; code = shell/file tools, sandboxed, no network")
    ap.add_argument("--timeout", type=int, default=3600, help="cli:/codex: only. seconds per task")
    ap.add_argument("--time-budget", type=float, metavar="HOURS",
                    help="tell the model it has HOURS to solve it; the hard timeout is 5 minutes later")
    ap.add_argument("--deny-read", action="append", default=[], help="--tools code only. extra paths the model may not read")
    ap.add_argument("--cpus", help="Linux only. cores for this run, e.g. 0-27; each task gets its own share")
    ap.add_argument("--cores-per-task", type=int, help="with --cpus; default: cores // concurrency")
    ap.add_argument("--out", help="results file (default: results/<tasks>__<model>[__reveal].jsonl)")
    args = ap.parse_args()

    tasks = load_jsonl(args.tasks)[: args.limit]
    if args.out is None:
        stem = os.path.splitext(os.path.basename(args.tasks))[0]
        tag = args.model.replace(":", "-") + (f"__{args.effort}" if not args.model.startswith("baseline:") else "")
        tag += f"__tools-{args.tools}" if args.model.startswith(("cli:", "codex:")) else ""
        tag += f"__budget{args.time_budget:g}h" if args.time_budget else ""
        args.out = os.path.join("results", f"{stem}__{tag}{'__reveal' if args.reveal_size else ''}.jsonl")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    effort = None if args.effort == "none" else args.effort
    if args.cpus:
        global CPU_POOL
        n_cores = len(CorePool(args.cpus, 1).free)
        CPU_POOL = CorePool(args.cpus, args.cores_per_task or max(1, n_cores // args.concurrency))
        if len(CPU_POOL.free) < args.concurrency:
            sys.exit(f"--cpus {args.cpus} has room for {len(CPU_POOL.free)} tasks, fewer than --concurrency")
    timeout = round(args.time_budget * 3600) + 300 if args.time_budget else args.timeout
    deny_read = [p for p in dict.fromkeys(DEFAULT_DENY_READ + args.deny_read) if os.path.exists(p)]
    if args.model.startswith("baseline:"):
        ask = baseline(args.model.split(":", 1)[1])
    elif args.model.startswith("cli:"):
        ask = claude_cli(args.model[4:], effort, args.tools, timeout, deny_read,
                         transcript_dir=os.path.splitext(args.out)[0])
    elif args.model.startswith("codex:"):
        ask = codex_cli(args.model[6:], effort, timeout, deny_read, transcript_dir=os.path.splitext(args.out)[0],
                        tools=args.tools)
    else:
        ask = claude(args.model, effort, args.max_tokens)

    done = latest_by_id(load_jsonl(args.out))
    todo = [t for t in tasks if t["id"] not in done or done[t["id"]].get("api_error")]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, running {len(todo)} -> {args.out}", file=sys.stderr)

    lock = threading.Lock()

    def work(task):
        notes = (BUDGET_NOTE.format(budget=format_budget(args.time_budget)),) if args.time_budget else ()
        prompt = build_prompt(task, args.reveal_size, notes)
        record = {"id": task["id"], "model": args.model, "effort": args.effort, "reveal_size": args.reveal_size,
                  "time_budget_h": args.time_budget}
        if args.model.startswith(("cli:", "codex:")):
            record["tools"] = args.tools
        try:
            response, meta = ask(task, prompt)
            record.update(score(task, response), **meta, response=response)
        except Exception as e:  # recorded and retried on the next run
            record.update(solved=False, overlap=0.0, error=None, api_error=f"{type(e).__name__}: {e}")
        with lock:
            with open(args.out, "a") as f:
                f.write(json.dumps(record) + "\n")
        return record

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for i, fut in enumerate(as_completed([pool.submit(work, t) for t in todo]), 1):
            r = fut.result()
            status = "SOLVED" if r["solved"] else (r.get("api_error") or r.get("error") or f"overlap {r['overlap']:.2f}")
            print(f"[{i}/{len(todo)}] {r['id']}: {status}", file=sys.stderr)

    ids = {t["id"] for t in tasks}
    records = [r for i, r in latest_by_id(load_jsonl(args.out)).items() if i in ids]
    print(summarize(records))


if __name__ == "__main__":
    main()
