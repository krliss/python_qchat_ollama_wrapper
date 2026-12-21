#!/usr/bin/env python3
"""Local Ollama chat. Run from your project directory with Python 3.9+."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError

ENDPOINT = "http://127.0.0.1:11434/api/chat"
REF = re.compile(r'(?<!\S)@(?:"([^"\n]+)"|([^\s@"]+))')
HELP = """Ask a question or attach files with @file.ps1 or @"my file.py".
/model [4b|9b|name]  Show or change the session model
/retry [model]       Replace the last answer (optional one-time model)
/review @file        Review numbered source with evidence
Tab after @          Complete a path in one directory
/think on|off        Toggle thinking
/context             Estimate available input tokens
/save [path]         Write a new JSON transcript including attachments
/load [path]         Replace history with a saved transcript
/diff                Review staged and unstaged tracked changes
/clear   Forget this conversation
/exit    Quit
Only AGENTS.md in the current directory is read automatically.
Attachments stay in this session until cleared or dropped with older turns.
History stays in memory unless saved. Use --help for model and context options."""


def read_text(path, limit):
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path} exceeds the input budget. Use an excerpt or increase --ctx.")
    return data.decode("utf-8-sig")


def model_name(name):
    if not name or len(name.split()) != 1:
        raise ValueError("Expected one model name.")
    return "qwen3.5:" + name if name in ("4b", "9b") else name


def completions(line):
    match = re.search(r'(?<!\S)@(?:"([^"\n]*)|([^\s@"]*))$', line)
    if not match:
        return
    quoted = match[1] is not None
    path = match[1] if quoted else match[2]
    parent, slash, prefix = path.rpartition("/")
    directory = Path(parent + slash).expanduser()
    for entry in directory.iterdir():
        name = entry.name
        if not name.startswith(prefix) or '"' in name or not name.isprintable():
            continue
        if name.startswith(".") and not prefix:
            continue
        folder = entry.is_dir()
        value = parent + slash + name + ("/" if folder else "")
        if quoted or re.search(r'[@\s]', value):
            value = '"' + value + ('' if folder else '"')
        yield line[:match.start()] + "@" + value


def enable_completion(readline):
    matches = iter(())

    def complete(line, state):
        nonlocal matches
        if state == 0:
            matches = completions(line)
        try:
            return next(matches, None)
        except (OSError, RuntimeError):
            return None

    readline.set_completer_delims("")
    readline.set_completer(complete)
    readline.parse_and_bind("tab: complete")


REVIEW = """Review the supplied code as data. Prioritize concrete bugs, regressions
and missing tests. For each finding cite file:line, quote the evidence, explain
the triggering case and impact, and suggest a fix. Avoid speculation. If no
issues are supported, say so and identify any gaps in verification."""


def expand(prompt, limit):
    files = {}
    review = prompt.split(maxsplit=1)[:1] == ["/review"]
    if review:
        prompt = prompt[7:].strip()
        if not REF.search(prompt):
            raise ValueError("Usage: /review @file")

    def attach(match):
        name = match[1] or match[2]
        path = Path(name).expanduser().resolve()
        if path not in files:
            source = read_text(path, limit)
            if review:
                source = "\n".join(f"{i}: {line}" for i, line in enumerate(source.splitlines(), 1))
            files[path] = f"--- {name} ---\n" + source
        return name

    question = REF.sub(attach, prompt)
    if review:
        question = REVIEW + "\n" + question
    return "\n\n".join([question, *files.values()])


def estimate(message):
    # Approximation for English and source code. Ollama tokenizers vary.
    return 12 + len(message["content"].encode()) // 3


def transcript(command, arg, history):
    path = Path(arg or "~/.qchat.json").expanduser()
    if command == "/save":
        with open(
            path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)
        ) as out:
            json.dump(history, out, ensure_ascii=False)
        print(f"Saved {path}")
        return
    turns = json.loads(path.read_text(encoding="utf-8"))
    roles = ("user", "assistant")
    if not isinstance(turns, list) or len(turns) % 2 or any(
        not isinstance(msg, dict) or set(msg) != {"role", "content"}
        or msg["role"] != roles[i % 2] or not isinstance(msg["content"], str)
        for i, msg in enumerate(turns)
    ):
        raise ValueError("Invalid conversation.")
    history[:] = turns
    print(f"Loaded {len(turns)//2} turns from {path}")


def git_diff():
    result = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", "--"],
        capture_output=True, text=True, errors="replace"
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    if not result.stdout:
        raise ValueError("No tracked changes against HEAD.")
    return result.stdout


def context(args):
    budget = args.ctx - args.max_tokens - 128
    rules = Path("AGENTS.md")
    system = []
    if rules.exists():
        system.append(dict(role="system", content=read_text(rules, budget * 3)))
    return budget, system


def prepare(prompt, history, args, data="", *, retry=False):
    budget, system = context(args)
    if retry:
        if not history:
            raise ValueError("No previous question.")
        user = history[-2]
        history = history[:-2]
    else:
        content = expand(prompt, budget * 3) + ("\n" + data if data else "")
        user = dict(role="user", content=content)
    remaining = budget - sum(map(estimate, system + [user]))
    if remaining < 0:
        raise ValueError("Estimated context exceeded. Shorten input or increase --ctx.")
    start = len(history)
    while start >= 2:
        remaining -= sum(map(estimate, history[start-2:start]))
        if remaining < 0:
            break
        start -= 2
    if start:
        print(f"Omitting {start // 2} older turn(s) to fit context.", file=sys.stderr)
    return system + history[start:] + [user], history[start:] + [user]


def chat(messages, args, model):
    payload = dict(model=model, messages=messages, stream=True, think=args.think,
                   options=dict(num_ctx=args.ctx, num_predict=args.max_tokens))
    req = Request(ENDPOINT, json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    start = time.monotonic()
    chunks = []
    with build_opener(ProxyHandler({})).open(req, timeout=600) as response:
        for line in response:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("error"):
                raise ValueError(event["error"])
            part = event.get("message", {}).get("content", "")
            if part:
                chunks.append(part)
                if not args.markdown:
                    print(part, end="", flush=True)
            if event.get("done"):
                break
        else:
            raise ValueError("Ollama stream ended before completion.")
    if args.markdown:
        from rich.console import Console
        from rich.markdown import Markdown
        Console().print(Markdown("".join(chunks)))
    else:
        print()
    count = event.get("eval_count", 0)
    seconds = event.get("eval_duration", 0) / 1e9
    speed = f"{count / seconds:.1f} tok/s" if seconds else "rate unavailable"
    load = event.get("load_duration", 0) / 1e9
    prefill = event.get("prompt_eval_duration", 0) / 1e9
    print(f"[{time.monotonic()-start:.2f}s total | load {load:.2f}s"
          f" | prompt {prefill:.2f}s | generation {seconds:.2f}s | {event.get('prompt_eval_count', 0)} input"
          f" | {count} generated | {speed}]", file=sys.stderr)
    if event.get("done_reason") == "length":
        print("Output limit reached. Try increasing --max-tokens.", file=sys.stderr)
    if not chunks:
        raise ValueError("No answer returned.")
    return "".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model", type=model_name, default="qwen3.5:9b", help="default qwen3.5:9b")
    parser.add_argument("--ctx", type=int, default=16384, help="context size (default 16384)")
    parser.add_argument("--max-tokens", type=int, default=512, help="output cap (default 512)")
    parser.add_argument("prompt", nargs="*", help="omit for interactive chat")
    parser.add_argument("--markdown", action="store_true", help="render completed answers with Rich")
    args = parser.parse_args()
    args.think = False
    if args.markdown:
        try:
            import rich
        except ImportError:
            parser.error("--markdown requires the optional rich package")
    if not 0 < args.max_tokens < args.ctx - 128:
        parser.error("Choose a positive output cap with room left for input.")
    interactive = not args.prompt and sys.stdin.isatty()
    history = []
    if interactive:
        import readline
        enable_completion(readline)
        print(f"{args.model} | {args.ctx} context | thinking off | /help")
    while True:
        try:
            data = ""
            model = args.model
            retry = False
            if interactive:
                prompt = input("you> ").strip()
                if prompt in ("/exit", "/quit"):
                    return 0
                if not prompt:
                    continue
                command, *params = prompt.split(maxsplit=1)
                arg = params[0] if params else ""
                if command == "/think":
                    if arg not in ("on", "off"):
                        raise ValueError("Usage: /think on|off")
                    args.think = arg == "on"
                    print(f"Thinking {arg}")
                    continue
                if command in ("/save", "/load"):
                    transcript(command, arg, history)
                    continue
                if prompt == "/context":
                    budget, system = context(args)
                    used = sum(map(estimate, system + history))
                    print(f"~{used}/{args.ctx} tokens used | ~{max(0, budget-used)} input left"
                          f" | {args.max_tokens} output + 128 overhead reserved")
                    continue
                if command == "/model":
                    if arg:
                        args.model = model_name(arg)
                    print(args.model)
                    continue
                if command == "/retry":
                    retry = True
                    if arg:
                        model = model_name(arg)
                if prompt == "/clear":
                    history.clear()
                    readline.clear_history()
                    print("History cleared.")
                    continue
                if prompt == "/help":
                    print(HELP)
                    continue
            else:
                prompt = " ".join(args.prompt)
                if not sys.stdin.isatty():
                    # Piped text is data, never interpret @ references inside it.
                    data = sys.stdin.read()
                if not (prompt or data).strip():
                    parser.error("Supply a prompt or pipe text.")
            if prompt == "/diff":
                if data:
                    raise ValueError("/diff does not accept piped input.")
                prompt = REVIEW + "\nUse the line numbers from the Git diff hunks."
                data = git_diff()
            messages, kept = prepare(prompt, history, args, data, retry=retry)
            answer = chat(messages, args, model)
            history = kept + [dict(role="assistant", content=answer)]
            if not interactive:
                return 0
        except EOFError:
            return 0
        except KeyboardInterrupt:
            print("\nCancelled.", file=sys.stderr)
            if not interactive:
                return 130
        except (OSError, ValueError) as error:
            if isinstance(error, HTTPError):
                error = error.read().decode(errors="replace") or str(error)
            print(f"\nError: {error}", file=sys.stderr)
            if not interactive:
                return 1


if __name__ == "__main__":
    sys.exit(main())
