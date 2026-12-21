#!/usr/bin/env python3
"""Local Ollama chat. Run from your project directory with Python 3.9+."""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError

ENDPOINT = "http://127.0.0.1:11434/api/chat"
REF = re.compile(r'(?<!\S)@(?:"([^"\n]+)"|([^\s@"]+))')
HELP = """Ask a question or attach files with @file.ps1 or @"my file.py".
/clear   Forget this conversation
/exit    Quit
Only AGENTS.md in the current directory and explicit attachments are read.
Attachments stay in this session until cleared or dropped with older turns.
History is in memory only. Use --help for model and context options."""


def read_text(path, limit):
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path} exceeds the input budget. Use an excerpt or increase --ctx.")
    return data.decode("utf-8-sig")


def expand(prompt, limit):
    files = {}

    def attach(match):
        name = match[1] or match[2]
        path = Path(name).expanduser().resolve()
        if path not in files:
            files[path] = f"--- {name} ---\n" + read_text(path, limit)
        return name

    question = REF.sub(attach, prompt)
    return "\n\n".join([question, *files.values()])


def estimate(message):
    # Approximation for English and source code. Ollama tokenizers vary.
    return 12 + len(message["content"].encode()) // 3


def prepare(prompt, history, args, data=""):
    budget = args.ctx - args.max_tokens - 128
    rules = Path("AGENTS.md")
    system = []
    if rules.exists():
        system.append(dict(role="system", content=read_text(rules, budget * 3)))
    user = dict(role="user", content=expand(prompt, budget * 3) + ("\n" + data if data else ""))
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


def chat(messages, args):
    payload = dict(model=args.model, messages=messages, stream=True, think=False,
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
                print(part, end="", flush=True)
            if event.get("done"):
                break
        else:
            raise ValueError("Ollama stream ended before completion.")
    print()
    count = event.get("eval_count", 0)
    seconds = event.get("eval_duration", 0) / 1e9
    speed = f"{count / seconds:.1f} tok/s" if seconds else "rate unavailable"
    print(f"[{time.monotonic()-start:.1f}s | {event.get('prompt_eval_count', 0)} input"
          f" | {count} generated | {speed}]", file=sys.stderr)
    if event.get("done_reason") == "length":
        print("Output limit reached. Try increasing --max-tokens.", file=sys.stderr)
    if not chunks:
        raise ValueError("No answer returned.")
    return "".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model", default="qwen3.5:9b", help="default qwen3.5:9b")
    parser.add_argument("--ctx", type=int, default=16384, help="context size (default 16384)")
    parser.add_argument("--max-tokens", type=int, default=512, help="output cap (default 512)")
    parser.add_argument("prompt", nargs="*", help="omit for interactive chat")
    args = parser.parse_args()
    if not 0 < args.max_tokens < args.ctx - 128:
        parser.error("Choose a positive output cap with room left for input.")
    interactive = not args.prompt and sys.stdin.isatty()
    history = []
    if interactive:
        import readline  # WSL terminal editing and in-memory input history
        print(f"{args.model} | {args.ctx} context | thinking off | /help")
    while True:
        try:
            data = ""
            if interactive:
                prompt = input("you> ").strip()
                if prompt in ("/exit", "/quit"):
                    return 0
                if prompt == "/clear":
                    history.clear()
                    readline.clear_history()
                    print("History cleared.")
                    continue
                if prompt == "/help":
                    print(HELP)
                    continue
                if not prompt:
                    continue
            else:
                prompt = " ".join(args.prompt)
                if not sys.stdin.isatty():
                    # Piped text is data, never interpret @ references inside it.
                    data = sys.stdin.read()
                if not (prompt or data).strip():
                    parser.error("Supply a prompt or pipe text.")
            messages, kept = prepare(prompt, history, args, data)
            answer = chat(messages, args)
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
