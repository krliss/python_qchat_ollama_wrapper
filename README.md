# qchat

Chat with a local Ollama model from the terminal. The default model is `qwen3.5:9b`.

With Ollama running, start a session from the project directory using Python 3.9 or later.

```bash
python3 qchat.py
```

To use another installed model for this session, pass `--model` (or `-m`).

```bash
python3 qchat.py --model llama3.2:3b
```

At the `you>` prompt, use `@` to attach a file by its exact name, including the extension.

```text
explain @qchat.py
```

If the current directory contains `AGENTS.md`, qchat rereads it before each request and sends its contents as system instructions.

Type `/help` for commands or `/exit` to quit.

## Interactive commands

| Command | Effect |
| --- | --- |
| `/model 4b`, `/model 9b` | Switch between installed Qwen 3.5 models while keeping history. Full model names also work. Use `/model` to check the selection. |
| `/retry 9b` | Reuse the last question and attachment snapshots, replacing the answer on success. The override lasts one request. Plain `/retry` uses the session model. |
| `/review @qchat.py` | Number source lines and ask for evidence, file and line references, impact and fixes. |
| `/diff` | Review the combined tracked changes against HEAD, including staged edits. Excludes untracked files. |
| `/think on`, `/think off` | Toggle reasoning on supported models. Increase `--max-tokens` if thinking consumes the output budget. |
| `/context` | Estimate tokens used and input space left after reserving output and overhead. Older turns drop when necessary. |
| `/save [path]`, `/load [path]` | Save to a new file or replace history from one. Default is `~/.qchat.json`. Model and thinking settings stay unchanged. |
| `/clear` | Clear conversation and terminal input history for this session. |

Press Tab after `@src/ma` to complete a path. Completion lists only the specified directory on demand. Quote paths containing spaces as `@"my file.py"`.

Saved JSON includes attached text and diffs in plaintext. Keep it private.
No repository scan runs automatically. Both `/review` and `/diff` also work as command-line prompts.

Answers stream by default. For formatted code and Markdown, install the optional
`rich` package and run `python3 qchat.py --markdown`. This buffers each answer
until complete. Timing on stderr reports total, model load, prompt processing
and generation times.

Run tests with `python3 -m unittest`.
