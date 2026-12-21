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
