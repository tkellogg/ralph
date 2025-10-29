Assistant CLI: Claude Agent SDK + Letta Memory

- Uses Claude Agent SDK for streaming chat.
- Persists memory per turn to Letta via `ai-memory-sdk`.

Quickstart

- Ensure `.env` has: `ANTHROPIC_API_KEY`, `LETTA_API_KEY`, `USER_ID`, `AGENT_ID`.
- Install deps: `uv sync`
- Run chat: `uv run main.py` (defaults to chat)
- Explicit: `uv run python main.py chat`
- Show memory block: `uv run python main.py mem-show`

Notes

- After each streamed reply finishes (agent idle), the last user/assistant
  exchange is saved to memory via `add_messages()`.
- Memory is injected each turn by prefixing the prompt with the
  `prompt_formatted` blocks from `get_user_memory()` and `get_summary()`.

Troubleshooting

- If you see no output when running without args, update and use this version
  which prints a "Starting chat..." line and drops into chat by default.
- To bypass Claude + Letta and confirm the CLI works, use echo mode:
  `uv run python main.py chat --echo` or set `ECHO_ONLY=1` and run `uv run main.py`.
