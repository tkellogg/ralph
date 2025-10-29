from __future__ import annotations
import asyncio
import os
from typing import Optional, List, Dict

import typer
from dotenv import load_dotenv
import anyio
from ai_memory_sdk import Memory  # type: ignore


app = typer.Typer(
    pretty_exceptions_enable=False,
    help="CLI agent using Claude Agent SDK + Letta persistent memory",
)



# ----- Env helpers -----
def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise typer.BadParameter(f"Missing required env var: {name}")
    return value


# ----- Memory helpers -----
def get_memory_client():
    # Local import to avoid import-time crashes if SDK isn't available
    api_key = require_env("LETTA_API_KEY")
    return Memory(api_key=api_key)


def ensure_user_initialized(memory: Memory, user_id: str) -> None:
    try:
        # No-op if exists; creates otherwise
        memory.initialize_user_memory(user_id=user_id, reset=False)
    except Exception:
        # If server doesn't support initialize without reset flag, ignore
        pass


def fetch_memory_prompt(memory, user_id: str) -> str:
    """Return a prompt-formatted memory block for the user, if available."""
    block_parts: List[str] = []
    try:
        m = memory.get_user_memory(user_id=user_id, prompt_formatted=True)
        if m:
            block_parts.append(m)
    except Exception:
        pass
    try:
        s = memory.get_summary(user_id=user_id, prompt_formatted=True)
        if s:
            block_parts.append(s)
    except Exception:
        pass
    return "\n\n".join(p for p in block_parts if p and p.strip())


def to_openai_messages(user_text: str, assistant_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]


def _echo_chat_loop() -> None:
    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nBye.")
            return
        if not text.strip():
            continue
        if text.strip().lower() in {"exit", "quit", ":q", ":qa"}:
            typer.echo("Bye.")
            return
        print("Assistant: ", text)


async def _interactive_chat(
    user_id: str,
    model: Optional[str],
    show_memory_header: bool,
    idle_memory_save: bool,
) -> None:
    # Local import to avoid module-level crashes
    try:
        from claude_agent_sdk import ClaudeSDKClient, AssistantMessage, TextBlock  # type: ignore
    except Exception as e:
        typer.echo("Claude Agent SDK unavailable; running in echo mode.")
        _echo_chat_loop()
        return
    require_env("ANTHROPIC_API_KEY")
    memory = get_memory_client()
    ensure_user_initialized(memory, user_id)

    # Start a single client session for the conversation
    # We keep system prompt empty and inject memory per-turn by prefixing the prompt
    try:
        async with ClaudeSDKClient() as client:
            typer.echo("Type 'exit' or Ctrl+C to quit.\n", err=True)

            while True:
                try:
                    loop = asyncio.get_running_loop()
                    user_text = await loop.run_in_executor(None, input, "You: ")
                except (EOFError, KeyboardInterrupt):
                    typer.echo("\nBye.")
                    return

                if not user_text.strip():
                    continue
                if user_text.strip().lower() in {"exit", "quit", ":q", ":qa"}:
                    typer.echo("Bye.")
                    return

                # Compose memory + user message for this turn
                mem_block = fetch_memory_prompt(memory, user_id)
                if show_memory_header and mem_block:
                    typer.echo("\n[using memory]", err=True)
                composed = f"{mem_block}\n\n{user_text}" if mem_block else user_text

                # Ask Claude and stream the response
                await client.query(composed)

                assistant_text_chunks: List[str] = []
                # Stream until idle: when receive_response() completes
                async for message in client.receive_response():
                    if isinstance(message, AssistantMessage):
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                text = block.text or ""
                                assistant_text_chunks.append(text)
                                print(text, end="", flush=True)
                print()  # newline after streaming completes

                # Agent considered idle now; persist this exchange to memory
                if idle_memory_save:
                    try:
                        msgs = to_openai_messages(user_text, "".join(assistant_text_chunks))
                        # Offload to worker thread via anyio; safe in any running loop
                        await anyio.to_thread.run_sync(
                            lambda: memory.add_messages(user_id=user_id, messages=msgs)
                        )
                    except Exception as e:
                        typer.echo(f"[memory] add_messages failed: {e}", err=True)
    except Exception as e:
        typer.echo(
            "Claude Agent SDK failed to connect (falling back to echo).\n"
            f"Reason: {e}",
            err=True,
        )
        _echo_chat_loop()
        return


@app.command()
def chat(
    user_id: str = typer.Option(
        os.getenv("USER_ID", ""),
        help="User ID for memory association (defaults to $USER_ID)",
    ),
    model: Optional[str] = typer.Option(
        None,
        help="Claude model to use (optional; uses SDK default)",
    ),
    no_memory_header: bool = typer.Option(
        False,
        help="Hide '[using memory]' header when memory context is included",
    ),
    no_idle_save: bool = typer.Option(
        False,
        help="Do not save each turn to memory on idle",
    ),
    echo: bool = typer.Option(
        False,
        help="Echo mode (skip Claude + memory)",
    ),
):
    """Interactive chat with streaming + per-turn memory saves."""
    load_dotenv(override=False)
    if not user_id:
        user_id = require_env("USER_ID")

    # Note: model is currently unused because the Claude Agent SDK manages model selection.
    # If future SDK exposes per-query model selection, we will wire it here.
    typer.echo("Starting chat... (Ctrl+C to exit)")
    if echo or os.getenv("ECHO_ONLY"):
        # Minimal echo loop that doesn't import Claude or Letta
        _echo_chat_loop()
        return
    try:
        asyncio.run(
            _interactive_chat(
                user_id=user_id,
                model=model,
                show_memory_header=not no_memory_header,
                idle_memory_save=not no_idle_save,
            )
        )
    except KeyboardInterrupt:
        typer.echo("\nBye.")

@app.callback(invoke_without_command=True)
def _default(ctx: typer.Context):
    """If no subcommand is provided, drop into chat."""
    if ctx.invoked_subcommand is None:
        load_dotenv(override=False)
        user_id = os.getenv("USER_ID") or require_env("USER_ID")
        typer.echo("Starting chat... (Ctrl+C to exit)")
        if os.getenv("ECHO_ONLY"):
            _echo_chat_loop()
            return
        try:
            asyncio.run(
                _interactive_chat(
                    user_id=user_id,
                    model=None,
                    show_memory_header=True,
                    idle_memory_save=True,
                )
            )
        except KeyboardInterrupt:
            typer.echo("\nBye.")


if __name__ == "__main__":
    app()
