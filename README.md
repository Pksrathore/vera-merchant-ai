# Vera Bot - magicpin AI Challenge

FastAPI implementation of the Vera merchant assistant challenge contract.

## Run

```bash
pip install -r requirements.txt
python3 -m uvicorn bot:app --host 0.0.0.0 --port 8080
```

## LLM Configuration

Default mode is deterministic fallback, so the bot works without external API keys.

Optional live providers:

```bash
export LLM_PROVIDER=anthropic   # fallback, anthropic/claude, gemini, openai, deepseek, groq, openrouter, ollama
export LLM_API_KEY=...
export LLM_MODEL=...
```

Provider-specific keys are also supported: `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`.

Metadata can be set with `TEAM_NAME`, `TEAM_MEMBERS`, and `CONTACT_EMAIL`.

## Files

- `bot.py` - five required endpoints and in-memory state.
- `composer.py` - multi-provider composer plus deterministic fallback.
- `conversation_handlers.py` - auto-reply detection, intent handoff, and reply handling.
- `submission.jsonl` - 30 generated canonical compositions.
- `judge_simulator.py` - local simulator/scorer from the challenge, with import-order fix.
