# Telegram Character Bot

A Telegram bot that plays a character: one-on-one chats, group chats and forum topics, with its own
memory, vision (photos, stickers, GIFs, videos), voice transcription, documents and optional tools.
It talks to any OpenAI-compatible API or natively to Anthropic and Google Gemini. One container per
character; each keeps its own SQLite database.

v2 is a rewrite of the single-file v1 (`bot.py`, still in git history), which depended on the
Shapes.inc API. Shapes.inc no longer exists, so the bot now brings its own character, history and
memory. See [Migrating from v1](#migrating-from-v1).

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Model providers](#model-providers)
- [The character](#the-character)
- [Commands](#commands)
- [How it behaves in groups](#how-it-behaves-in-groups)
- [Memory](#memory)
- [Tools](#tools)
- [Configuration](#configuration)
- [Migrating from v1](#migrating-from-v1)
- [Development](#development)

## Features

- **Providers:** OpenAI-compatible adapter (OpenAI, OpenRouter, Groq, Mistral, xAI, DeepSeek, Together,
  LM Studio, vLLM, llama.cpp, PersonaForge `/v1`, ...) plus native Anthropic (Messages API) and Gemini
  (`google-genai`) adapters behind one interface: system prompt, history, images, tool calling.
- **Character:** plain text/Markdown or SillyTavern-style character cards (JSON or PNG, V1-V3, with
  greeting and example dialogue). `{{char}}` and `{{user}}` are filled in.
- **History and memory:** every conversation is stored in SQLite (text only, never image data); older
  messages are folded into a running summary; the character can remember facts about people.
- **Groups:** answers when mentioned, replied to, (optionally) when its name is written, everywhere after
  `/activate`, or now and then on its own ("free will"). It sees what was said before it was addressed.
  Forum topics can have separate conversations; replies always land in the right topic.
- **Media:** photos, image files, static/animated/video stickers, GIFs, videos and round video messages
  (a few frames each), voice messages and audio (transcribed), text/Markdown/code, Word, OpenDocument
  and PDF files, albums as one message, and the message being replied to.
- **Robust:** per-conversation ordering, per-user and per-chat rate limits, retries with backoff for the
  model and Telegram's flood control, fallback to the General topic when a topic disappears, plain-text
  fallback for formatting errors, owner error reports (throttled), healthcheck, structured logs, token
  never logged.

## Quick start

```bash
cp example.env common.env        # shared: model, owners, defaults
cp example.env nova.env          # per bot: BOT_TOKEN, PERSONA_NAME, overrides (delete the rest)
mkdir nova_data
echo "Nova is a cheerful astronomer who ..." > nova_data/persona.md
sudo chown -R 10001:10001 nova_data   # the container runs as uid 10001
docker compose up -d --build
docker compose logs -f bot-nova
```

`docker-compose.yml` has one service per bot (`env_file: [common.env, <bot>.env]`, volume
`./<bot>_data:/app/data`). Add a service block per character. Env files are git-ignored.

Without Docker (Python 3.12+):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
set -a; . ./common.env; . ./nova.env; set +a
DATABASE_PATH=nova_data/bot_database.db python -m tgbot          # run
python -m tgbot check                                             # validate config, DB and persona
```

## Model providers

`LLM_PROVIDER` picks the adapter or a preset of the OpenAI-compatible adapter:

| `LLM_PROVIDER` | Adapter | Base URL | Default `LLM_MODEL` | Key fallback |
|---|---|---|---|---|
| `openai` | OpenAI-compatible | api.openai.com | `gpt-5.4-mini` | `OPENAI_API_KEY` |
| `anthropic` | native Anthropic SDK | api.anthropic.com | `claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `gemini` | native `google-genai` | Gemini API | `gemini-3.8-flash` | `GEMINI_API_KEY`, `GOOGLE_API_KEY` |
| `openrouter` | OpenAI-compatible | openrouter.ai/api/v1 | required | `OPENROUTER_API_KEY` |
| `groq` | OpenAI-compatible | api.groq.com/openai/v1 | required | `GROQ_API_KEY` |
| `mistral` | OpenAI-compatible | api.mistral.ai/v1 | `mistral-large-latest` | `MISTRAL_API_KEY` |
| `xai` | OpenAI-compatible | api.x.ai/v1 | required | `XAI_API_KEY` |
| `deepseek` | OpenAI-compatible | api.deepseek.com/v1 | `deepseek-chat` | `DEEPSEEK_API_KEY` |
| `together` | OpenAI-compatible | api.together.xyz/v1 | required | `TOGETHER_API_KEY` |
| `lmstudio` | OpenAI-compatible | localhost:1234/v1 | `local-model` | - |
| `custom` | OpenAI-compatible | `LLM_BASE_URL` (required) | required | - |

`LLM_BASE_URL` overrides any preset's URL (proxies, PersonaForge's `/v1`, a self-hosted server).
Notes:

- Anthropic: the SDK uses API version `2026-10-21`, which rejects `temperature`, so `LLM_TEMPERATURE`
  is ignored there.
- Gemini: function calling is done manually and the model's own turn is replayed unchanged inside a
  tool loop, so thought signatures survive.
- `<think>...</think>` blocks that some open models emit are removed.
- Text-only models: set `LLM_VISION=false`; images are then mentioned instead of sent.
- `SUMMARY_MODEL` can point summaries at a cheaper model of the same provider.

## The character

The first match wins:

1. `PERSONA_FILE` - a `.md`/`.txt` file, or a character card `.json`/`.png` (relative paths are looked up
   in the data dir).
2. `<data dir>/persona.md`, `persona.txt`, `persona.json` or `persona.png`.
3. `PERSONA_PROMPT`.

`PERSONA_NAME` sets the name (v1's `SHAPESINC_SHAPE_USERNAME` still works); otherwise the card's name or
the bot's Telegram name is used. `/reloadpersona` reloads the file without a restart. Cards contribute
description, personality, scenario, greeting (used by `/start`), example dialogue, system prompt and
post-history instructions.

The text the bot adds around the character is short and never calls it an AI or a story: where it is
(private chat with whom, which group/topic, who is around), the current time, the running summary,
remembered facts, and for free-will replies a one-line hint to keep it short.

## Commands

| Command | Who | What |
|---|---|---|
| `/start` | everyone | Greeting (the card's first message if there is one) |
| `/help` | everyone | Commands, how to address the bot, active tools |
| `/newchat` (`/reset`) | everyone | Forget the conversation in this chat/topic (memories stay) |
| `/retry` | everyone | Delete the last reply and answer the last message again |
| `/memories` | everyone | What the character remembers about you, with ids |
| `/forget <id>` / `/forget all` | everyone | Delete your memories |
| `/imagine <text>` | everyone | Create a picture (only if `IMAGE_MODEL` is set) |
| `/activate` / `/deactivate` | group admins, owners | Answer every message in this chat/topic, or only when addressed |
| `/stats` | owners | Users, groups, 30-day traffic, top groups, model calls, tokens, models |
| `/ignore <id> <30m\|2h\|1d\|1w> [reason]` | owners | Ignore a user everywhere |
| `/unignore <id>`, `/listignored` | owners | Manage the ignore list |
| `/viewsettings` | owners | All settings (secrets hidden; `*` = changeable at runtime) |
| `/setsetting KEY value` | owners | Change a runtime setting; saved in the DB and applied on every start. `KEY default` removes the override |
| `/persona`, `/reloadpersona` | owners | Show / reload the character |

Owners (`BOT_OWNERS`) see the owner commands in their command menu in a private chat with the bot.

## How it behaves in groups

- It reads every message (text, and short placeholders like `[photo]` for media it was not asked about)
  so it knows what happened before someone talks to it.
- It answers when: the chat/topic was `/activate`d, someone replies to it, someone `@mentions` it, the
  character's name appears (`RESPOND_TO_NAME=true`), or by chance (`GROUP_FREE_WILL_ENABLED`,
  `GROUP_FREE_WILL_PROBABILITY`; such replies see only the last `GROUP_FREE_WILL_CONTEXT_MESSAGES`
  messages and use no tools; they are skipped while it is busy in that conversation).
- Answers quote the message they respond to (`REPLY_QUOTE_IN_GROUPS`).
- Forums: with `SEPARATE_TOPIC_HISTORIES=true` every topic is its own conversation; topic names are
  learned from Telegram's topic events and told to the character.
- When a group is upgraded to a supergroup, history, memories and activations move along.

## Memory

- **History:** every message of a conversation (chat, or chat + topic) is stored as text. Each reply sees
  the last `HISTORY_MAX_MESSAGES` messages within `HISTORY_MAX_CHARS` characters. Media is stored as
  placeholders or transcripts, documents as their first 2000 characters. `HISTORY_RETENTION` caps rows
  per conversation.
- **Summary** (`SUMMARY_ENABLED`): once 20 messages beyond the window have piled up, the oldest are folded
  into short notes kept per conversation and given to the character as "Earlier in this chat".
- **Facts** (`MEMORY_ENABLED`, needs `ENABLE_TOOL_USE`): the character can `remember` short notes about the
  person it talks to, someone else or the whole group, and `forget_memory` wrong ones. Notes about the
  people in the current window are part of every prompt (max 30 per person). Users see and delete theirs
  with `/memories` and `/forget`.

## Tools

Enable with `ENABLE_TOOL_USE=true`; `ACTIVE_TOOLS` limits the set (empty = all available, `none` = none).

| Tool | Notes |
|---|---|
| `calculator` | Safe arithmetic (no `eval`), common math functions, guards against huge results |
| `get_weather` | Open-Meteo (keyless): current, hourly, daily up to 16 days; Open-Meteo geocoding, OpenStreetMap fallback |
| `web_search` | SearXNG (`SEARXNG_URL`, JSON output enabled) or Brave (`BRAVE_SEARCH_API_KEY`); without either, DuckDuckGo (keyless, as in v1), and Wikipedia search when DuckDuckGo asks for a bot check |
| `get_game_deals` | Free game giveaways from GamerPower (keyless) |
| `create_poll_in_chat` | Posts a poll in the current chat/topic |
| `get_chat_info`, `get_user_info` | Groups only |
| `restrict_user_in_chat` | Groups only; mutes for up to 7 days; needs admin rights; never admins or owners |
| `manage_ignored_user` | Ignore someone for up to 24 h (never owners or itself) |
| `remember`, `forget_memory` | Long-term memory, see above |
| `generate_image` | OpenAI-compatible images API (`IMAGE_MODEL`, `IMAGE_BASE_URL`, `IMAGE_API_KEY`) |

While tools run, a short "🛠️ tool…" status message is shown and removed afterwards (`SHOW_TOOL_STATUS`).

## Configuration

Every variable is listed with its default in [`example.env`](example.env). Empty values mean "default".
The most important ones: `BOT_TOKEN`, `PERSONA_NAME` + a persona, `LLM_PROVIDER`, `LLM_API_KEY`,
`LLM_MODEL`, `BOT_OWNERS`. Voice transcription needs `STT_MODEL` (e.g. OpenAI `whisper-1`; uses the
OpenAI key when `STT_BASE_URL` and `STT_API_KEY` are empty), image creation needs `IMAGE_MODEL`.

Runtime settings changed with `/setsetting` are stored in the database (`bot_settings`) and override the
env files on every start, as in v1.

Operations:

- `python -m tgbot healthcheck` is the Docker `HEALTHCHECK`: the bot writes a heartbeat every 30 s.
- `LOG_FORMAT=json` gives one JSON object per line; `LOG_LEVEL` sets the level. The bot token is redacted
  and HTTP client request logs (which contain it) are silenced.
- The image runs as an unprivileged user (uid 10001) with memory limits from the compose file.

## Migrating from v1

The old version (one file, Shapes Inc API) is kept as the git tag `v1` for reference: `git checkout v1`.

1. **Data directories are reused as they are.** On first start the database is migrated in place
   (versioned with `PRAGMA user_version`): settings, ignore list, activations and statistics are kept;
   the readable text of the stored v1 histories (last 50 messages per conversation, without the base64
   images that made some databases huge) is imported as conversation history; the old table is kept as
   `legacy_conversation_histories` and the Shapes login tokens (`user_tokens`) are deleted. Back up the
   `*_data` folders first anyway.
2. **Permissions:** v1 ran as root, so `*_data` and the databases belong to root. v2 runs as uid 10001:
   `sudo chown -R 10001:10001 ./*_data`.
3. **Env files:** keep `BOT_TOKEN`, `SHAPESINC_SHAPE_USERNAME` (or rename to `PERSONA_NAME`) and all
   behaviour settings. Add to `common.env`: `LLM_PROVIDER`, `LLM_API_KEY`, optionally `LLM_MODEL`.
   Add a character per bot (`<bot>_data/persona.md`, a card, or `PERSONA_PROMPT`) - Shapes kept the
   character on its side, so this has to be written down once.
4. **Reclaim space** (optional, after checking the imported history): `docker compose run --rm <service>
   python -m tgbot drop-legacy` drops the old table and runs `VACUUM`.
5. **Compose:** the new `docker-compose.yml` no longer needs the `DATABASE_PATH` environment entry (the
   image sets it); otherwise services keep the same shape.

| v1 | v2 |
|---|---|
| `SHAPESINC_API_KEY`, `SHAPESINC_APP_ID`, `SHAPES_API_BASE_URL`, `SHAPES_AUTH_BASE_URL` | removed: `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` |
| `SHAPESINC_SHAPE_USERNAME` | `PERSONA_NAME` (old name still read) |
| - | `PERSONA_PROMPT`, `PERSONA_FILE`: the character (see above) |
| `PERCHANCE_USER_KEY` / `generate_anime_image` | removed (Perchance blocks server clients): `IMAGE_*` / `generate_image` (the old tool name in `ACTIVE_TOOLS` is mapped) |
| `BING_AUTH_COOKIE`, `/imagine`, `/setbingcookie` | Bing Image Creator is dead; `/imagine` now uses `IMAGE_MODEL` |
| `/auth_shapes`, `/cancel`, `/setperchancekey` | removed |
| `ACTIVE_TOOLS=` (empty = no tools) | empty = default (all); use `ACTIVE_TOOLS=none` or `ENABLE_TOOL_USE=false` |
| `web_search` via DuckDuckGo HTML | Kept as the keyless default, requested as v1 did; when DuckDuckGo answers with its bot check, Wikipedia answers instead. SearXNG / Brave take precedence when configured |
| `GROUP_FREE_WILL_CONTEXT_MESSAGES` | same meaning (messages a free-will reply sees) |
| `IGNORE_OLD_MESSAGES_ON_STARTUP` | same; also drops Telegram's pending queue at start |
| - | new: `RESPOND_TO_NAME`, `REPLY_QUOTE_IN_GROUPS`, `SHOW_TOOL_STATUS`, `HISTORY_*`, `SUMMARY_*`, `MEMORY_ENABLED`, `RATE_LIMIT_*`, `STT_*`, `IMAGE_*`, `SEARXNG_URL`, `BRAVE_SEARCH_API_KEY`, `TIMEZONE`, `MAX_*`, `LOG_*` |

Behaviour changes worth knowing: errors are no longer posted into chats (users get a short message,
owners a throttled DM with the traceback); the bot quotes the message it answers in groups; it sees
group messages it was not addressed in; video notes, PDFs, audio files, polls, locations and dice are
understood; voice needs `STT_MODEL`.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

Layout:

```
tgbot/
  __main__.py        entry point (run, check, healthcheck, drop-legacy)
  app.py             wiring and startup/shutdown
  config.py          settings (env + runtime overrides)
  persona.py         character loading (text, cards)
  services.py        long-lived objects, owner error reports, lock pool
  moderation.py      ignore list, allow-lists, rate limiter, durations
  providers/         base types + openai_compat, anthropic_native, gemini_native, factory (presets)
  conversation/      turn model, placement/trigger/prompt helpers, engine (tool loop), service, summary
  media/             frame extraction (Pillow, PyAV, rlottie), documents, transcription, Telegram media reader
  storage/           aiosqlite database and versioned migrations
  telegram/          handlers/commands, Update -> turn adapter, album collector, Telegram I/O
  tools/             registry and the tools
tests/               pytest, no network: fake Telegram, fake providers/SDK clients, mocked HTTP, temp DBs
```

The bot uses python-telegram-bot (v22): it was already the base of v1, covers the whole Bot API with
typed objects, and its `CommandHandler`, filters and polling lifecycle fit a single-process bot well.
