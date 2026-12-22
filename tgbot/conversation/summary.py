"""Rolling conversation summary: old messages are folded into short notes so long chats stay cheap."""

from __future__ import annotations

import logging

from ..config import Settings
from ..providers.base import ChatRequest, Message, Provider, ProviderError
from ..storage.db import Database

log = logging.getLogger(__name__)

SUMMARY_BATCH = 20  # summarise once this many messages beyond the window have piled up
MAX_TRANSCRIPT_CHARS = 30000

SUMMARY_SYSTEM = (
    "You keep brief notes about a chat for {name}. Merge the earlier notes with the new messages into updated "
    "notes: who is who, facts about people, plans, promises, running jokes, open topics and the mood between "
    "{name} and the others. Write from {name}'s point of view in plain sentences, at most 250 words. Only "
    "the notes, nothing else."
)


def transcript(rows: list, persona_name: str) -> str:
    lines = []
    for row in rows:
        speaker = persona_name if row.role == "assistant" else (row.author or "Someone")
        lines.append(f"{speaker}: {row.content}")
    text = "\n".join(lines)
    return text[-MAX_TRANSCRIPT_CHARS:]


async def maybe_summarise(
    db: Database,
    provider: Provider,
    settings: Settings,
    persona_name: str,
    chat_id: int,
    thread_id: int,
) -> bool:
    existing = await db.get_summary(chat_id, thread_id)
    old_notes, after_id = existing if existing else ("", 0)
    keep = settings.history_max_messages
    pending = await db.count_messages(chat_id, thread_id, after_id)
    if pending <= keep + SUMMARY_BATCH:
        return False
    rows = await db.recent_messages(chat_id, thread_id, limit=pending, after_id=after_id)
    to_fold = rows[:-keep]
    if not to_fold:
        return False
    prompt = f"Earlier notes:\n{old_notes or '(none)'}\n\nNew messages:\n{transcript(to_fold, persona_name)}"
    try:
        response = await provider.chat(
            ChatRequest(
                system=SUMMARY_SYSTEM.format(name=persona_name),
                messages=[Message.user(prompt)],
                max_tokens=700,
                model=settings.summary_model,
            )
        )
    except ProviderError as exc:
        log.warning("summary failed: %s", exc)
        return False
    notes = response.text.strip()
    if not notes:
        return False
    await db.set_summary(chat_id, thread_id, notes, to_fold[-1].id)
    await db.prune_conversation(chat_id, thread_id, settings.history_retention)
    log.info("conversation summarised", extra={"chat_id": chat_id, "thread_id": thread_id, "folded": len(to_fold)})
    return True
