import asyncio
from datetime import datetime

from agents.threaded_memory import memory_agent
from core.models import Article, ConversationState, Message


def test_save_state_replaces_compacted_message_snapshot(tmp_path, monkeypatch):
    async def scenario():
        db_path = str(tmp_path / "memory.db")
        monkeypatch.setattr(memory_agent.config, "db_path", db_path)
        await memory_agent.init_db()

        state = ConversationState(
            session_id="compact-me",
            messages=[
                Message("user", "old question", datetime(2026, 1, 1)),
                Message("assistant", "old answer", datetime(2026, 1, 1)),
                Message("user", "new question", datetime(2026, 1, 2)),
            ],
            summary="Old conversation summary",
            articles=[Article("test", "title", "content", "https://example.com")],
        )
        await memory_agent.save_state(state)

        # Simulate token optimization: old messages are represented by summary.
        state.messages = [Message("user", "recent turn", datetime(2026, 1, 3))]
        state.summary = "Updated compacted summary"
        await memory_agent.save_state(state)

        restored = ConversationState(session_id="compact-me")
        await memory_agent.load_state("compact-me", restored)

        assert restored.summary == "Updated compacted summary"
        assert [(message.role, message.content) for message in restored.messages] == [
            ("user", "recent turn")
        ]
        assert len(restored.articles) == 1

    asyncio.run(scenario())


def test_scheduled_saves_are_flushed_before_shutdown(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr(memory_agent.config, "db_path", str(tmp_path / "flush.db"))
        await memory_agent.init_db()
        state = ConversationState(
            session_id="flush-me",
            messages=[Message("user", "persist before exit")],
        )

        task = memory_agent.schedule_save_state(state)
        assert task in memory_agent._pending_saves
        state.messages.append(Message("assistant", "added after scheduling"))
        await memory_agent.flush_pending_saves()
        assert task.done()
        assert not memory_agent._pending_saves

        restored = ConversationState(session_id="flush-me")
        await memory_agent.load_state("flush-me", restored)
        assert [message.content for message in restored.messages] == [
            "persist before exit"
        ]

    asyncio.run(scenario())
