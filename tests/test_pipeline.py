import asyncio
from unittest.mock import AsyncMock, Mock

from core.models import AnalysisReport, ConversationState, Message
from orchestrator import pipeline as pipeline_module


def test_run_restores_history_before_appending_current_question(monkeypatch):
    async def scenario():
        restored_messages = [
            Message(role="user", content="Earlier question"),
            Message(role="assistant", content="Earlier answer"),
        ]

        async def restore_history(session_id, state):
            assert state.messages == []
            state.messages = list(restored_messages)

        agent = pipeline_module.ResearchPipeline()
        agent._topic_chain = Mock(ainvoke=AsyncMock(return_value="research topic"))
        agent._synthesis_chain = Mock(ainvoke=AsyncMock(return_value="Current answer"))

        monkeypatch.setattr(pipeline_module, "load_state", restore_history)
        monkeypatch.setattr(
            pipeline_module, "run_fetch_agents", AsyncMock(return_value=[])
        )
        monkeypatch.setattr(
            pipeline_module,
            "run_analysis",
            AsyncMock(return_value=AnalysisReport(0, {}, 0.0, [], [])),
        )
        monkeypatch.setattr(
            pipeline_module, "generate_embeddings", AsyncMock(return_value=[])
        )
        monkeypatch.setattr(
            pipeline_module, "maybe_summarize", AsyncMock(return_value=False)
        )
        monkeypatch.setattr(pipeline_module, "schedule_save_state", Mock())

        state = ConversationState(session_id="resume-me")
        answer = await agent.run("Current question", state)

        assert answer == "Current answer"
        assert [(message.role, message.content) for message in state.messages] == [
            ("user", "Earlier question"),
            ("assistant", "Earlier answer"),
            ("user", "Current question"),
            ("assistant", "Current answer"),
        ]

    asyncio.run(scenario())
