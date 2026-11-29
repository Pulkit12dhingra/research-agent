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
        agent._claim_review_chain = Mock(
            ainvoke=AsyncMock(return_value='{"claims":[]}')
        )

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

        assert answer.startswith("Current answer")
        assert "## Sources" in answer
        assert "Evidence reference check" in answer
        assert [(message.role, message.content) for message in state.messages[:3]] == [
            ("user", "Earlier question"),
            ("assistant", "Earlier answer"),
            ("user", "Current question"),
        ]
        assert state.messages[-1].role == "assistant"
        assert state.messages[-1].content.startswith("Current answer")

    asyncio.run(scenario())


def test_research_pipeline_fans_out_topics_and_deduplicates_results(monkeypatch):
    async def scenario():
        from core.models import Article

        agent = pipeline_module.ResearchPipeline()
        agent._topic_chain = Mock(
            ainvoke=AsyncMock(return_value="first topic, second topic, first topic")
        )
        agent._synthesis_chain = Mock(
            ainvoke=AsyncMock(
                return_value="A grounded research statement with supporting evidence [S1]."
            )
        )
        agent._claim_review_chain = Mock(
            ainvoke=AsyncMock(
                return_value=(
                    '{"claims":[{"claim":"A grounded research statement",'
                    '"status":"supported","source_ids":["S1"],'
                    '"evidence_quote":"text",'
                    '"rationale":"The source directly supports this statement."}]}'
                )
            )
        )
        monkeypatch.setattr(pipeline_module.config, "max_research_topics", 3)
        monkeypatch.setattr(pipeline_module, "load_state", AsyncMock())

        first = Article("Wikipedia", "Original", "text", "https://example.com/a", 0.7)
        stronger_duplicate = Article(
            "Wikipedia Search", "Better", "text", "https://example.com/a/", 0.9
        )
        second = Article("HackerNews", "Second", "text", "https://example.com/b", 0.8)

        async def fetch(topic):
            if topic == "first topic":
                return [first]
            if topic == "second topic":
                return [stronger_duplicate, second]
            raise AssertionError(f"Unexpected research topic: {topic}")

        fetch_mock = AsyncMock(side_effect=fetch)
        monkeypatch.setattr(pipeline_module, "run_fetch_agents", fetch_mock)
        monkeypatch.setattr(
            pipeline_module,
            "run_analysis",
            AsyncMock(return_value=AnalysisReport(2, {}, 0.8, [], [])),
        )

        async def fake_embeddings(texts):
            return [[1.0] * 32 for _ in texts]

        monkeypatch.setattr(
            pipeline_module,
            "generate_embeddings",
            AsyncMock(side_effect=fake_embeddings),
        )
        monkeypatch.setattr(
            pipeline_module, "maybe_summarize", AsyncMock(return_value=False)
        )
        monkeypatch.setattr(pipeline_module, "schedule_save_state", Mock())

        state = ConversationState(session_id="multi-topic")
        answer = await agent.run("Explain the subject", state)

        assert answer.startswith("A grounded research statement")
        assert "[S1] Better (Wikipedia Search)" in answer
        assert "1 valid source ID(s)" in answer
        assert "Claim-to-source review (LLM-assisted)" in answer
        assert "**SUPPORTED**" in answer
        assert "0 substantive sentence(s) without citations" in answer
        assert [call.args[0] for call in fetch_mock.await_args_list] == [
            "first topic",
            "second topic",
        ]
        assert len(state.articles) == 2
        assert state.articles[0].title == "Better"
        assert len(state.embeddings) == 2

    asyncio.run(scenario())


def test_deduplicate_articles_keeps_highest_relevance_for_url():
    from core.models import Article

    lower = Article("Wikipedia", "Lower", "text", "https://example.com/a", 0.6)
    higher = Article(
        "Wikipedia Search", "Higher", "text", "https://example.com/a/", 0.9
    )

    result = pipeline_module._deduplicate_articles([lower, higher])

    assert result == [higher]
