from agents.subprocess_analysis.analysis_script import analyse


def test_analyse_empty_input_returns_error():
    assert analyse([]) == {"error": "No articles provided"}


def test_analyse_aggregates_sources_and_ranks_articles():
    result = analyse([
        {"source": "Wikipedia", "title": "Attention", "content": "attention transformer", "relevance": 0.9},
        {"source": "HackerNews", "title": "Transformers", "content": "transformer models", "relevance": 0.7},
    ])
    assert result["overall"]["count"] == 2
    assert result["by_source"]["Wikipedia"]["count"] == 1
    assert result["top_articles"][0]["title"] == "Attention"
    assert result["overall"]["avg_relevance"] == 0.8
