import numpy as np

from utils.embeddings import _compute_embeddings, cosine_similarity, find_most_relevant


def test_embeddings_are_deterministic():
    texts = ["transformer attention", "database indexing"]
    assert _compute_embeddings(texts) == _compute_embeddings(texts)


def test_embeddings_are_normalized_and_have_configured_dimension():
    vectors = _compute_embeddings(["transformer attention", "database indexing"])
    assert len(vectors) == 2
    assert all(len(vector) == 32 for vector in vectors)
    assert all(np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5) for vector in vectors)


def test_empty_embedding_input_returns_empty_list():
    assert _compute_embeddings([]) == []


def test_similarity_and_retrieval_order():
    query = [1.0, 0.0]
    vectors = [[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]
    assert cosine_similarity(query, vectors[1]) == 1.0
    assert find_most_relevant(query, vectors, top_k=2) == [1, 0]


def test_process_pool_embeddings_match_in_process_vectors():
    import asyncio

    from utils.embeddings import generate_embeddings

    texts = ["stable embeddings across process boundaries", "research agent"]
    assert asyncio.run(generate_embeddings(texts)) == _compute_embeddings(texts)
