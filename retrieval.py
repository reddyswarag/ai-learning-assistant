import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def hybrid_search(query, top_k=5):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    with psycopg.connect("dbname=ai_learning_assistant") as conn:
        register_vector(conn)

        semantic_results = conn.execute("""
            SELECT chunk_id, source, page, content,
                   1 - (embedding <=> %s) AS similarity
            FROM document_chunks
            WHERE embedding IS NOT NULL
            ORDER BY similarity DESC
            LIMIT 20
        """, (query_embedding,)).fetchall()

        keyword_results = conn.execute("""
            SELECT chunk_id, source, page, content,
                   1 - (embedding <=> %s) AS similarity
            FROM document_chunks
            WHERE embedding IS NOT NULL
            AND search_vector @@ plainto_tsquery('english', %s)
            ORDER BY ts_rank(
                search_vector,
                plainto_tsquery('english', %s)
            ) DESC
            LIMIT 20
        """, (query_embedding, query, query)).fetchall()

    scores = {}
    documents = {}

    for results in [semantic_results, keyword_results]:
        for rank, row in enumerate(results, start=1):
            chunk_id = row[0]

            documents[chunk_id] = {
                "chunk_id": chunk_id,
                "source": row[1],
                "page": row[2],
                "content": row[3],
                "similarity": float(row[4])
            }

            scores[chunk_id] = (
                scores.get(chunk_id, 0) + 1 / (60 + rank)
            )

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        {**documents[chunk_id], "score": scores[chunk_id]}
        for chunk_id in ranked_ids[:top_k]
    ]