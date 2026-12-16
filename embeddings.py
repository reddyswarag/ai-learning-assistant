import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings():
    with psycopg.connect("dbname=ai_learning_assistant") as conn:
        register_vector(conn)

        rows = conn.execute("""
            SELECT chunk_id, content
            FROM document_chunks
            WHERE embedding IS NULL
        """).fetchall()

        if not rows:
            print("All chunks already embedded.")
            return

        texts = [row[1] for row in rows]

        embeddings = model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        with conn.cursor() as cursor:
            cursor.executemany(
                """
                UPDATE document_chunks
                SET embedding = %s
                WHERE chunk_id = %s
                """,
                [
                    (embedding, row[0])
                    for row, embedding in zip(rows, embeddings)
                ]
            )

        print(f"Stored {len(embeddings)} embeddings.")


if __name__ == "__main__":
    generate_embeddings()