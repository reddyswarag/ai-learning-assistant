import psycopg
from ingestion import ingest_documents


def store_chunks():
    chunks = ingest_documents()

    with psycopg.connect("dbname=ai_learning_assistant") as conn:
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO document_chunks
                (chunk_id, source, page, content)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO NOTHING
                """,
                [
                    (c["chunk_id"], c["source"], c["page"], c["text"])
                    for c in chunks
                ]
            )

    print(f"Processed {len(chunks)} chunks.")


if __name__ == "__main__":
    store_chunks()