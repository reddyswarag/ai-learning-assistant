from retrieval import hybrid_search

query = "What is linear regression?"

results = hybrid_search(query)

for result in results:
    print("Source:", result["source"])
    print("Page:", result["page"])
    print("Score:", result["score"])
    print("Content:", result["content"][:200])
    print("-" * 60)

assert len(results) == 5
assert len({r["chunk_id"] for r in results}) == 5

print("Hybrid search test passed.")