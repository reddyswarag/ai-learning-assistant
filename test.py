from rag import generate_answer

questions = [
    "What is linear regression?",
    "Who won the 2018 FIFA World Cup?",
    "Can you explain the model?"
]

for question in questions:
    result = generate_answer(question)

    print("\nQuestion:", question)
    print("Status:", result["status"])
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])
    print("-" * 60)