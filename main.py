import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from rag import generate_answer

app = FastAPI(
    title="AI Learning Assistant",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask")
def ask(request: QuestionRequest):
    return generate_answer(request.question.strip())


@app.post("/ask/stream")
def ask_stream(request: QuestionRequest):

    def event_stream():
        yield "data: " + json.dumps({
            "type": "processing"
        }) + "\n\n"

        result = generate_answer(request.question.strip())

        yield "data: " + json.dumps({
            "type": "status",
            "status": result["status"]
        }) + "\n\n"

        for word in result["answer"].split(" "):
            yield "data: " + json.dumps({
                "type": "token",
                "content": word + " "
            }) + "\n\n"

        yield "data: " + json.dumps({
            "type": "sources",
            "sources": result["sources"]
        }) + "\n\n"

        yield "data: " + json.dumps({
            "type": "done"
        }) + "\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream"
    )