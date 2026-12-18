import json
import os

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from retrieval import retrieve

load_dotenv()
app = FastAPI(title="Inbox • Ticket triage")


class Ticket(BaseModel):
    message: str


def build_payload(message):
    return {
        "model": os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
        "messages": [
            {"role": "user", "content": "Return JSON with category, priority, reply. " + message}
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 1200,
    }


def complete(payload):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(503, "API key missing on server")
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=payload, timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


@app.post("/triage")
def triage(ticket: Ticket):
    passages = retrieve(ticket.message)  # TODO: use these for grounding and citations.
    raw = complete(build_payload(ticket.message))
    return json.loads(raw)
