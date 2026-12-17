"""A tool-calling loop against any OpenAI-compatible endpoint, traced with Lantern.

pip install "rb-lantern[openai]"
export OPENAI_API_KEY=...            # or a key for your local server
export OPENAI_BASE_URL=http://localhost:11434/v1   # optional, e.g. a local model server
export MODEL=your-model-name
python examples/openai_agent.py "What's the weather in Jakarta and Bandung?"
"""

from __future__ import annotations

import json
import os
import sys

from openai import OpenAI

import rb_lantern as lantern
from rb_lantern.integrations.openai import instrument

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


@lantern.tool
def get_weather(city: str) -> dict:
    # A stub so the example needs no weather API.
    return {"city": city, "temp_c": 31 if city.lower() == "jakarta" else 24, "sky": "humid"}


@lantern.agent
def run(question: str, model: str) -> str:
    client = instrument(OpenAI())
    messages = [{"role": "user", "content": question}]
    for _ in range(5):
        reply = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        message = reply.choices[0].message
        if not message.tool_calls:
            return message.content or ""
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            result = get_weather(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    return "Gave up after 5 rounds."


if __name__ == "__main__":
    lantern.configure(console=True, pricing="examples/pricing.toml")
    question = " ".join(sys.argv[1:]) or "What's the weather in Jakarta?"
    print(run(question, os.environ.get("MODEL", "gpt-4o-mini")))
