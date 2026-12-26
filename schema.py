from pydantic import BaseModel

class Source(BaseModel):
    title: str
    url: str | None = None

class AgentAnswer(BaseModel):
    answer: str
    sources: list[Source]