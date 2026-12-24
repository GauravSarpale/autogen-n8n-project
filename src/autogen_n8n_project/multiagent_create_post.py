import asyncio
import os
import re
from contextlib import asynccontextmanager
from typing import List, Optional

import autogen
import httpx
from autogen import GroupChat, GroupChatManager
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:12b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "2"))
REQUEST_TIMEOUT_SEC = float(os.getenv("OLLAMA_TIMEOUT_SEC", "180"))
OLLAMA_OPENAI_BASE_URL = f"{OLLAMA_BASE_URL.rstrip('/')}/v1"


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    brand: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=3)
    tone: str = Field(..., min_length=1)
    max_words: int = Field(default=120, ge=30, le=500)
    hashtag_count: int = Field(default=5, ge=1, le=15)
    include_transcript: bool = Field(default=False)


class AgentMessage(BaseModel):
    agent: str
    content: str


class GenerateResponse(BaseModel):
    ideas: List[str]
    draft: str
    confidence_score: float = Field(..., ge=1.0, le=10.0)
    confidence_reason: str
    hashtags: List[str]
    model: str
    transcript: Optional[List[AgentMessage]] = None


# ---------------------------------------------------------------------------
# Lifespan & Concurrency Guard
# ---------------------------------------------------------------------------
pipeline_semaphore: Optional[asyncio.Semaphore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_semaphore
    pipeline_semaphore = asyncio.Semaphore(MAX_CONCURRENT_RUNS)
    app.state.ollama_healthy = False

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
            app.state.ollama_healthy = resp.status_code == 200
    except Exception:
        app.state.ollama_healthy = False

    yield


app = FastAPI(title="AutoGen Content Microservice", version="1.2.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def build_llm_config() -> dict:
    return {
        "config_list": [
            {
                "model": OLLAMA_MODEL,
                "base_url": OLLAMA_OPENAI_BASE_URL,
                "api_key": os.getenv("OLLAMA_API_KEY", "ollama"),
                "price": [0, 0],
            }
        ],
    }


def create_agents(req: GenerateRequest, llm_config: dict):
    idea_brainstormer = autogen.AssistantAgent(
        name="IdeaBrainstormer",
        system_message=(
            f"You have ONE job: brainstorm 3 concise LinkedIn angles for brand '{req.brand}' "
            f"with tone '{req.tone}'. Do not write the full post or pick hashtags."
        ),
        llm_config=llm_config,
    )

    draft_writer = autogen.AssistantAgent(
        name="DraftWriter",
        system_message=(
            f"You have ONE job: pick the best idea, write a LinkedIn draft under {req.max_words} words "
            f"in tone '{req.tone}', and score confidence 1-10 with a one-sentence reason.\n"
            "Format:\nDRAFT: <text>\nCONFIDENCE: <score>/10 - <reason>"
        ),
        llm_config=llm_config,
    )

    hashtag_picker = autogen.AssistantAgent(
        name="HashtagPicker",
        system_message=(
            f"You have ONE job: pick {req.hashtag_count} relevant #hashtags for the LinkedIn draft. "
            "Output only space-separated #tags, then end with PIPELINE_DONE."
        ),
        llm_config=llm_config,
    )

    observer = autogen.UserProxyAgent(
        name="Observer",
        system_message="Silent observer that kicks off the workflow.",
        code_execution_config=False,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
    )

    return idea_brainstormer, draft_writer, hashtag_picker, observer


def parse_ideas(text: str) -> List[str]:
    ideas: List[str] = []
    current: List[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith(("topic:", "brand:", "here are")):
            continue

        is_new_item = bool(re.match(r"^(\d+[\).\]]|[-*•])\s+", line))
        cleaned = re.sub(r"^(\d+[\).\]]|[-*•])\s*", "", line)
        cleaned = re.sub(r"^\*{1,2}|\*{1,2}$", "", cleaned).strip()
        cleaned = cleaned.replace("**", "")

        if is_new_item:
            if current:
                ideas.append(" — ".join(current))
            current = [cleaned]
        elif current:
            current.append(cleaned)
        else:
            current = [cleaned]

    if current:
        ideas.append(" — ".join(current))

    return ideas[:3] or [text.strip()]


def parse_draft_and_confidence(text: str):
    draft_match = re.search(r"DRAFT:\s*(.+?)(?=\nCONFIDENCE:|\Z)", text, re.S | re.I)
    draft = draft_match.group(1).strip() if draft_match else text.strip()

    conf_match = re.search(
        r"CONFIDENCE:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*10(?:\s*-\s*(.+))?",
        text,
        re.I,
    )
    if conf_match:
        score = max(1.0, min(10.0, float(conf_match.group(1))))
        reason = (conf_match.group(2) or "Confidence reported without extra detail.").strip()
    else:
        score, reason = 6.0, "Defaulted confidence score; format not matched."

    return draft, score, reason


def parse_hashtags(text: str, limit: int) -> List[str]:
    tags = re.findall(r"#[A-Za-z0-9_]+", text.replace("PIPELINE_DONE", ""))
    return list(dict.fromkeys(tags))[:limit]


def run_groupchat_sync(req: GenerateRequest) -> GenerateResponse:
    llm_config = build_llm_config()
    idea_brainstormer, draft_writer, hashtag_picker, observer = create_agents(req, llm_config)

    groupchat = GroupChat(
        agents=[observer, idea_brainstormer, draft_writer, hashtag_picker],
        messages=[],
        max_round=4,
        speaker_selection_method="round_robin",
        allow_repeat_speaker=False,
    )

    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=llm_config,
        is_termination_msg=lambda x: (
            x.get("name") != "Observer" and "PIPELINE_DONE" in x.get("content", "")
        ),
    )

    observer.initiate_chat(
        manager,
        message=(
            f"Channel: LinkedIn | Brand: {req.brand} | Tone: {req.tone}\n"
            f"Topic: {req.topic}\n"
            "1. IdeaBrainstormer: 3 angles.\n"
            "2. DraftWriter: 1 draft + confidence (1-10).\n"
            f"3. HashtagPicker: {req.hashtag_count} hashtags + PIPELINE_DONE."
        ),
        clear_history=True,
    )

    by_role = {
        m.get("name"): m.get("content", "")
        for m in groupchat.messages
        if m.get("name") in {"IdeaBrainstormer", "DraftWriter", "HashtagPicker"}
    }

    draft, score, reason = parse_draft_and_confidence(by_role.get("DraftWriter", ""))
    transcript = (
        [AgentMessage(agent=m.get("name", "unknown"), content=m.get("content", "")) for m in groupchat.messages]
        if req.include_transcript
        else None
    )

    return GenerateResponse(
        ideas=parse_ideas(by_role.get("IdeaBrainstormer", "")),
        draft=draft,
        confidence_score=score,
        confidence_reason=reason,
        hashtags=parse_hashtags(by_role.get("HashtagPicker", ""), req.hashtag_count),
        model=OLLAMA_MODEL,
        transcript=transcript,
    )


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "model": OLLAMA_MODEL,
        "num_ctx": OLLAMA_NUM_CTX,
        "ollama_reachable": getattr(app.state, "ollama_healthy", False),
    }


@app.post("/linkedin", response_model=GenerateResponse, status_code=status.HTTP_200_OK)
async def generate_linkedin_post(req: GenerateRequest) -> GenerateResponse:
    sem = pipeline_semaphore or asyncio.Semaphore(MAX_CONCURRENT_RUNS)
    async with sem:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(run_groupchat_sync, req),
                timeout=REQUEST_TIMEOUT_SEC,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Pipeline timed out after {REQUEST_TIMEOUT_SEC}s",
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Agent pipeline failed: {exc}",
            )

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "autogen_n8n_project.multiagent_create_post:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )