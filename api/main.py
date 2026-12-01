import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, Header, HTTPException, Path as ApiPath, status
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag import HybridRetriever, RAGPipeline
from graph_context import RecruitmentKnowledgeGraph


API_KEYS_REGISTRY: Dict[str, Dict[str, Any]] = {
    "candidate-public-key-2026": {
        "role": "candidate",
        "allowed_sensitivity": ["public"],
        "description": "Зовнішній кандидат або гість (лише публічні правила)",
    },
    "recruiter-internal-key-2026": {
        "role": "recruiter",
        "allowed_sensitivity": ["public", "internal"],
        "description": "Рекрутер компанії (публічні та внутрішні регламенти ATS)",
    },
    "hr-admin-restricted-key-2026": {
        "role": "hr_admin",
        "allowed_sensitivity": ["public", "internal", "restricted"],
        "description": "HR-директор / адміністратор (повний доступ включно із зарплатними вилками)",
    },
}

RATE_LIMIT_MAX_REQUESTS = 5
RATE_LIMIT_WINDOW_SEC = 60
request_history: Dict[str, deque] = defaultdict(deque)


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Запитання користувача до бази знань IT-рекрутингу",
        examples=["Який максимальний SLA первинного розгляду резюме рекрутером?"],
    )
    use_graph: bool = Field(
        default=True,
        description="Чи додавати лінеаризований підграф із графа знань до контексту",
    )


class SourceItem(BaseModel):
    chunk_id: str
    doc_id: str
    sensitivity: str
    rerank_score: float


class AskResponse(BaseModel):
    role: str
    allowed_sensitivity: List[str]
    question: str
    answer: str
    sources: List[SourceItem]
    linked_graph_nodes: List[str]
    citations_valid: bool
    tokens_in: int
    tokens_out: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    corpus_chunks: int
    graph_nodes: int
    graph_edges: int
    rate_limit: str


class SourceDetailResponse(BaseModel):
    source_id: str
    doc_id: str
    section: str
    sensitivity: str
    text: str


app = FastAPI(
    title="Recruiting Knowledge Hub — Hybrid RAG + Graph API",
    description=(
        "REST API чат-бота на основі гібридного пошуку (BM25 + FAISS E5-small + CrossEncoder) "
        "та підграфа знань IT-рекрутингу з рольовим доступом, цитуванням і політикою «не знаю»."
    ),
    version="1.0.0",
)

retriever = HybridRetriever(corpus_path=str(ROOT_DIR / "data" / "corpus.jsonl"))
rag_pipeline = RAGPipeline(
    retriever=retriever,
    prompt_path=str(ROOT_DIR / "prompts" / "rag_v1.md"),
    log_path=str(ROOT_DIR / "logs" / "api_runs.jsonl"),
)
knowledge_graph = RecruitmentKnowledgeGraph()


def authenticate_and_rate_limit(x_api_key: Optional[str]) -> Dict[str, Any]:
    if not x_api_key or x_api_key not in API_KEYS_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Недійсний або відсутній заголовок X-API-Key.",
        )

    now = time.time()
    timestamps = request_history[x_api_key]
    while timestamps and now - timestamps[0] > RATE_LIMIT_WINDOW_SEC:
        timestamps.popleft()

    if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        retry_after = int(RATE_LIMIT_WINDOW_SEC - (now - timestamps[0])) + 1
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Перевищено ліміт запитів ({RATE_LIMIT_MAX_REQUESTS} за {RATE_LIMIT_WINDOW_SEC} с). "
                f"Спробуйте через {retry_after} с."
            ),
            headers={"Retry-After": str(retry_after)},
        )

    timestamps.append(now)
    return API_KEYS_REGISTRY[x_api_key]


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        corpus_chunks=len(retriever.chunks),
        graph_nodes=len(knowledge_graph.nodes),
        graph_edges=len(knowledge_graph.edges),
        rate_limit=f"{RATE_LIMIT_MAX_REQUESTS} req / {RATE_LIMIT_WINDOW_SEC} sec",
    )


@app.post("/ask", response_model=AskResponse, tags=["RAG & GraphRAG"])
def ask_question(
    payload: AskRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> AskResponse:
    user_ctx = authenticate_and_rate_limit(x_api_key)
    allowed_sens = user_ctx["allowed_sensitivity"]

    linked_nodes: List[str] = []
    extra_context = ""
    graph_facts = None

    if payload.use_graph:
        linked_nodes = knowledge_graph.entity_linking(payload.question)
        if linked_nodes:
            subgraph = knowledge_graph.extract_subgraph(
                seed_nodes=linked_nodes,
                allowed_sensitivity=allowed_sens,
                max_hops=2,
                max_edges=6,
            )
            extra_context = subgraph["linearized_text"]
            graph_facts = subgraph["graph_facts"]

    result = rag_pipeline.ask(
        query=payload.question,
        allowed_sensitivity=allowed_sens,
        extra_context=extra_context,
        graph_nodes=graph_facts,
        rerank_threshold=-4.0,
    )

    return AskResponse(
        role=user_ctx["role"],
        allowed_sensitivity=allowed_sens,
        question=payload.question,
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        linked_graph_nodes=linked_nodes,
        citations_valid=result["citation_check"]["is_valid"],
        tokens_in=result["tokens_in"],
        tokens_out=result["tokens_out"],
        latency_ms=result["latency_ms"],
    )


@app.get("/sources/{source_id}", response_model=SourceDetailResponse, tags=["Sources"])
def get_source_by_id(
    source_id: str = ApiPath(
        ...,
        min_length=2,
        max_length=64,
        description="ID чанка (doc01_ch008) або вузла графа (node:CFO)",
    ),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> SourceDetailResponse:
    user_ctx = authenticate_and_rate_limit(x_api_key)
    allowed_sens = user_ctx["allowed_sensitivity"]

    if source_id in retriever.chunk_by_id:
        chunk = retriever.chunk_by_id[source_id]
        sens = chunk.get("sensitivity", "public")
        if sens not in allowed_sens:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Доступ заборонено: джерело '{source_id}' має рівень '{sens}', "
                    f"недоступний для ролі '{user_ctx['role']}'."
                ),
            )
        return SourceDetailResponse(
            source_id=chunk["chunk_id"],
            doc_id=chunk["doc_id"],
            section=chunk.get("section", "General"),
            sensitivity=sens,
            text=chunk["text"],
        )

    if source_id in knowledge_graph.nodes:
        node = knowledge_graph.nodes[source_id]
        sens = "restricted" if source_id == "node:CFO" else "public"
        if sens not in allowed_sens:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Доступ заборонено: вузол графа '{source_id}' має рівень '{sens}'.",
            )
        return SourceDetailResponse(
            source_id=source_id,
            doc_id="knowledge_graph",
            section=node["type"],
            sensitivity=sens,
            text=f"{node['label']}: {node['description']}",
        )

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Джерело з ідентифікатором '{source_id}' не знайдено.",
    )