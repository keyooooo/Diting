
from pydantic import BaseModel


class RegisterRequest(BaseModel):
    username: str
    password: str
    role: str | None = "user"
    admin_code: str | None = None


class LoginRequest(BaseModel):
    username: str
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class CurrentUserResponse(BaseModel):
    username: str
    role: str


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = "default_session"
    kb_id: int | None = None
    enable_rag: bool = False


class RetrievedChunk(BaseModel):
    filename: str
    page_number: str | int | None = None
    text: str | None = None
    score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None


class RagTrace(BaseModel):
    tool_used: bool
    tool_name: str
    query: str | None = None
    expanded_query: str | None = None
    step_back_question: str | None = None
    step_back_answer: str | None = None
    expansion_type: str | None = None
    hypothetical_doc: str | None = None
    retrieval_stage: str | None = None
    grade_score: str | None = None
    grade_route: str | None = None
    rewrite_needed: bool | None = None
    rewrite_strategy: str | None = None
    rewrite_query: str | None = None
    rerank_enabled: bool | None = None
    rerank_applied: bool | None = None
    rerank_model: str | None = None
    rerank_endpoint: str | None = None
    rerank_error: str | None = None
    retrieval_mode: str | None = None
    candidate_k: int | None = None
    leaf_retrieve_level: int | None = None
    auto_merge_enabled: bool | None = None
    auto_merge_applied: bool | None = None
    auto_merge_threshold: int | None = None
    auto_merge_replaced_chunks: int | None = None
    auto_merge_steps: int | None = None
    retrieved_chunks: list[RetrievedChunk] | None = None
    initial_retrieved_chunks: list[RetrievedChunk] | None = None
    expanded_retrieved_chunks: list[RetrievedChunk] | None = None


class ChatResponse(BaseModel):
    response: str
    rag_trace: RagTrace | None = None


class MessageInfo(BaseModel):
    type: str
    content: str
    timestamp: str
    rag_trace: RagTrace | None = None


class SessionMessagesResponse(BaseModel):
    messages: list[MessageInfo]


class SessionInfo(BaseModel):
    session_id: str
    updated_at: str
    message_count: int


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]


class SessionDeleteResponse(BaseModel):
    session_id: str
    message: str


class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_processed: int
    message: str


class DocumentUploadStartResponse(BaseModel):
    job_id: str
    filename: str
    message: str


class UploadStepInfo(BaseModel):
    key: str
    label: str
    percent: int
    status: str
    message: str = ""


class DocumentUploadJobResponse(BaseModel):
    job_id: str
    filename: str
    status: str
    current_step: str
    message: str
    total_chunks: int = 0
    processed_chunks: int = 0
    error: str | None = None
    created_at: str
    updated_at: str
    steps: list[UploadStepInfo]


class DocumentDeleteStartResponse(BaseModel):
    job_id: str
    filename: str
    message: str


class DocumentDeleteJobResponse(DocumentUploadJobResponse):
    pass


class DocumentDeleteResponse(BaseModel):
    filename: str
    chunks_deleted: int
    message: str


class KnowledgeBaseCreate(BaseModel):
    name: str
    description: str | None = ""


class KnowledgeBaseInfo(BaseModel):
    id: int
    name: str
    description: str
    created_by: int
    created_at: str


class KnowledgeBaseListResponse(BaseModel):
    knowledge_bases: list[KnowledgeBaseInfo]
