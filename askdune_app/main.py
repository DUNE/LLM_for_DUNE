#!/usr/bin/env python3.11
"""
DUNE-GPT: A RAG-based LLM application for DUNE scientific documentation
"""
import fastapi
import os
import anyio
from fastapi import FastAPI, Request, Form, HTTPException, Depends, status
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from time import perf_counter
import uvicorn
from typing import Optional, Dict, Any
from config import WEB_FEEDBACK_ENABLED, WEB_TEMP_FEEDBACK_ENABLED
from src.web_feedback.registry import create_response, complete_response
from src.web_feedback.routes import router as web_feedback_router

from config import (
    HOST, PORT, DEBUG, ARGO_API_USERNAME, ARGO_API_KEY,
    DEFAULT_TOP_K, ENABLE_AUTHENTICATION, FERMILAB_REDIRECT_URI,
    validate_config, FERMILAB_SESSION_SECRET, K_DOCS,
    LLM_PROVIDER
)

from src.api.fermilab_client import FermilabAPIClient
from src.api.argo_client import ArgoAPIClient
from src.auth.fermilab_auth import fermilab_auth
from src.utils.logger import get_logger
from src.retrieval.backend_config import get_retrieval_config
from src.retrieval.unified_backend import UnifiedRetrievalBackend
from src.retrieval.metadata_lookup import MetadataLookup
from src.retrieval.metadata_answer import (
    format_metadata_answer,
    stream_metadata_answer,
)
print("ALL IMPORTS IMPORTED")
logger = get_logger(__name__)

# Global variables
llm_client = None  # FermilabAPIClient or ArgoAPIClient
retrieval_backend = None  # Unified parent-child retrieval backend

metadata_lookup = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle"""
    global llm_client, retrieval_backend, metadata_lookup

    # Startup
    logger.info("Starting DUNE-GPT application")

    # Validate configuration
    validate_config()
    # Initialize unified parent-child retrieval.
    index_path = get_retrieval_config()

    logger.info("Initializing unified parent-child retrieval")
    retrieval_backend = UnifiedRetrievalBackend(index_path)

    metadata_lookup = None

    if retrieval_backend.persistent_metadata is not None:
        metadata_start = perf_counter()

        metadata_lookup = MetadataLookup(
            retrieval_backend.persistent_metadata.index_path,
            quarantined=retrieval_backend.quarantined_attachments,
        )

        logger.info(
            "Metadata registry initialized: %d names in %.3f seconds",
            len(metadata_lookup.display_names),
            perf_counter() - metadata_start,
        )

    if LLM_PROVIDER == "argo":
        logger.info("Using Argo API client (LLM_PROVIDER=argo)")
        if not ARGO_API_USERNAME or not ARGO_API_KEY:
            raise RuntimeError("LLM_PROVIDER=argo but ARGO_API_USERNAME/ARGO_API_KEY not set")
        llm_client = ArgoAPIClient(ARGO_API_USERNAME, ARGO_API_KEY)
    else:
        logger.info("Using Fermilab API client (LLM_PROVIDER=fermilab)")
        llm_client = FermilabAPIClient()

    # Report retrieval statistics without scanning full collections.
    if retrieval_backend.full_scale:
        state = retrieval_backend.retrieval_state

        logger.info(
            "Full-scale index loaded: %d active DocDB children, "
            "%d eligible Indico children",
            state.docdb_active_child_count,
            state.indico_eligible_child_count,
        )
    else:
        logger.info(
            "Unified index loaded: %d DocDB children, %d Indico children",
            retrieval_backend.docdb.count(),
            retrieval_backend.indico.count(),
        )

    yield

    # Shutdown
    logger.info("Shutting down DUNE-GPT application")

# Create FastAPI app
app = FastAPI(
    title="DUNE-GPT",
    description="A RAG-based LLM application for DUNE scientific documentation",
    version="1.0.0",
    lifespan=lifespan
)

# Add session middleware if authentication is enabled
if ENABLE_AUTHENTICATION:
    from starlette.middleware.sessions import SessionMiddleware
    #app.add_middleware(SessionMiddleware, secret_key=fermilab_auth.get_session_secret())
    app.add_middleware(SessionMiddleware, secret_key=FERMILAB_SESSION_SECRET)
    logger.info("Authentication enabled - added session middleware")

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Authentication helper functions
async def get_user_if_auth_enabled(request: Request) -> Optional[Dict[str, Any]]:
    """Get user if authentication is enabled, None otherwise"""
    if not ENABLE_AUTHENTICATION:
        return None
    return await fermilab_auth.get_current_user_optional(request)

async def require_auth_if_enabled(request: Request) -> Optional[Dict[str, Any]]:
    """Require authentication and DUNE membership if enabled"""
    if not ENABLE_AUTHENTICATION:
        return None

    user = await fermilab_auth.get_current_user(request)

    dune_groups = [
        "fnal:grp:Experiment-DUNE",
        "fnal:grp:docdb-dune-dune",
    ]

    if not fermilab_auth.is_user_authorized(user, dune_groups):
        logger.warning(
            f"Access denied for authenticated non-DUNE user: "
            f"{user.get('email', 'unknown')}"
        )
        raise HTTPException(
            status_code=403,
            detail="Access to AskDUNE is restricted to DUNE collaboration members."
        )

    return user

app.state.feedback_auth_dependency = require_auth_if_enabled
app.include_router(web_feedback_router)

# Exception handler for authentication redirects
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    if (
        exc.status_code == status.HTTP_401_UNAUTHORIZED
        and ENABLE_AUTHENTICATION
        and not request.url.path.startswith("/api/")
    ):
    #if exc.status_code == status.HTTP_401_UNAUTHORIZED and ENABLE_AUTHENTICATION:
        return RedirectResponse(url="/login")
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )

# Authentication routes (only if enabled)
if ENABLE_AUTHENTICATION:
    @app.get("/login")
    async def login(request: Request):
        """Initiate Fermilab OAuth2 login"""
        logger.info(f"OAuth2 redirect URI: {FERMILAB_REDIRECT_URI}")
        return await fermilab_auth.authorize_redirect(request, FERMILAB_REDIRECT_URI)

    @app.get("/auth", name="auth_callback")
    async def auth_callback(request: Request):
        """Handle OAuth2 callback"""
        logger.info("Processing OAuth2 callback")
        await fermilab_auth.handle_callback(request)
        return RedirectResponse(url="/")

    @app.get("/logout")
    async def logout(request: Request):
        """Logout user"""
        fermilab_auth.logout_user(request)
        return RedirectResponse(url="/")

def get_metadata_result(question):
    if metadata_lookup is None:
        return None

    start = perf_counter()
    result = metadata_lookup.lookup(question)

    if result is not None:
        logger.info(
            "AskDUNE mode=metadata records=%d elapsed=%.3f seconds",
            len(result["records"]),
            perf_counter() - start,
        )

    return result


def get_answer_stream(
    question, context, references, metadata_result=None
):
    if metadata_result is not None:
        return stream_metadata_answer(metadata_result)

    return llm_client.chat_completion(
        question,
        context,
        links=references,
    )


def search_documents(
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    k_embeddings: int = K_DOCS,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> tuple[list[str], list[str]]:
    """Search using unified parent-child retrieval."""

    if retrieval_backend is None:
        raise RuntimeError("Unified retrieval backend is not initialized")

    if metadata_lookup is not None:
        intent = metadata_lookup.interpret(question)

        if intent["mode"] == "hybrid":
            start = perf_counter()

            indico = metadata_lookup.hybrid_candidates(
                question
            )

            docdb = metadata_lookup.hybrid_docdb_candidates(
                question
            )

            hybrid_metadata = {
                "person": intent["person"],
                "intent": intent,
                "indico": list(
                    indico["attachments"].values()
                ),
                "docdb": list(
                    docdb["attachments"].values()
                ),
            }

            logger.info(
                "AskDUNE mode=hybrid "
                "docdb_attachments=%d "
                "indico_attachments=%d "
                "metadata_elapsed=%.3f seconds",
                len(hybrid_metadata["docdb"]),
                len(hybrid_metadata["indico"]),
                perf_counter() - start,
            )

            return retrieval_backend.search(
                question,
                top_k=top_k,
                k_embeddings=k_embeddings,
                max_references=3,
                diagnostics=diagnostics,
                hybrid_metadata=hybrid_metadata,
            )

    return retrieval_backend.search(
        question,
        top_k=top_k,
        k_embeddings=k_embeddings,
        diagnostics=diagnostics,
    )


# Bounded non-blocking retrieval execution.
MAX_CONCURRENT_RETRIEVALS = int(
    os.getenv("MAX_CONCURRENT_RETRIEVALS", "1")
)

if MAX_CONCURRENT_RETRIEVALS < 1:
    raise ValueError(
        "MAX_CONCURRENT_RETRIEVALS must be >= 1"
    )

_retrieval_limiter = None
_metadata_limiter = None


def get_retrieval_limiter():
    global _retrieval_limiter

    if _retrieval_limiter is None:
        _retrieval_limiter = anyio.CapacityLimiter(
            MAX_CONCURRENT_RETRIEVALS
        )

    return _retrieval_limiter


def get_metadata_limiter():
    global _metadata_limiter

    if _metadata_limiter is None:
        _metadata_limiter = anyio.CapacityLimiter(2)

    return _metadata_limiter


async def get_metadata_result_async(question):
    """Execute lightweight metadata lookup independently."""

    return await anyio.to_thread.run_sync(
        get_metadata_result,
        question,
        limiter=get_metadata_limiter(),
    )


async def search_documents_async(question, **kwargs):
    """Execute document retrieval outside the event loop."""

    submitted = perf_counter()

    def execute():
        started = perf_counter()

        logger.info(
            "AskDUNE retrieval_worker "
            "queue_seconds=%.3f",
            started - submitted,
        )

        try:
            return search_documents(
                question,
                **kwargs,
            )
        finally:
            logger.info(
                "AskDUNE retrieval_worker "
                "execution_seconds=%.3f",
                perf_counter() - started,
            )

    return await anyio.to_thread.run_sync(
        execute,
        limiter=get_retrieval_limiter(),
    )


def collect_llm_answer(question, context):
    """Collect a synchronous LLM stream in a worker thread."""

    answer_chunks = llm_client.chat_completion(
        question,
        context,
    )

    return "".join(
        chunk for chunk in answer_chunks
        if not chunk.startswith("STATUS:")
    )


@app.get("/", response_class=HTMLResponse)
async def root(request: Request, user: Optional[Dict[str, Any]] = Depends(require_auth_if_enabled)):
    """Display the authenticated main UI"""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "question": "",
        "answer": None,
        "reference": [],
        "user": user,
        "auth_enabled": ENABLE_AUTHENTICATION
    })

@app.get("/ui", response_class=HTMLResponse)
async def form_get(request: Request, user: Optional[Dict[str, Any]] = Depends(require_auth_if_enabled)):
    """Display the main UI form"""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "question": "",
        "answer": None,
        "reference": [],
        "user": user,
        "auth_enabled": ENABLE_AUTHENTICATION
    })

@app.post("/ui", response_class=HTMLResponse)
async def form_post(
    request: Request,
    question: str = Form(...),
    search_docs: bool = Form(True),
    user: Optional[Dict[str, Any]] = Depends(require_auth_if_enabled)
):
    """Handle form submission and return results"""
    try:
        # Log incoming question without recording its content.
        logger.info("AskDUNE question received")

        # Retrieve DUNE documents only when explicitly requested.
        metadata_result = (
            await get_metadata_result_async(question)
            if search_docs else None
        )

        if metadata_result is not None:
            context = ""
            display_references = list(
                dict.fromkeys(metadata_result["references"])
            )[:3]

        elif search_docs:
            retrieval_start = perf_counter()
            context_snippets, references = await search_documents_async(
                question,
                k_embeddings=K_DOCS,
                top_k=DEFAULT_TOP_K
            )

            logger.info(
                "AskDUNE retrieval time: %.3f seconds",
                perf_counter() - retrieval_start,
            )

            context = "\n\n".join(context_snippets)

            # Display at most three unique sources.
            display_references = list(dict.fromkeys(references))[:3]

        else:
            # General conversation: skip Chroma retrieval.
            context = ""
            display_references = []

        # Get answer from Fermilab API.
        if not WEB_FEEDBACK_ENABLED:
            return StreamingResponse(
                get_answer_stream(question, context, display_references, metadata_result),
                media_type="text/html"
            )

        # Associate the response with the authenticated SSO user.
        user_id = (
            user.get("email")
            if user and user.get("email")
            else None
        )

        response_id = create_response(
            user_id=user_id,
            question=question,
            references=display_references,
        )

        def tracked_stream():
            answer_chunks = []

            try:
                for chunk in get_answer_stream(question, context, display_references, metadata_result):
                    if (
                        chunk
                        and not chunk.startswith("STATUS:")
                        and not chunk.startswith("SOURCES: ")
                    ):
                        answer_chunks.append(chunk)

                    yield chunk

            finally:
                complete_response(
                    response_id,
                    "".join(answer_chunks)
                )

        return StreamingResponse(
            tracked_stream(),
            media_type="text/html",
            headers={"X-Response-ID": response_id},
        )

    except Exception as e:
        logger.exception("Error processing AskDUNE question")

        return HTMLResponse(
            content="An internal error occurred while processing your question.",
            status_code=500
        )

@app.get("/api/search")
async def api_search(
    request: Request,
    q: str,
    top_k: int = DEFAULT_TOP_K,
    diagnostics: bool = False,
    candidate_count: Optional[int] = None,
    user: Optional[Dict[str, Any]] = Depends(require_auth_if_enabled)
):
    """API endpoint for search queries"""

    if candidate_count is not None and not diagnostics:
        raise HTTPException(
            status_code=403,
            detail="Candidate override requires diagnostics"
        )

    if diagnostics:
        enabled = (
            os.getenv("ASKDUNE_ENABLE_DIAGNOSTICS", "false")
            .strip().lower() == "true"
        )

        local_request = (
            request.client is not None
            and request.client.host in ("127.0.0.1", "::1")
        )

        if not enabled or not local_request:
            raise HTTPException(
                status_code=403,
                detail="Diagnostics are disabled"
            )

    effective_k = K_DOCS

    if candidate_count is not None:
        if candidate_count not in (2, 5, 10, 15, 20, 30):
            raise HTTPException(
                status_code=400,
                detail="Allowed candidate counts: 2, 5, 10, 15, 20, 30"
            )
        effective_k = candidate_count

    try:
        if not q.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        # Search vector index
        metadata_result = await get_metadata_result_async(q)

        if metadata_result is not None:
            return {
                "question": q,
                "answer": format_metadata_answer(metadata_result),
                "references": metadata_result["references"][:3],
                "context_snippets": 0,
            }

        retrieval_diagnostics = {} if diagnostics else None
        retrieval_start = perf_counter()

        context_snippets, references = await search_documents_async(
            q,
            top_k=top_k,
            k_embeddings=effective_k,
            diagnostics=retrieval_diagnostics,
        )

        retrieval_seconds = perf_counter() - retrieval_start
        context = "\n\n".join(context_snippets)
        generation_start = perf_counter()

        # Consume streaming generator into a string
        answer = await anyio.to_thread.run_sync(
            collect_llm_answer,
            q,
            context,
        )

        generation_seconds = perf_counter() - generation_start

        response = {
            "question": q,
            "answer": answer,
            "references": references,
            "context_snippets": len(context_snippets),
        }

        if diagnostics:
            response["diagnostics"] = {
                "retrieval": retrieval_diagnostics,
                "llm_context": context,
                "context_words": len(context.split()),
                "retrieval_seconds": retrieval_seconds,
                "generation_seconds": generation_seconds,
                "candidate_count": effective_k,
                "top_k": top_k,
            }

        return response

    except Exception as e:
        logger.error(f"API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def get_retrieval_stats() -> dict:
    """Return unified retrieval index statistics."""

    if retrieval_backend is None:
        raise RuntimeError("Unified retrieval backend is not initialized")

    if retrieval_backend.full_scale:
        state = retrieval_backend.retrieval_state
        docdb_count = state.docdb_active_child_count
        indico_count = state.indico_eligible_child_count
    else:
        docdb_count = retrieval_backend.docdb.count()
        indico_count = retrieval_backend.indico.count()

    return {
        "backend": "unified",
        "docdb_children": docdb_count,
        "indico_children": indico_count,
        "total_embeddings": docdb_count + indico_count,
    }

@app.get("/api/health")
async def health_check():
    """Lightweight application readiness check."""

    ready = (
        retrieval_backend is not None
        and llm_client is not None
    )

    if not ready:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready"},
        )

    return {
        "status": "healthy",
        "retrieval_initialized": True,
        "llm_provider": LLM_PROVIDER,
        "llm_client_initialized": True,
        "llm_api": "not_checked",
    }


@app.get("/api/stats")
async def get_stats(
    user: Optional[Dict[str, Any]] = Depends(require_auth_if_enabled)
):
    """Get application statistics"""
    try:
        return get_retrieval_stats()
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def main():
    """Main entry point"""
    logger.info(f"Starting DUNE-GPT server on {HOST}:{PORT}")
    print(f"Starting DUNE-GPT server on {HOST}:{PORT}")
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=DEBUG,
        log_level="info" if not DEBUG else "debug"
    )

if __name__ == "__main__":
    print("Calling main")
    main()
