"""Integrated offline ClaimVeritas HTTP application with source-checked evidence."""

import hmac
import logging
from datetime import UTC, datetime
from functools import lru_cache
from uuid import UUID, uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from app.api.application import ApplicationService, configured_fallbacks, submit_product
from app.api.groq_application import GroqService
from app.api.owner import OWNER_COOKIE, SESSION_SECONDS, owner_authorized, owner_session, run_token
from app.api.presentation import PresentationResponse, load_presentation
from app.api.progress import (
    LOCAL_ORIGINS,
    Admission,
    ProgressEvent,
    admission,
    authorize,
    cookie_name,
    frames,
    run_state,
)
from app.api.schemas import (
    ErrorResponse,
    EvidenceSpan,
    HealthResponse,
    InvestigationAvailability,
    InvestigationRequest,
    OwnerUnlock,
    ReviewDecision,
    ReviewRequest,
    RunResponse,
    VerifyRequest,
)
from app.core.config import Settings

logger = logging.getLogger(__name__)


@lru_cache
def demo_service():
    engine = create_engine(
        Settings().database_url.get_secret_value(),
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )
    return ApplicationService(engine)


def create_app(service_factory=demo_service) -> FastAPI:
    application_logger = logging.getLogger("app")
    if not application_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        application_logger.addHandler(handler)
    application_logger.setLevel(logging.INFO)
    app = FastAPI(title="ClaimVeritas", version="0.1.0", debug=False)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        # Pydantic errors may contain submitted text. Do not echo them.
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "INVALID_INPUT",
                    "message": "Check input type, length and required fields.",
                }
            },
        )

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        code, message = {
            404: ("NOT_FOUND", "Route not found."),
            405: ("METHOD_NOT_ALLOWED", "Method not allowed."),
            501: ("NOT_IMPLEMENTED", "Available in a later goal."),
            503: ("INTERNAL_ERROR", "Local data is unavailable. Check database readiness."),
            403: ("INVALID_INPUT", "This write is disabled or lacks local owner authorization."),
            422: ("INVALID_INPUT", "Use at most five nonempty lines."),
            409: ("INVALID_INPUT", "Request ID already belongs to a different submission."),
            429: (
                "CAPACITY_LIMIT",
                "The investigation service is busy or has reached its usage limit. Try later.",
            ),
        }.get(exc.status_code, ("INTERNAL_ERROR", "The request could not be completed."))
        remedies = {
            "ACCOUNTING_UNAVAILABLE": "Accounting unavailable in this deployment.",
            "CORPUS_UNAVAILABLE": (
                "Pinned source unavailable. Check data/ and run scripts/ingest.py --check."
            ),
            "MODEL_CACHE_UNAVAILABLE": (
                "Embedding cache unavailable. Restore the pinned .cache/fastembed files."
            ),
            "DATABASE_UNAVAILABLE": (
                "Database unavailable or unprepared. Start Docker, apply migrations "
                "and run scripts/corpus_db.py check."
            ),
            "PROVIDER_DISABLED": (
                "Hosted calls are disabled. Set LIVE_LLM_ENABLED=false. "
                "Offline mode needs no API key."
            ),
            "TOKENIZER_UNAVAILABLE": "Prepare the pinned Groq tokenizer and restart the backend.",
            "PRODUCT_UNAVAILABLE": "The live investigation service is temporarily unavailable.",
        }
        if exc.status_code == 503 and exc.detail in remedies:
            message = remedies[exc.detail]
        if exc.status_code == 429:
            message = {
                "GROQ_BUSY": "Another investigation is running. Wait for it to finish.",
                "GROQ_DAILY_LIMIT": "The 24-hour Groq budget cannot fit another investigation.",
                "GROQ_COOLDOWN": "The workspace is pacing requests to protect your quota.",
                "GROQ_PROVIDER_COOLDOWN": "Groq returned a rate limit. Wait before trying again.",
                "GEMINI_QUOTA": "Gemini's fallback allowance is temporarily unavailable.",
                "GEMINI_COOLDOWN": "The workspace is pacing Gemini requests to protect your quota.",
                "OPENROUTER_QUOTA": "OpenRouter's fallback allowance is temporarily unavailable.",
                "OPENROUTER_COOLDOWN": "The workspace is pacing OpenRouter to protect your quota.",
            }.get(exc.detail, message)
        return JSONResponse(
            status_code=exc.status_code,
            headers=exc.headers,
            content={
                "error": {
                    "code": code,
                    "message": message,
                }
            },
        )

    @app.exception_handler(Exception)
    async def internal_error(_request: Request, exc: Exception) -> JSONResponse:
        # Do not log payloads, exception messages, credentials or model reasoning.
        logger.error("Unhandled application error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "The request could not be completed.",
                }
            },
        )

    errors = {status: {"model": ErrorResponse} for status in (403, 404, 409, 422, 429, 500, 503)}

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness only; does not claim DB, corpus or provider readiness."""
        return HealthResponse()

    def check_access(request, run_id, *, stream=False):
        engine = demo_service().engine if service_factory is demo_service else None
        authorize(request, run_id, engine=engine, stream=stream)

    def public_investigation(settings, origin):
        return bool(
            settings.hosted_public_investigations
            and settings.hosted_workspace_origin
            and origin == settings.hosted_workspace_origin
        )

    @app.get(
        "/api/v1/investigate",
        response_model=InvestigationAvailability,
        response_model_exclude_none=True,
    )
    def investigation_availability(request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        available = False
        owner = owner_authorized(request)
        budgets = None
        settings = Settings()
        if settings.app_inference_mode == "groq":
            engine = service_factory().engine
            primary = GroqService(engine)
            try:
                primary.ready()
                available = True
            except HTTPException:
                pass
            if owner and available:
                now = datetime.now(UTC)
                try:
                    with engine.connect() as conn:
                        budgets = [
                            service.budget(conn, now)
                            for service in (primary, *configured_fallbacks(engine, settings))
                            if service is not None
                        ]
                except SQLAlchemyError:
                    logger.warning("Local provider budgets unavailable")
        return InvestigationAvailability(
            available=available,
            authorized=owner or public_investigation(settings, request.headers.get("origin")),
            budgets=budgets,
        )

    @app.post("/api/v1/owner/session", status_code=204, responses=errors)
    def unlock_owner(body: OwnerUnlock, request: Request, response: Response):
        settings = Settings()
        secret = settings.local_owner_key.get_secret_value()
        origin = request.headers.get("origin")
        if (
            (origin not in LOCAL_ORIGINS and origin != (settings.hosted_workspace_origin or None))
            or not origin
            or len(secret) < 32
            or not hmac.compare_digest(body.access_key.encode(), secret.encode())
        ):
            raise HTTPException(403)
        response.set_cookie(
            OWNER_COOKIE,
            owner_session(),
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https" or origin not in LOCAL_ORIGINS,
            max_age=SESSION_SECONDS,
        )
        response.headers["Cache-Control"] = "no-store"

    @app.post(
        "/api/v1/investigate",
        response_model=RunResponse,
        responses={**errors, 202: {"model": RunResponse}},
    )
    def investigate(body: InvestigationRequest, request: Request, response: Response):
        origin = request.headers.get("origin")
        settings = Settings()
        allowed = origin in LOCAL_ORIGINS or (
            bool(origin) and origin == settings.hosted_workspace_origin
        )
        if not allowed or not (public_investigation(settings, origin) or owner_authorized(request)):
            raise HTTPException(403)
        run_id = body.request_id or uuid4()
        check_access(request, run_id)
        service = GroqService(service_factory().engine)
        try:
            service.ready()
        except HTTPException as exc:
            raise HTTPException(503, detail="PRODUCT_UNAVAILABLE") from exc
        grant = Admission(run_token(run_id), product=True)
        reset = admission.set(grant)
        try:
            result = submit_product(
                service, VerifyRequest(text=body.text, request_id=run_id, inference_mode="groq")
            )
        finally:
            admission.reset(reset)
        if grant.run_id is not None:
            response.set_cookie(
                cookie_name(run_id),
                grant.token,
                httponly=True,
                samesite="strict",
                secure=request.url.scheme == "https" or origin not in LOCAL_ORIGINS,
                max_age=30 * 86400,
            )
        else:
            check_access(request, run_id)
        response.headers["Cache-Control"] = "no-store"
        if result.status == "running":
            response.status_code = 202
        return result

    @app.post(
        "/api/v1/verify",
        response_model=RunResponse,
        responses={**errors, 202: {"model": RunResponse}},
    )
    def verify(_body: VerifyRequest, request: Request, response: Response) -> RunResponse:
        origin = request.headers.get("origin")
        if (origin or _body.inference_mode == "groq") and origin not in {
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        }:
            raise HTTPException(403)
        if _body.request_id is not None:
            check_access(request, _body.request_id)
        grant = Admission.requested(request)
        token = admission.set(grant)
        try:
            result = service_factory().submit_request(_body)
        finally:
            admission.reset(token)
        if grant is not None and grant.run_id is not None:
            response.set_cookie(
                cookie_name(grant.run_id),
                grant.token,
                httponly=True,
                samesite="strict",
                secure=request.url.scheme == "https",
                max_age=3600,
                path="/",
            )
        else:
            check_access(request, result.run_id)
        response.headers["Cache-Control"] = "no-store"
        if result.status == "running":
            response.status_code = 202
        return result

    @app.get("/api/v1/mode")
    def mode():
        service = service_factory()
        info = (
            service.mode_info()
            if hasattr(service, "mode_info")
            else {
                "inference_mode": "mock",
                "model_id": "offline-scripted-mock",
                "admission_ready": True,
                "transport": "scripted",
                "worker_seconds": 90,
            }
        )
        if Settings().local_progress_directory:
            info["progress_available"] = True
        return info

    @app.get("/api/v1/runs/{run_id}/accounting", responses=errors)
    def accounting(run_id: UUID, request: Request, response: Response):
        check_access(request, run_id)
        response.headers["Cache-Control"] = "no-store"
        service = service_factory()
        if not hasattr(service, "accounting"):
            raise HTTPException(404)
        return service.accounting(run_id)

    @app.get("/api/v1/runs/{run_id}", response_model=RunResponse, responses=errors)
    def get_run(run_id: UUID, request: Request, response: Response) -> RunResponse:
        check_access(request, run_id)
        response.headers["Cache-Control"] = "no-store"
        return service_factory().get(run_id)

    @app.get(
        "/api/v1/runs/{run_id}/events",
        response_class=StreamingResponse,
        responses={
            **errors,
            200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}},
        },
        openapi_extra={"x-sse-data-schema": ProgressEvent.model_json_schema()},
    )
    def run_events(run_id: UUID, request: Request) -> StreamingResponse:
        check_access(request, run_id, stream=True)
        service = service_factory()
        run_state(service, run_id)
        last = request.headers.get("last-event-id", "")
        cursor = int(last) if last.isascii() and last.isdecimal() and len(last) <= 6 else -1
        return StreamingResponse(
            frames(service, run_id, cursor),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/runs/{run_id}/evidence", response_model=list[EvidenceSpan])
    def evidence(run_id: UUID, request: Request, response: Response):
        check_access(request, run_id)
        response.headers["Cache-Control"] = "no-store"
        return [
            e for result in service_factory().get(run_id).atomic_results for e in result.evidence
        ]

    @app.get("/api/v1/ready")
    def readiness():
        return service_factory().ready()

    @app.get("/api/v1/presentation/art11", response_model=PresentationResponse, responses=errors)
    def presentation() -> PresentationResponse:
        """Read one accepted historical hosted result; never authorizes inference."""
        return load_presentation(service_factory().engine)

    @app.post(
        "/api/v1/results/{result_id}/reviews", response_model=ReviewDecision, responses=errors
    )
    def review(result_id: UUID, _body: ReviewRequest, request: Request) -> ReviewDecision:
        if not Settings().local_review_enabled:
            raise HTTPException(403)
        origin = request.headers.get("origin")
        if origin and origin not in {
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        }:
            raise HTTPException(403)
        service = service_factory()
        if service_factory is demo_service or Settings().local_progress_directory:
            with service.engine.connect() as conn:
                run_id = conn.execute(
                    text("SELECT run_id FROM atomic_results WHERE id=:id"), {"id": result_id}
                ).scalar_one_or_none()
            if run_id is not None:
                check_access(request, run_id)
        return service.review(result_id, _body)

    return app


app = create_app()
