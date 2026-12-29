import asyncio
import hmac
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from mcp.server.sse import SseServerTransport
from mcp.server.streamable_http_manager import (
    StreamableHTTPASGIApp,
    StreamableHTTPSessionManager,
)
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from sktime_mcp.config import settings
from sktime_mcp.server import _periodic_job_cleanup, server

logger = logging.getLogger(__name__)

# Paths reachable without a token (health check only).
PUBLIC_PATHS = frozenset({"/"})


class BearerTokenMiddleware:
    """Reject HTTP requests that do not carry ``Authorization: Bearer <token>``.

    Plain ASGI middleware (not ``BaseHTTPMiddleware``) so the SSE stream is
    passed through untouched.
    """

    def __init__(self, app: ASGIApp, token: str | None):
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.token is None or scope["type"] != "http" or scope["path"] in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return

        scheme, _, value = Headers(scope=scope).get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and hmac.compare_digest(value.encode(), self.token.encode()):
            await self.app(scope, receive, send)
            return

        response = JSONResponse(
            {"error": "Missing or invalid bearer token"},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)


class StreamableHTTPMiddleware:
    """Serve Streamable HTTP at ``/mcp`` and ``/mcp/`` without a slash redirect.

    A Starlette ``Mount`` at ``/mcp`` makes ``POST /mcp`` 307 to ``/mcp/``.
    Some clients drop ``Authorization`` on that redirect, and the ``Location``
    header is built from the request ``Host``. Handling both paths here keeps
    the bearer-token and Host/Origin checks on the original request.
    """

    def __init__(self, app: ASGIApp, mcp_app: ASGIApp):
        self.app = app
        self.mcp_app = mcp_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") in {"/mcp", "/mcp/"}:
            await self.mcp_app(scope, receive, send)
            return
        await self.app(scope, receive, send)


# Host/Origin checks live on each transport so DNS-rebinding protection
# applies to both Streamable HTTP and the legacy SSE routes.
_http_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=settings.http_allowed_hosts,
    allowed_origins=settings.http_allowed_origins,
)

# Define SSE transport on a relative path. The transport checks Host/Origin
# headers itself to block DNS-rebinding attacks.
sse = SseServerTransport("/messages/", security_settings=_http_security)

# Streamable HTTP is the recommended HTTP transport. The session manager
# must be started in the FastAPI lifespan before it can serve requests.
session_manager = StreamableHTTPSessionManager(server, security_settings=_http_security)
streamable_http_app = StreamableHTTPASGIApp(session_manager)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle events for the FastAPI app."""
    if settings.http_token is None:
        if not settings.http_insecure:
            raise RuntimeError(
                "Refusing to start the HTTP server without authentication. "
                "Set SKTIME_MCP_HTTP_TOKEN, or set SKTIME_MCP_HTTP_INSECURE=true "
                "to run without a token (local use only)."
            )
        logger.warning("SKTIME_MCP_HTTP_INSECURE=true: HTTP server has no authentication.")

    async with session_manager.run():
        # Start the periodic job cleanup background task
        cleanup_task = asyncio.create_task(_periodic_job_cleanup())
        logger.info("sktime-mcp FastAPI server starting up...")
        try:
            yield
        finally:
            # Cleanup on shutdown
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
            logger.info("sktime-mcp FastAPI server shut down.")


# Initialize the FastAPI app
app = FastAPI(
    title="sktime-mcp",
    description=(
        "MCP (Model Context Protocol) layer for sktime, accessible via "
        "Streamable HTTP and HTTP/SSE."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Added last so CORS is the outermost layer and answers preflight requests,
# which never carry the Authorization header. Streamable HTTP sits inside
# the bearer-token check so ``/mcp`` stays protected.
app.add_middleware(StreamableHTTPMiddleware, mcp_app=streamable_http_app)
app.add_middleware(BearerTokenMiddleware, token=settings.http_token)
if settings.http_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.http_allowed_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "mcp-session-id",
            "mcp-protocol-version",
            "Last-Event-ID",
        ],
    )


@app.get("/sse")
async def handle_sse(request: Request):
    """
    Endpoint to initiate an SSE connection.
    Clients should connect here to receive server messages.
    """
    async with sse.connect_sse(
        request.scope,
        request.receive,
        request._send,
    ) as streams:
        # Run the MCP server over the established memory streams
        await server.run(
            streams[0],
            streams[1],
            server.create_initialization_options(),
        )
    # The SSE transport has already written the whole HTTP response; return an
    # empty one so the route does not try to send a second (None) response.
    return Response()


# The transport answers the POST itself (202 Accepted / 4xx), so it is mounted
# as a raw ASGI app; wrapping it in a route would send a second response.
app.mount("/messages/", app=sse.handle_post_message)


@app.get("/")
def read_root():
    """Health check and simple landing page."""
    return {
        "status": "online",
        "service": "sktime-mcp",
        "endpoints": {
            "streamable_http": "/mcp",
            "sse": "/sse",
            "messages": "/messages/",
        },
        "docs": "/docs",
    }
