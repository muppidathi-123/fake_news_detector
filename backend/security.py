"""Small-process API protections for local and single-instance deployments."""

from collections import defaultdict, deque
import os
from time import monotonic

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


def _limit() -> int:
    try:
        return max(1, int(os.getenv("RATE_LIMIT_PER_MINUTE", "120")))
    except ValueError:
        return 120


class SecurityMiddleware(BaseHTTPMiddleware):
    """Add basic headers and a per-client rolling-window request limit."""

    def __init__(self, app, limit: int | None = None) -> None:
        super().__init__(app)
        self.limit = limit or _limit()
        self.requests: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next) -> Response:
        now = monotonic()
        client = request.client.host if request.client else "unknown"
        window = self.requests[client]
        while window and now - window[0] >= 60:
            window.popleft()
        if len(window) >= self.limit:
            response = JSONResponse(
                {"detail": "Rate limit exceeded. Try again later."},
                status_code=429,
                headers={"Retry-After": "60"},
            )
        else:
            window.append(now)
            response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
