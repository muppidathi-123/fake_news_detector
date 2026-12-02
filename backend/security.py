"""Small-process API protections for local and single-instance deployments."""

from collections import defaultdict, deque
import os
from time import monotonic, time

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
        self.redis = None
        redis_url = os.getenv("REDIS_URL", "").strip()
        if redis_url:
            try:
                import redis.asyncio as redis_async

                self.redis = redis_async.from_url(redis_url, decode_responses=True)
            except ImportError:
                self.redis = None

    async def _allowed(self, client: str, now: float) -> bool:
        if self.redis is not None:
            try:
                bucket = int(time() // 60)
                key = f"news-signal:rate:{client}:{bucket}"
                count = await self.redis.incr(key)
                if count == 1:
                    await self.redis.expire(key, 61)
                return count <= self.limit
            except Exception:
                # A cache outage must not take the API down; use local fallback.
                self.redis = None
        window = self.requests[client]
        while window and now - window[0] >= 60:
            window.popleft()
        if len(window) >= self.limit:
            return False
        window.append(now)
        return True

    async def dispatch(self, request: Request, call_next) -> Response:
        now = monotonic()
        client = request.client.host if request.client else "unknown"
        if not await self._allowed(client, now):
            response = JSONResponse(
                {"detail": "Rate limit exceeded. Try again later."},
                status_code=429,
                headers={"Retry-After": "60"},
            )
        else:
            response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
