
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address


# Create an isolated test application
rate_limit_app = FastAPI()

test_limiter = Limiter(
    key_func=get_remote_address
)

rate_limit_app.state.limiter = test_limiter

rate_limit_app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)


# Create a test endpoint with a limit of 2 requests/minute
@rate_limit_app.get("/limited")
@test_limiter.limit("2/minute")
def limited_endpoint(request: Request):
    return {"message": "Request successful"}


client = TestClient(rate_limit_app)


def test_rate_limiting():
    first = client.get("/limited")
    second = client.get("/limited")
    third = client.get("/limited")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
