import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Dummy key for tests; no real Groq API call is made.
# os.environ["GROQ_API_KEY"] = "test-api-key"

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_empty_question():
    response = client.post(
        "/ask",
        json={
            "question": "",
            "session_id": "test-session"
        }
    )
    assert response.status_code == 422


def test_missing_session_id():
    response = client.post(
        "/ask",
        json={
            "question": "How many times can a payment be retried?"
        }
    )
    assert response.status_code == 422


def test_ask_payment_retries():
    response = client.post(
        "/ask",
        json={
            "question": "How many times can a payment be retried?",
            "session_id": "pytest-session-1"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert "Three times" in data["answer"]
    assert "sample_engineering.txt" in data["sources"]
    assert data["valid"] is True


def test_ask_followup_question():
    session_id = "pytest-followup-session"

    first = client.post(
        "/ask",
        json={
            "question": "How many times can a payment be retried?",
            "session_id": session_id
        }
    )

    assert first.status_code == 200

    second = client.post(
        "/ask",
        json={
            "question": "What happens after that?",
            "session_id": session_id
        }
    )

    assert second.status_code == 200

    data = second.json()

    assert "FAILED" in data["answer"]
    assert data["valid"] is True


def test_ask_rate_limit():
    from backend.main import limiter

    # Temporarily apply a very small limit
    limiter.reset()

    responses = []

    for i in range(12):
        response = client.post(
            "/ask",
            json={
                "question": "",
                "session_id": "rate-limit-test"
            }
        )
        responses.append(response.status_code)

    print("Response codes:", responses)

