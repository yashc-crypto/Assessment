import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import app

client = TestClient(app, raise_server_exceptions=False)
VALID = '{"category":"billing","priority":"high","reply":"Please share your order ID."}'


@patch("app.complete", return_value=VALID)
class Tests(unittest.TestCase):
    def setUp(self):
        retrieval = patch("app.retrieve", return_value=[{
            "document": "Refund_Policy.pdf", "page": 1,
            "text": "For a duplicate charge, ask for the order ID."
        }])
        self.retrieve = retrieval.start()
        self.addCleanup(retrieval.stop)

    def test_success(self, complete):
        response = client.post("/triage", json={"message": "Charged twice"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["category"], "billing")
        complete.assert_called_once()

    def test_blank(self, complete):
        response = client.post("/triage", json={"message": "   "})
        self.assertEqual(response.status_code, 422)
        complete.assert_not_called()

    def test_bad_output(self, complete):
        complete.return_value = '{}'
        response = client.post("/triage", json={"message": "Where is my order?"})
        self.assertEqual(response.status_code, 502)
