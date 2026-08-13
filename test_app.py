import os
import json
import unittest
from fastapi.testclient import TestClient
from app import app, DATA_FILE, get_initial_data

class TestVitalHealthOS(unittest.TestCase):
    def setUp(self):
        # Ensure we start with a clean sandboxed database path
        if os.path.exists(DATA_FILE):
            os.remove(DATA_FILE)
        self.client = TestClient(app)

    def tearDown(self):
        # Clean up database file after test execution
        if os.path.exists(DATA_FILE):
            os.remove(DATA_FILE)

    def test_get_all_data(self):
        response = self.client.get("/api/data")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("profile", data)
        self.assertIn("goals", data)
        self.assertIn("metrics", data)
        self.assertIn("meals", data)
        self.assertIn("chats", data)
        self.assertEqual(data["profile"]["name"], "Jane Doe")

    def test_update_profile(self):
        payload = {
            "name": "Alex Mercer",
            "age": 28,
            "gender": "Male",
            "height": 182.5,
            "weight": 78.2
        }
        response = self.client.post("/api/profile", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["profile"]["name"], "Alex Mercer")
        self.assertEqual(data["profile"]["height"], 182.5)

    def test_update_goals(self):
        payload = {
            "target_steps": 12000,
            "target_sleep": 7.5,
            "target_water": 3000,
            "target_calories": 2500,
            "target_weight": 75.0
        }
        response = self.client.post("/api/goals", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["goals"]["target_steps"], 12000)
        self.assertEqual(data["goals"]["target_water"], 3000)

    def test_log_metrics_today(self):
        payload = {
            "steps": 6000,
            "sleep": 7.0,
            "water": 1500,
            "weight": 65.2,
            "heart_rate": 74,
            "blood_pressure": "118/78"
        }
        response = self.client.post("/api/metrics", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")

        # Verify that today's entry was created
        metrics = data["metrics"]
        self.assertTrue(len(metrics) >= 1)
        today_metric = metrics[-1]
        self.assertEqual(today_metric["steps"], 6000)
        self.assertEqual(today_metric["sleep"], 7.0)

    def test_delete_metric(self):
        # First log a metric for a specific historical date
        payload = {
            "date": "2026-05-10",
            "steps": 15000,
            "sleep": 8.5,
            "water": 4000,
            "weight": 65.0,
            "heart_rate": 60,
            "blood_pressure": "110/70"
        }
        self.client.post("/api/metrics", json=payload)

        # Delete that metric
        response = self.client.delete("/api/metrics/2026-05-10")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        # Verify that historical date no longer exists in metrics list
        dates = [item["date"] for item in data["metrics"]]
        self.assertNotIn("2026-05-10", dates)

    def test_log_meal(self):
        payload = {
            "name": "Grilled Salmon and Steamed Asparagus",
            "calories": 480,
            "protein": 42,
            "carbs": 12,
            "fats": 18
        }
        response = self.client.post("/api/meals", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")

        # Verify the meal is appended to user meals list
        meals = data["meals"]
        self.assertTrue(len(meals) >= 1)
        self.assertEqual(meals[-1]["name"], "Grilled Salmon and Steamed Asparagus")
        self.assertEqual(meals[-1]["protein"], 42)

    def test_delete_meal(self):
        # Post a meal
        payload = {
            "name": "Snack Bar",
            "calories": 150,
            "protein": 10,
            "carbs": 20,
            "fats": 5
        }
        self.client.post("/api/meals", json=payload)

        # Delete the meal (index 0 or last index)
        response = self.client.get("/api/data")
        initial_count = len(response.json()["meals"])

        delete_response = self.client.delete(f"/api/meals/{initial_count - 1}")
        self.assertEqual(delete_response.status_code, 200)
        self.assertEqual(len(delete_response.json()["meals"]), initial_count - 1)

    def test_chat_assistant_mock_fallback(self):
        payload = {
            "message": "Give me exercises for building strength"
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("response", data)
        self.assertIn("strength", data["response"].lower() + data["response"])

    def test_assessment_mock_fallback(self):
        payload = {
            "symptoms": "Throat scratchiness and frequent sneezing",
            "duration": "2 days",
            "severity": "mild",
            "age": 32,
            "gender": "Female",
            "active_level": "Moderately Active"
        }
        response = self.client.post("/api/assessment", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("report", data)
        self.assertIn("DISCLAIMER", data["report"])

    def test_nutrition_analyze_mock_fallback(self):
        payload = {
            "meal_description": "2 scrambled eggs and a banana"
        }
        response = self.client.post("/api/nutrition/analyze", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("meal", data)
        self.assertIn("calories", data["meal"])
        self.assertIn("protein", data["meal"])

    def test_reset_data(self):
        # Update name
        self.client.post("/api/profile", json={
            "name": "Different Name", "age": 40, "gender": "Other", "height": 170.0, "weight": 75.0
        })

        # Reset
        response = self.client.post("/api/reset")
        self.assertEqual(response.status_code, 200)

        # Verify default name has restored
        self.assertEqual(response.json()["data"]["profile"]["name"], "Jane Doe")

if __name__ == "__main__":
    unittest.main()
