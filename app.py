import os
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("VitalHealthOS")

# Try to import Google GenAI or Generative AI
GEMINI_CLIENT_AVAILABLE = False
try:
    from google import genai
    from google.genai import types
    GEMINI_CLIENT_AVAILABLE = True
    logger.info("google-genai SDK successfully imported.")
except ImportError:
    try:
        import google.generativeai as genai_legacy
        GEMINI_CLIENT_AVAILABLE = True
        logger.info("google-generativeai (legacy) SDK successfully imported.")
    except ImportError:
        logger.warning("No Google Generative AI SDK found. Falling back to Mock Engine.")

app = FastAPI(title="Vital Health OS - AI-Powered Assistant")

DATA_FILE = "data.json"

# Default schema and initial data helper
def get_initial_data() -> Dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    two_days_ago = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")

    return {
        "profile": {
            "name": "Jane Doe",
            "age": 32,
            "gender": "Female",
            "height": 168,  # cm
            "weight": 65.4, # kg
        },
        "goals": {
            "target_steps": 10000,
            "target_sleep": 8.0,
            "target_water": 2500, # ml
            "target_calories": 2000,
            "target_weight": 60.0,
        },
        "metrics": [
            # Two days ago
            {
                "date": two_days_ago,
                "steps": 8540,
                "sleep": 7.2,
                "water": 1800,
                "calories": 1950,
                "weight": 65.8,
                "heart_rate": 72,
                "blood_pressure": "118/79"
            },
            # Yesterday
            {
                "date": yesterday,
                "steps": 11200,
                "sleep": 8.1,
                "water": 2600,
                "calories": 1820,
                "weight": 65.5,
                "heart_rate": 68,
                "blood_pressure": "115/76"
            },
            # Today
            {
                "date": today,
                "steps": 4500,
                "sleep": 6.8,
                "water": 1200,
                "calories": 950,
                "weight": 65.4,
                "heart_rate": 70,
                "blood_pressure": "120/80"
            }
        ],
        "meals": [
            {
                "date": today,
                "time": "08:30",
                "name": "Avocado Toast & Boiled Eggs",
                "calories": 420,
                "protein": 18,
                "carbs": 32,
                "fats": 22
            },
            {
                "date": today,
                "time": "13:15",
                "name": "Grilled Chicken Caesar Salad",
                "calories": 530,
                "protein": 38,
                "carbs": 15,
                "fats": 35
            }
        ],
        "chats": [
            {
                "role": "assistant",
                "content": "Hello! I am your Vital Health AI Assistant. How can I help you today? You can ask me about wellness tips, nutrition analysis, workout recommendations, or log your meals!"
            }
        ]
    }

def load_data() -> Dict[str, Any]:
    if not os.path.exists(DATA_FILE):
        data = get_initial_data()
        save_data(data)
        return data
    try:
        with open(DATA_FILE, "r") as f:
            data = json.load(f)
            # Basic validation
            for key in ["profile", "goals", "metrics", "meals", "chats"]:
                if key not in data:
                    data[key] = get_initial_data()[key]
            return data
    except Exception as e:
        logger.error(f"Error loading data file: {e}. Resetting to defaults.")
        return get_initial_data()

def save_data(data: Dict[str, Any]):
    try:
        with open(DATA_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.error(f"Error saving data file: {e}")

# Models
class ProfileUpdate(BaseModel):
    name: str
    age: int
    gender: str
    height: float
    weight: float

class GoalsUpdate(BaseModel):
    target_steps: int
    target_sleep: float
    target_water: int
    target_calories: int
    target_weight: float

class MetricLog(BaseModel):
    date: Optional[str] = None # Defaults to today
    steps: Optional[int] = None
    sleep: Optional[float] = None
    water: Optional[int] = None
    calories: Optional[int] = None
    weight: Optional[float] = None
    heart_rate: Optional[int] = None
    blood_pressure: Optional[str] = None

class MealLog(BaseModel):
    name: str
    calories: int
    protein: int
    carbs: int
    fats: int
    time: Optional[str] = None

class ChatQuery(BaseModel):
    message: str
    api_key: Optional[str] = None

class AssessmentQuery(BaseModel):
    symptoms: str
    duration: str
    severity: str
    age: int
    gender: str
    active_level: str
    additional_notes: Optional[str] = None
    api_key: Optional[str] = None

class MealAnalysisQuery(BaseModel):
    meal_description: str
    api_key: Optional[str] = None

# Mock AI Response Engine
def get_mock_chat_response(query: str) -> str:
    query_lower = query.lower()

    if "hello" in query_lower or "hi" in query_lower:
        return ("Hi there! I'm your Vital Health AI Assistant. I can help track your daily vitals, "
                "analyze your nutrition, suggest personalized exercise routines, or answer "
                "any general health and wellness questions. What's on your mind today?")

    if "symptom" in query_lower or "sick" in query_lower or "pain" in query_lower or "hurt" in query_lower:
        return ("I can certainly help you understand health symptoms, but please remember I am an AI, not a doctor. "
                "For a thorough analysis, you can use our **Symptom Assessment** tool in the other tab. "
                "In general, if you're experiencing pain or unusual symptoms, it's highly recommended to: \n"
                "1. Track when the symptom started and what makes it better/worse.\n"
                "2. Rest, hydrate, and avoid heavy strain.\n"
                "3. Consult a healthcare professional if the severity increases or if you experience dizziness, shortness of breath, or chest discomfort.")

    if "diet" in query_lower or "meal" in query_lower or "eat" in query_lower or "protein" in query_lower:
        return ("A balanced diet is the cornerstone of vitality! To support active energy and recovery:\n"
                "- **Protein**: Focus on lean sources like chicken breast, fish, tofu, eggs, and legumes.\n"
                "- **Hydration**: Drink plenty of water (your current target is 2.5L).\n"
                "- **Complex Carbs**: Fuel your brain and body with oats, sweet potatoes, and quinoa.\n"
                "- **Healthy Fats**: Incorporate avocados, nuts, seeds, and extra virgin olive oil.\n"
                "If you want to log what you just ate, use our **AI Nutrition Analyzer** below to extract nutrients instantly!")

    if "exercise" in query_lower or "workout" in query_lower or "gym" in query_lower or "fitness" in query_lower:
        return ("Excellent job focusing on movement! Depending on your fitness level, a weekly structure like this is highly effective:\n"
                "1. **Cardiovascular Training**: 150 minutes of moderate-intensity cardio (like brisk walking, jogging, or cycling) per week.\n"
                "2. **Strength Training**: 2 to 3 days focusing on full-body functional movements (squats, lunges, push-ups, rows).\n"
                "3. **Mobility and Core**: 10 minutes daily of dynamic stretching and core stability (planks, bird-dogs).\n"
                "Be sure to log your active steps on the Dashboard to watch your progress toward your target!")

    if "sleep" in query_lower or "tired" in query_lower or "insomnia" in query_lower:
        return ("Quality sleep is crucial for metabolic, mental, and physical health. If you are struggling to reach your target sleep hours:\n"
                "- **Set a consistent schedule**: Wake up and sleep at the same time daily, even on weekends.\n"
                "- **Optimize sleep hygiene**: Keep your bedroom quiet, dark, and cool (around 65°F / 18°C).\n"
                "- **Limit blue light**: Avoid smartphones and screens for at least 1 hour before bed.\n"
                "- **Avoid late stimulants**: No caffeine within 8 hours of bedtime, and limit heavy meals close to sleep.")

    # Default robust general response
    return (f"That's a great question about health and wellness! Regarding '{query}', standard healthcare guidelines emphasize the importance of consistent hydration, a diet rich in whole foods, getting 7-9 hours of restful sleep, and performing regular moderate physical activity.\n\n"
            "If you want a highly customized assessment or meal analysis, try our dedicated tools or provide your Gemini API Key in the settings for real-time generative intelligence!")

def get_mock_assessment_report(q: AssessmentQuery) -> str:
    return f"""### VITAL HEALTH OS - AI SYMPTOM ASSESSMENT REPORT
**Generated on**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Patient Profile**: {q.age}-year-old {q.gender} | Activity Level: {q.active_level}

---

#### 1. Symptom Overview
- **Primary Complaint**: {q.symptoms}
- **Reported Duration**: {q.duration}
- **Perceived Severity**: {q.severity.upper()}

#### 2. Clinical Considerations & Analysis (AI Estimation)
The reported symptom ("{q.symptoms}") of {q.severity} severity persisting for {q.duration} indicates a potential physiological response that warrants tracking.
- **Potential Causes**: Often, symptoms like these are associated with mild physical strain, minor immune activation, or fatigue. Given your "{q.active_level}" lifestyle, environmental changes or physical recovery requirements could also play a key role.
- **Severity Flag**: Your report is classified as **{q.severity.upper()}**.
  - *If mild/moderate*: Keep a journal of symptom frequency, rest, and hydrate.
  - *If severe*: Please schedule an appointment with your family physician.

#### 3. Tailored Lifestyle Recommendations
- **Hydration**: Increase fluid intake to support immune function and lymphatic clearance. Aim for 2.5 - 3.0 liters of filtered water daily.
- **Nutrition**: Emphasize anti-inflammatory whole foods (citrus fruits, leafy greens, berries, ginger, and turmeric). Avoid heavily processed sugars.
- **Rest & Recovery**: Ensure 8+ hours of uninterrupted sleep. Avoid high-intensity workouts until symptoms alleviate.

---
**⚠️ MEDICAL DISCLAIMER**: This assessment is generated by an artificial intelligence platform for informational and educational purposes only. It does NOT constitute medical advice, diagnosis, or treatment. Always consult with a licensed healthcare professional or seek emergency medical services if you experience severe symptoms, chest pain, difficulty breathing, or sudden numbness."""

def get_mock_meal_analysis(desc: str) -> Dict[str, Any]:
    # Parse description to return realistic estimate
    desc_lower = desc.lower()
    calories = 350
    protein = 15
    carbs = 30
    fats = 12
    name = desc.strip()

    if "egg" in desc_lower or "omelet" in desc_lower:
        calories += 150
        protein += 12
        fats += 10
    if "chicken" in desc_lower or "breast" in desc_lower or "meat" in desc_lower:
        calories += 250
        protein += 25
        fats += 8
    if "bread" in desc_lower or "toast" in desc_lower or "sandwich" in desc_lower:
        calories += 120
        carbs += 22
        protein += 4
    if "salad" in desc_lower or "lettuce" in desc_lower:
        calories += 80
        carbs += 8
        fats += 5
    if "smoothie" in desc_lower or "shake" in desc_lower:
        calories += 220
        carbs += 35
        protein += 10
        fats += 2

    return {
        "name": name,
        "calories": calories,
        "protein": protein,
        "carbs": carbs,
        "fats": fats
    }

# Actual Gemini API Integration Helper
def call_gemini_api(prompt: str, api_key: Optional[str] = None, json_format: bool = False) -> str:
    # Look for API Key in setting request first, then environment variable
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("No Gemini API key provided.")

    if not GEMINI_CLIENT_AVAILABLE:
        raise RuntimeError("Gemini SDK is not available.")

    try:
        # We first check google-genai
        if 'genai' in globals() and hasattr(genai, 'Client'):
            client = genai.Client(api_key=key)
            if json_format:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )
            else:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt
                )
            return response.text
        # Fallback to legacy google-generativeai
        elif 'genai_legacy' in globals():
            genai_legacy.configure(api_key=key)
            model = genai_legacy.GenerativeModel('gemini-2.5-flash')
            response = model.generate_content(prompt)
            return response.text
        else:
            raise RuntimeError("Generative AI client library not initialized.")
    except Exception as e:
        logger.error(f"Gemini API call failed: {e}")
        raise e

# --- FastAPI Endpoints ---

@app.get("/api/data")
async def get_all_data():
    return load_data()

@app.post("/api/profile")
async def update_profile(profile: ProfileUpdate):
    data = load_data()
    data["profile"] = profile.model_dump()
    save_data(data)
    return {"status": "success", "profile": data["profile"]}

@app.post("/api/goals")
async def update_goals(goals: GoalsUpdate):
    data = load_data()
    data["goals"] = goals.model_dump()
    save_data(data)
    return {"status": "success", "goals": data["goals"]}

@app.post("/api/metrics")
async def log_metrics(metric: MetricLog):
    data = load_data()
    date_str = metric.date or datetime.now().strftime("%Y-%m-%d")

    # Check if entry for date already exists
    exists = False
    for item in data["metrics"]:
        if item["date"] == date_str:
            # Update present fields
            for key, val in metric.model_dump(exclude_unset=True).items():
                if val is not None and key != "date":
                    item[key] = val
            exists = True
            break

    if not exists:
        # Create fresh entry, filling default blanks
        new_item = {
            "date": date_str,
            "steps": metric.steps or 0,
            "sleep": metric.sleep or 0.0,
            "water": metric.water or 0,
            "calories": metric.calories or 0,
            "weight": metric.weight or (data["metrics"][-1]["weight"] if data["metrics"] else 70.0),
            "heart_rate": metric.heart_rate or 72,
            "blood_pressure": metric.blood_pressure or "120/80"
        }
        data["metrics"].append(new_item)

    # Sort metrics by date to ensure chart displays in order
    data["metrics"].sort(key=lambda x: x["date"])

    # Sync modern profile weight with logged metric if logging for today
    if date_str == datetime.now().strftime("%Y-%m-%d") and metric.weight is not None:
        data["profile"]["weight"] = metric.weight

    save_data(data)
    return {"status": "success", "metrics": data["metrics"]}

@app.delete("/api/metrics/{date_str}")
async def delete_metric(date_str: str):
    data = load_data()
    data["metrics"] = [item for item in data["metrics"] if item["date"] != date_str]
    save_data(data)
    return {"status": "success", "metrics": data["metrics"]}

@app.post("/api/meals")
async def log_meal(meal: MealLog):
    data = load_data()
    today_str = datetime.now().strftime("%Y-%m-%d")
    time_str = meal.time or datetime.now().strftime("%H:%M")

    meal_dict = meal.model_dump()
    meal_dict["date"] = today_str
    meal_dict["time"] = time_str
    data["meals"].append(meal_dict)

    # Automatically add to logged calories for today
    today_metric = None
    for item in data["metrics"]:
        if item["date"] == today_str:
            today_metric = item
            break

    if today_metric:
        today_metric["calories"] = (today_metric.get("calories") or 0) + meal.calories
    else:
        new_metric = {
            "date": today_str,
            "steps": 0,
            "sleep": 0.0,
            "water": 0,
            "calories": meal.calories,
            "weight": data["profile"]["weight"],
            "heart_rate": 70,
            "blood_pressure": "120/80"
        }
        data["metrics"].append(new_metric)

    save_data(data)
    return {"status": "success", "meals": data["meals"]}

@app.delete("/api/meals/{index}")
async def delete_meal(index: int):
    data = load_data()
    if 0 <= index < len(data["meals"]):
        deleted = data["meals"].pop(index)
        # Deduct deleted meal calories if it's logged for today
        today_str = datetime.now().strftime("%Y-%m-%d")
        if deleted.get("date") == today_str:
            for item in data["metrics"]:
                if item["date"] == today_str:
                    item["calories"] = max(0, (item.get("calories") or 0) - deleted.get("calories", 0))
                    break
        save_data(data)
        return {"status": "success", "meals": data["meals"]}
    raise HTTPException(status_code=400, detail="Invalid meal index.")

@app.post("/api/chat")
async def chat_endpoint(query: ChatQuery):
    data = load_data()

    # Save user message
    data["chats"].append({"role": "user", "content": query.message})

    # Build prompt with health context
    context = (f"You are the Vital Health OS Assistant. Patient profile: "
               f"Age {data['profile']['age']}, Gender {data['profile']['gender']}, "
               f"Height {data['profile']['height']}cm, Weight {data['profile']['weight']}kg. "
               f"Provide concise, supportive, actionable health advice. If relevant, "
               f"remind them that you are an AI assistant and they should consult a physician.")

    prompt = f"{context}\n\nUser Question: {query.message}"

    try:
        response_text = call_gemini_api(prompt, query.api_key)
        logger.info("Successfully received Gemini Chat response.")
    except Exception as e:
        logger.warning(f"Using Mock Chat Response as fallback: {e}")
        response_text = get_mock_chat_response(query.message)

    data["chats"].append({"role": "assistant", "content": response_text})

    # Keep chat history size under control
    if len(data["chats"]) > 30:
        data["chats"] = [data["chats"][0]] + data["chats"][-20:]

    save_data(data)
    return {"status": "success", "response": response_text, "chats": data["chats"]}

@app.post("/api/assessment")
async def assessment_endpoint(q: AssessmentQuery):
    prompt = (f"Perform a professional-grade health assessment report. "
              f"Symptoms: {q.symptoms}. Duration: {q.duration}. Severity: {q.severity}. "
              f"Patient Profile: {q.age}-year-old {q.gender}, lifestyle activity: {q.active_level}. "
              f"Notes: {q.additional_notes or 'None'}. "
              f"Generate a beautiful markdown report with sections: "
              f"1. Symptom Analysis, 2. Potential Causes, 3. Lifestyle & Diet Advice, 4. Clinical Severity Flag, "
              f"and a bold Medical Disclaimer stating you are an AI platform and they must see a medical provider.")

    try:
        report_text = call_gemini_api(prompt, q.api_key)
        logger.info("Successfully received Gemini Assessment report.")
    except Exception as e:
        logger.warning(f"Using Mock Assessment Report as fallback: {e}")
        report_text = get_mock_assessment_report(q)

    return {"status": "success", "report": report_text}

@app.post("/api/nutrition/analyze")
async def nutrition_analyze_endpoint(q: MealAnalysisQuery):
    prompt = (f"Analyze this meal description and return details strictly as a raw JSON object with keys: "
              f"'name', 'calories', 'protein', 'carbs', 'fats'. "
              f"Meal: \"{q.meal_description}\". "
              f"Do NOT include markdown formatting or backticks around the JSON.")

    try:
        raw_json = call_gemini_api(prompt, q.api_key, json_format=True)
        # Attempt to sanitize json markdown if LLM disobeyed
        cleaned_json = raw_json.strip()
        if cleaned_json.startswith("```json"):
            cleaned_json = cleaned_json[7:]
        if cleaned_json.endswith("```"):
            cleaned_json = cleaned_json[:-3]
        cleaned_json = cleaned_json.strip()

        meal_data = json.loads(cleaned_json)
        logger.info("Successfully received and parsed Gemini Meal Analysis.")
    except Exception as e:
        logger.warning(f"Using Mock Meal Analysis as fallback: {e}")
        meal_data = get_mock_meal_analysis(q.meal_description)

    return {"status": "success", "meal": meal_data}

@app.post("/api/reset")
async def reset_data():
    data = get_initial_data()
    save_data(data)
    return {"status": "success", "data": data}

# Catch-all to serve index.html for root path or single page app routes
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    if os.path.exists("index.html"):
        with open("index.html", "r") as f:
            return f.read()
    return "<h3>Frontend index.html file not found. Run building step first.</h3>"

# If a static folder exists, serve it
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
