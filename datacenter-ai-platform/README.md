# AetherDC — AI Data Center Energy & Thermal Orchestrator

Modern multi-agent AI dashboard integrating the three existing models from `projet-dm` (`CNN`, `LSTM`, `Random Forest`) behind a **Central LLM Orchestrator** and an interactive **AI Chatbot**.

## Architecture

- **Backend (`backend/`)**: FastAPI server exposing `/api/dashboard`, `/api/scenarios/simulate`, `/api/agents/{cnn,lstm,random-forest}`, `/api/models/info`, and `/api/chat`.
  - **Adapters (`backend/adapters/`)**: Connect the existing `OptimizedThermalCNN` (`best_optimized_thermal_cnn.pth`), `LSTM` workload forecaster (`lstm_model.py`), and `RandomForestRegressor` HVAC optimizer (`notebookba711cdf6b.ipynb`) without modifying the original repository.
  - **Central LLM Orchestrator (`backend/orchestrator/llm_orchestrator.py`)**: Synthesizes all 3 agents, detects inter-agent conflicts, prioritizes ASHRAE TC 9.9 thermal safety, generates energy-saving recommendations, and powers the chatbot. Includes an automatic deterministic reasoning fallback when no LLM API key is configured.
- **Frontend (`frontend/`)**: React + Vite + Tailwind CSS + Recharts dark-theme dashboard with 9 pages:
  1. Main Dashboard
  2. Data Center Monitor (+ Scenario Simulator)
  3. Thermal CNN (16×16 Heatmap + ASHRAE Probabilities)
  4. CPU Workload LSTM (Time-Series + Multi-Step Forecast)
  5. HVAC Random Forest (Interactive Chiller/AHU Optimizer)
  6. AI Agents Overview
  7. AI Recommendations & Conflict Arbitration
  8. AI Chatbot
  9. Data & Model Information

## Running Locally

### 1. Configure Environment (Optional for Live LLM)
```powershell
cd backend
copy .env.example .env
# Edit .env to add OPENAI_API_KEY or GEMINI_API_KEY (optional; fallback engine works out-of-the-box)
```

### 2. Start the Backend (Terminal 1)
```powershell
cd C:\Users\HP\.gemini\antigravity\scratch\datacenter-ai-platform\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Start the Frontend (Terminal 2)
```powershell
cd C:\Users\HP\.gemini\antigravity\scratch\datacenter-ai-platform\frontend
npm run dev
```

Open `http://localhost:5173` in your browser.
