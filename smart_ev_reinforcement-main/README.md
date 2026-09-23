# Smart EV Reinforcement Learning

A full-stack Electric Vehicle route and charging optimization project using the existing Gymnasium environment, PPO/DQN agents and non-RL baselines.

## Stack
- **Frontend:** HTML, CSS, JavaScript, Chart.js, SVG
- **Backend:** Python, FastAPI, Uvicorn
- **AI:** Reinforcement Learning with Stable-Baselines3 (PPO, DQN)
- **Environment:** Gymnasium + NetworkX
- **Visualization:** SVG/Chart.js
- **No React / Node.js / Flask / Streamlit required**

## Algorithms
- PPO
- DQN
- Shortest Path
- Nearest Charger
- Rule Based

## Project structure
```text
smart_ev_reinforcement-main/
├── agents/              # PPO/DQN training, evaluation and rollout
├── baselines/           # non-RL route strategies
├── backend/             # FastAPI API + services
├── environment/         # Gymnasium EV environment, rewards, charging, graph
├── frontend/            # HTML/CSS/JS dashboard
├── models/              # trained PPO/DQN models
├── visualization/       # reusable vehicle rendering utilities
├── tests/               # environment tests
├── config.yaml          # environment and training configuration
├── app.py               # FastAPI launcher
└── requirements.txt
```

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8000**

Swagger API: **http://127.0.0.1:8000/docs**

## Important
The dashboard uses the real project rollout functions. Metrics, SOC, rewards, penalties and route events are produced by the actual environment/model execution; the frontend does not fabricate simulation results.

The training page launches the existing `agents/train_ppo.py` and `agents/train_dqn.py` scripts. Training hyperparameters remain controlled by `config.yaml`.
