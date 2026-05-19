# RF Jamming Mitigator for Drone

## Overview
A prototype drone mesh simulation with adversarial RF jamming mitigation, CNN-based threat classification, and RL-based mitigation recommendations.

## What changed
- Backend now runs a simulation loop and broadcasts state via WebSocket
- Added structured command validation for jammer and mitigation actions
- Integrated CNN threat prediction logic for live threat labeling
- Added RL recommendation support for channel mitigation
- Improved dashboard UX to display predicted threat and apply a recommended channel

## Run the system
1. Open a terminal in the project root
2. Install dependencies:
   ```powershell
   c:/python314/python.exe -m pip install -r requirements.txt
   ```
3. Start the API and dashboard:
   ```powershell
   c:/python314/python.exe api\main.py
   ```
4. Open the UI:
   - `http://127.0.0.1:8001/`

## Endpoints
- `GET /` → Dashboard UI
- `GET /health` → Health check
- `GET /state` → Current simulation state
- `WS /ws` → WebSocket updates and controls

## Notes
- The CNN detector and DQN agent will try to load weights from `models/weights/`
- If weights are unavailable, the system still runs with simulated data
- The dashboard now shows a recommended mitigation channel when a threat is detected
