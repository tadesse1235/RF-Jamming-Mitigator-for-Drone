import sys
import os
import asyncio
import json
import logging
from typing import Optional, Literal
from datetime import datetime

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.detection.cnn_model import JammingDetectorCNN
from models.mitigation.dqn_agent import DQNAgent
from simulation.simulator import DroneNetworkSimulator

logging.basicConfig(level=logging.INFO)

class JammerCommand(BaseModel):
    action: Literal["set_jammer"]
    jammer_type: int = Field(..., ge=0, le=3)

class MitigationCommand(BaseModel):
    action: Literal["mitigate"]
    drone_id: int = Field(..., ge=0)
    channel: int = Field(..., ge=0)

class PowerCommand(BaseModel):
    action: Literal["adjust_power"]
    drone_id: int = Field(..., ge=0)
    power_dbm: float = Field(..., gt=0)

class EmergencyCommand(BaseModel):
    action: Literal["emergency_return"]
    drone_id: Optional[int] = Field(None, ge=0)

class HardwareConfig(BaseModel):
    terrain_type: Literal["open", "urban", "forest"] = "open"
    obstacle_density: float = Field(0.12, ge=0.0, le=1.0)
    rain_intensity: float = Field(0.0, ge=0.0, le=1.0)
    multipath_factor: float = Field(0.18, ge=0.0, le=1.0)
    command_latency_ms: int = Field(120, ge=0)
    telemetry_delay_ms: int = Field(75, ge=0)

class TelemetryFrame(BaseModel):
    action: Literal["telemetry"]
    drone_id: int = Field(..., ge=0)
    timestamp: float
    x: float
    y: float
    altitude: float
    velocity: float
    battery: float
    channel: int = Field(..., ge=0)
    power_dbm: float
    signal_quality: float
    gps_drift: float
    imu_drift: float
    anomaly_score: float
    secure_link: bool

app = FastAPI(title="Adversarial RF Jamming Mitigator API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/dashboard", StaticFiles(directory="dashboard"), name="dashboard")

# Initialize global simulator and models
sim = DroneNetworkSimulator()

torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cnn_detector = JammingDetectorCNN()
cnn_weights_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'weights', 'cnn_detector.pth'))
cnn_weights_loaded = False
if os.path.exists(cnn_weights_path):
    try:
        cnn_detector.load_state_dict(torch.load(cnn_weights_path, map_location=torch_device))
        cnn_weights_loaded = True
        logging.info("Loaded CNN detector weights from %s", cnn_weights_path)
    except Exception as exc:
        logging.warning("Failed to load CNN weights: %s", exc)
cnn_detector.to(torch_device)
cnn_detector.eval()

AUTH_TOKEN = os.environ.get("DRONE_SIM_AUTH_TOKEN", "devtoken123")

rl_agent = DQNAgent(state_size=sim.num_channels, action_size=sim.num_channels)
agent_weights_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'weights', 'dqn_agent.pth'))
if os.path.exists(agent_weights_path):
    if rl_agent.load(agent_weights_path):
        logging.info("Loaded RL agent weights from %s", agent_weights_path)
    else:
        logging.warning("RL agent weights file exists but failed to load")

recommendation_history = []

# Websocket manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                self.disconnect(connection)

manager = ConnectionManager()

@app.get("/")
async def get_dashboard():
    with open(os.path.join(os.path.dirname(__file__), '..', 'dashboard', 'index.html'), 'r', encoding='utf-8') as f:
        return HTMLResponse(content=f.read())

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/state")
async def get_state():
    return get_publish_state()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            payload = await websocket.receive_text()
            message = json.loads(payload)
            authenticate_message(message)
            action = message.get("action")

            if action == "set_jammer":
                command = JammerCommand(**message)
                sim.set_jammer(command.jammer_type)
                logging.info("Jammer set to %s", command.jammer_type)
            elif action == "mitigate":
                command = MitigationCommand(**message)
                if command.drone_id not in sim.drones:
                    raise ValueError(f"Invalid drone_id: {command.drone_id}")
                if command.channel >= sim.num_channels:
                    raise ValueError(f"Channel {command.channel} is outside available range")
                sim.apply_mitigation(command.drone_id, command.channel)
                logging.info("Applied mitigation to drone %s channel %s", command.drone_id, command.channel)
            elif action == "adjust_power":
                command = PowerCommand(**message)
                if command.drone_id not in sim.drones:
                    raise ValueError(f"Invalid drone_id: {command.drone_id}")
                sim.apply_mitigation(command.drone_id, power_dbm=command.power_dbm)
                logging.info("Adjusted power for drone %s to %s dBm", command.drone_id, command.power_dbm)
            elif action == "telemetry":
                telemetry = TelemetryFrame(**message)
                sim.receive_telemetry(telemetry.dict())
                logging.info("Received telemetry for drone %s", telemetry.drone_id)
            elif action == "emergency_return":
                command = EmergencyCommand(**message)
                sim.emergency_return_home(command.drone_id)
                logging.warning("Emergency return triggered for drone %s", command.drone_id)
            else:
                raise ValueError("Unsupported action")
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as exc:
        await websocket.send_text(json.dumps({"error": str(exc)}))

@app.post("/hardware/config")
async def set_hardware_config(config: HardwareConfig, auth_token: str):
    validate_auth_token(auth_token)
    update_environment(config)
    return {
        "status": "ok",
        "environment": {
            "terrain_type": sim.environment.terrain_type,
            "obstacle_density": sim.environment.obstacle_density,
            "rain_intensity": sim.environment.rain_intensity,
            "multipath_factor": sim.environment.multipath_factor
        },
        "command_latency_ms": sim.command_latency_ms,
        "telemetry_delay_ms": sim.telemetry_delay_ms
    }

@app.post("/command")
async def send_control_command(message: dict, auth_token: str):
    validate_auth_token(auth_token)
    action = message.get("action")
    if action == "set_jammer":
        command = JammerCommand(**message)
        sim.set_jammer(command.jammer_type)
        return {"status": "jammer_updated", "jammer_type": command.jammer_type}
    if action == "mitigate":
        command = MitigationCommand(**message)
        if command.drone_id not in sim.drones:
            raise HTTPException(status_code=400, detail="Invalid drone_id")
        if command.channel >= sim.num_channels:
            raise HTTPException(status_code=400, detail="Invalid channel")
        sim.apply_mitigation(command.drone_id, command.channel)
        return {"status": "mitigation_scheduled", "drone_id": command.drone_id, "channel": command.channel}
    if action == "adjust_power":
        command = PowerCommand(**message)
        if command.drone_id not in sim.drones:
            raise HTTPException(status_code=400, detail="Invalid drone_id")
        sim.apply_mitigation(command.drone_id, power_dbm=command.power_dbm)
        return {"status": "power_adjustment_scheduled", "drone_id": command.drone_id, "power_dbm": command.power_dbm}
    if action == "emergency_return":
        command = EmergencyCommand(**message)
        sim.emergency_return_home(command.drone_id)
        return {"status": "emergency_return_triggered", "drone_id": command.drone_id}
    if action == "telemetry":
        telemetry = TelemetryFrame(**message)
        sim.receive_telemetry(telemetry.dict())
        return {"status": "telemetry_received", "drone_id": telemetry.drone_id}
    raise HTTPException(status_code=400, detail="Unsupported action")

# Shared utility functions

STATE_LOCK = asyncio.Lock()

def authenticate_message(message: dict):
    token = message.get("auth_token")
    if token != AUTH_TOKEN:
        raise ValueError("Invalid auth token")


def normalize_spectrogram(spectrogram: np.ndarray) -> np.ndarray:
    mean = spectrogram.mean()
    std = spectrogram.std() if spectrogram.std() > 0 else 1.0
    return (spectrogram - mean) / std


def validate_auth_token(token: Optional[str]):
    if token != AUTH_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid auth token")


def update_environment(config: HardwareConfig):
    sim.environment.terrain_type = config.terrain_type
    sim.environment.obstacle_density = config.obstacle_density
    sim.environment.rain_intensity = config.rain_intensity
    sim.environment.multipath_factor = config.multipath_factor
    sim.command_latency_ms = config.command_latency_ms
    sim.telemetry_delay_ms = config.telemetry_delay_ms

@torch.no_grad()
def classify_jamming():
    if not cnn_weights_loaded:
        return sim.current_jammer if sim.current_jammer is not None else 0, 1.0

    try:
        spectrogram = sim.generate_spectrogram(time_steps=64)
        x = normalize_spectrogram(spectrogram).astype(np.float32)
        x = x.reshape(1, 1, 64, sim.num_channels)
        x = torch.from_numpy(x).to(torch_device)
        output, _ = cnn_detector(x)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted].item())
        return predicted, confidence
    except Exception:
        return sim.current_jammer if sim.current_jammer is not None else 0, 1.0

def choose_high_risk_drone(drones):
    jammed = [d for d in drones.values() if d["status"] != "connected"]
    if jammed:
        return min(jammed, key=lambda d: d.get("signal_quality", 100.0))
    return min(drones.values(), key=lambda d: d.get("signal_quality", 100.0))


def compute_network_health(state):
    drones = list(state["drones"].values())
    total = len(drones)
    connected = sum(1 for d in drones if d["status"] == "connected")
    jammed = sum(1 for d in drones if d["status"] == "jammed")
    relayed = sum(1 for d in drones if d["status"] == "relayed")
    avg_battery = round(sum(d["battery"] for d in drones) / total, 1)
    avg_signal = round(sum(d.get("signal_quality", 0.0) for d in drones) / total, 1)
    secure_links = sum(1 for d in drones if d.get("secure_link"))
    anomaly_index = round(sum(d.get("anomaly_score", 0.0) for d in drones) / total, 1)
    health_score = max(0, min(100, 100 - jammed * 18 - relayed * 10 - anomaly_index * 0.4))
    security_status = "Secure" if secure_links == total else "Degraded"
    channel_distribution = {str(ch): sum(1 for d in drones if d["channel"] == ch) for ch in range(sim.num_channels)}
    return {
        "total": total,
        "connected": connected,
        "jammed": jammed,
        "relayed": relayed,
        "avg_battery": avg_battery,
        "avg_signal_quality": avg_signal,
        "secure_links": secure_links,
        "health_score": health_score,
        "anomaly_index": anomaly_index,
        "security_status": security_status,
        "channel_distribution": channel_distribution
    }


def simulate_edge_inference(state):
    drones = list(state["drones"].values())
    jammed = [d for d in drones if d["status"] != "connected"]
    max_drift = max((d.get("gps_drift", 0) for d in drones), default=0)
    max_anomaly = max((d.get("anomaly_score", 0) for d in drones), default=0)
    risk_score = round(min(100.0, max_drift * 4 + max_anomaly * 0.6 + len(jammed) * 12), 1)
    if risk_score >= 65:
        alert = "HIGH"
    elif risk_score >= 35:
        alert = "MEDIUM"
    else:
        alert = "LOW"

    suspicious = sorted(drones, key=lambda d: (d.get("anomaly_score", 0), d.get("gps_drift", 0)), reverse=True)[:3]
    return {
        "risk_score": risk_score,
        "alert_level": alert,
        "jammed_count": len(jammed),
        "top_suspicious": [
            {"drone_id": d["id"], "anomaly_score": d["anomaly_score"], "gps_drift": d["gps_drift"], "status": d["status"]}
            for d in suspicious
        ]
    }


def get_recommendation(state_summary, drones):
    if rl_agent is None or len(state_summary) != sim.num_channels:
        return None
    action = rl_agent.act(state_summary)
    if 0 <= action < sim.num_channels:
        selected = choose_high_risk_drone(drones)
        if selected is None:
            return None
        return {"drone_id": selected["id"], "channel": int(action)}
    return None


def get_publish_state():
    state = sim.get_state()
    predicted_jammer, confidence = classify_jamming()
    recommendation = None
    any_drone_jammed = any(d["status"] != "connected" for d in state["drones"].values())
    if predicted_jammer != 0 and (state["drones"][0]["status"] != "connected" or any_drone_jammed or state["jammer_type"] != 0):
        recommendation = get_recommendation(state["spectrogram_summary"], state["drones"])

    labels = ["None", "Spot", "Sweep", "Barrage"]
    label = labels[predicted_jammer] if 0 <= predicted_jammer < len(labels) else "Unknown"

    if recommendation:
        entry = {
            "timestamp": datetime.utcnow().strftime("%H:%M:%S"),
            "drone_id": recommendation["drone_id"],
            "channel": recommendation["channel"],
            "reason": "Adaptive RF mitigation"
        }
        if not recommendation_history or recommendation_history[0] != entry:
            recommendation_history.insert(0, entry)
            recommendation_history[:] = recommendation_history[:5]

    return {
        "drones": state["drones"],
        "jammer_type": state["jammer_type"],
        "jammer_channel": state["jammer_channel"],
        "spectrogram_summary": state["spectrogram_summary"],
        "threat_prediction": {
            "type": predicted_jammer,
            "confidence": round(confidence, 3),
            "label": label
        },
        "recommendation": recommendation,
        "network_health": compute_network_health(state),
        "recommendation_history": recommendation_history,
        "edge_ai": simulate_edge_inference(state),
        "environment": state.get("environment", {}),
        "hardware_status": state.get("hardware_status", {}),
        "fail_safe_events": state.get("fail_safe_events", []),
        "digital_twin": sim.generate_digital_twin(lookahead_steps=2)
    }

async def broadcast_state():
    async with STATE_LOCK:
        message = json.dumps(get_publish_state())
        await manager.broadcast(message)

async def run_simulation():
    while True:
        sim.update_simulation()
        await broadcast_state()
        await asyncio.sleep(0.5)

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(run_simulation())
    logging.info("Simulation service started")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8001, reload=True)
