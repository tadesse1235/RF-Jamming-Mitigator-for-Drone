import copy
import numpy as np
import random
import math

class EnvironmentModel:
    def __init__(self, terrain_type="open", obstacle_density=0.12, rain_intensity=0.0, multipath_factor=0.18):
        self.terrain_type = terrain_type
        self.obstacle_density = obstacle_density
        self.rain_intensity = rain_intensity
        self.multipath_factor = multipath_factor

    def path_loss(self, distance_m: float, frequency_mhz: float = 2400.0) -> float:
        if distance_m <= 0.0:
            return 0.0
        fspl = 20 * math.log10(distance_m) + 20 * math.log10(frequency_mhz) - 27.55
        environment_penalty = self.obstacle_density * 10.0 + self.rain_intensity * 8.0 + self.multipath_factor * 5.0
        if self.terrain_type == "urban":
            environment_penalty += 12.0
        elif self.terrain_type == "forest":
            environment_penalty += 18.0
        return fspl + environment_penalty

    def fading_factor(self) -> float:
        return max(0.5, min(1.2, 1.0 + self.multipath_factor * random.uniform(-0.2, 0.2)))

    def interference_bias(self) -> float:
        return self.obstacle_density * 4.0 + self.rain_intensity * 3.5

class RFHardwareSimulator:
    def __init__(self, environment: EnvironmentModel):
        self.environment = environment

    def read_spectrum(self, drones, jammer_type, jammer_channel, time_steps=64, num_channels=10):
        spectrogram = np.random.normal(-100.0, 5.0, (time_steps, num_channels))
        for drone in drones.values():
            if drone["battery"] <= 0:
                continue
            channel = drone["channel"]
            fingerprint_gain = drone.get("rf_fingerprint", np.zeros(num_channels))[channel]
            env_gain = 15.0 * self.environment.fading_factor()
            spectrogram[:, channel] += 20.0 + fingerprint_gain + env_gain
        if jammer_type == 1 and jammer_channel is not None:
            spectrogram[:, jammer_channel] += 40.0 + self.environment.interference_bias()
        elif jammer_type == 2 and jammer_channel is not None:
            spectrogram[:, jammer_channel] += 45.0 + self.environment.interference_bias()
        elif jammer_type == 3:
            spectrogram += 30.0 + self.environment.interference_bias()
        return spectrogram

class MitigationHardwareSimulator:
    def __init__(self):
        self.last_action = None
        self.status = "simulated"

    def switch_channel(self, drone_id: int, new_channel: int):
        self.last_action = {"action": "switch_channel", "drone_id": drone_id, "channel": new_channel}
        return True

    def adjust_power(self, drone_id: int, power_dbm: float):
        self.last_action = {"action": "adjust_power", "drone_id": drone_id, "power_dbm": power_dbm}
        return True

    def emergency_return(self, drone_id: int):
        self.last_action = {"action": "emergency_return", "drone_id": drone_id}
        return True

class DroneNetworkSimulator:
    def __init__(self, num_drones=5, num_channels=10, grid_size=1000):
        self.num_drones = num_drones
        self.num_channels = num_channels
        self.grid_size = grid_size
        self.environment = EnvironmentModel()
        self.rf_sensor = RFHardwareSimulator(self.environment)
        self.mitigation_hardware = MitigationHardwareSimulator()
        self.drones = self._initialize_drones()
        self.current_jammer = 0  # 0: None, 1: Spot, 2: Sweep, 3: Barrage
        self.jammer_channel = None
        self.sweep_direction = 1
        self.command_queue = []
        self.telemetry_buffer = []
        self.command_latency_ms = 120
        self.telemetry_delay_ms = 75
        self.safe_mode = False
        self.fail_safe_events = []
        self.return_home_point = {"x": self.grid_size / 2, "y": self.grid_size / 2}
        self.last_update_ms = 0

    def _initialize_drones(self):
        drones = {}
        for i in range(self.num_drones):
            drones[i] = {
                "id": i,
                "x": random.uniform(0, self.grid_size),
                "y": random.uniform(0, self.grid_size),
                "channel": random.randint(0, self.num_channels - 1),
                "power_dbm": 20,
                "battery": 100.0,
                "velocity": random.uniform(5.0, 15.0),
                "altitude": random.uniform(80.0, 120.0),
                "status": "connected",
                "relay_to": None,
                "signal_quality": 100.0,
                "gps_drift": 0.0,
                "imu_drift": 0.0,
                "gps_accuracy": 1.0,
                "secure_link": True,
                "anomaly_score": 0.0,
                "rf_fingerprint": np.random.normal(0, 1, self.num_channels) * (i + 1) * 0.1
            }
        return drones

    def set_jammer(self, jammer_type):
        self.current_jammer = jammer_type
        if jammer_type == 1:
            self.jammer_channel = random.randint(0, self.num_channels - 1)
        elif jammer_type == 2:
            self.jammer_channel = 0
        else:
            self.jammer_channel = None

    def apply_mitigation(self, drone_id, channel=None, power_dbm=None, timestamp_ms=None):
        if drone_id not in self.drones:
            return
        command = {
            "drone_id": drone_id,
            "channel": channel,
            "power_dbm": power_dbm,
            "timestamp_ms": timestamp_ms or int(random.uniform(0, 5)),
            "scheduled_at": self.command_latency_ms
        }
        self.command_queue.append(command)

    def _process_command_queue(self):
        pending = []
        while self.command_queue:
            command = self.command_queue.pop(0)
            if command["scheduled_at"] > 0:
                command["scheduled_at"] -= 1
                pending.append(command)
                continue
            drone_id = command["drone_id"]
            if drone_id not in self.drones:
                continue
            if command.get("channel") is not None:
                if 0 <= command["channel"] < self.num_channels:
                    self.drones[drone_id]["channel"] = command["channel"]
                    self.mitigation_hardware.switch_channel(drone_id, command["channel"])
            if command.get("power_dbm") is not None:
                self.drones[drone_id]["power_dbm"] = min(30, command["power_dbm"])
                self.mitigation_hardware.adjust_power(drone_id, command["power_dbm"])
            self.drones[drone_id]["status"] = "connected"
        self.command_queue = pending

    def receive_telemetry(self, telemetry):
        drone_id = telemetry.get("drone_id")
        if drone_id not in self.drones:
            return
        telemetry_entry = {**telemetry, "delay_ms": self.telemetry_delay_ms}
        self.telemetry_buffer.append(telemetry_entry)

    def _process_telemetry_buffer(self):
        for entry in list(self.telemetry_buffer):
            if entry["delay_ms"] > 0:
                entry["delay_ms"] -= 1
                continue
            drone_id = entry.get("drone_id")
            if drone_id not in self.drones:
                self.telemetry_buffer.remove(entry)
                continue
            drone = self.drones[drone_id]
            for key in ["x", "y", "altitude", "velocity", "battery", "channel", "power_dbm", "signal_quality", "gps_drift", "imu_drift", "anomaly_score", "secure_link"]:
                if key in entry:
                    drone[key] = entry[key]
            if drone["battery"] <= 0:
                drone["status"] = "dead"
                drone["relay_to"] = None
            self.telemetry_buffer.remove(entry)

    def _safe_failsafe_check(self):
        for drone in self.drones.values():
            if drone["battery"] <= 15 and drone["status"] != "dead":
                drone["status"] = "emergency_return"
                self.fail_safe_events.append({
                    "drone_id": drone["id"],
                    "event": "low_battery_return",
                    "battery": drone["battery"]
                })
                self.emergency_return_home(drone["id"])
            if drone["signal_quality"] < 18 and drone["status"] == "jammed":
                self.safe_mode = True
                self.fail_safe_events.append({
                    "drone_id": drone["id"],
                    "event": "signal_loss_hold",
                    "signal_quality": drone["signal_quality"]
                })

    def emergency_return_home(self, drone_id=None):
        if drone_id is not None and drone_id in self.drones:
            target = self.return_home_point
            self.drones[drone_id]["x"] = target["x"]
            self.drones[drone_id]["y"] = target["y"]
            self.drones[drone_id]["velocity"] = max(2.0, self.drones[drone_id]["velocity"] * 0.8)
            self.mitigation_hardware.emergency_return(drone_id)
            self.drones[drone_id]["status"] = "returning"

    def _compute_snr(self, drone):
        base_snr = 20.0
        distance = math.hypot(drone["x"] - self.return_home_point["x"], drone["y"] - self.return_home_point["y"])
        path_penalty = self.environment.path_loss(distance)
        channel_penalty = 0.0
        channel = drone["channel"]
        if self.current_jammer == 1 and channel == self.jammer_channel:
            channel_penalty += 25.0
        elif self.current_jammer == 2 and channel == self.jammer_channel:
            channel_penalty += 30.0
        elif self.current_jammer == 3:
            channel_penalty += 15.0
        return base_snr - path_penalty * 0.01 - channel_penalty + self.environment.interference_bias()

    def update_simulation(self):
        self._process_command_queue()
        self._process_telemetry_buffer()
        if self.current_jammer == 2 and self.jammer_channel is not None:
            self.jammer_channel += self.sweep_direction
            if self.jammer_channel >= self.num_channels - 1 or self.jammer_channel <= 0:
                self.sweep_direction *= -1

        for i in range(self.num_drones):
            drone = self.drones[i]
            drain = 0.05 + (drone["power_dbm"] * 0.001)
            drone["battery"] -= drain
            if drone["battery"] <= 0:
                drone["battery"] = 0
                drone["status"] = "dead"
                drone["relay_to"] = None
                continue

            snr = self._compute_snr(drone)
            if snr > 5:
                drone["status"] = "connected"
            else:
                drone["status"] = "jammed"

            if drone["status"] == "jammed":
                best_relay = None
                min_dist = float('inf')
                for j in range(self.num_drones):
                    if i != j and self.drones[j]["status"] == "connected":
                        dist = math.hypot(drone["x"] - self.drones[j]["x"], drone["y"] - self.drones[j]["y"])
                        if dist < 400 and dist < min_dist:
                            min_dist = dist
                            best_relay = j

                if best_relay is not None:
                    drone["relay_to"] = best_relay
                    drone["channel"] = self.drones[best_relay]["channel"]
                    drone["status"] = "relayed"
                else:
                    drone["relay_to"] = None
            else:
                drone["relay_to"] = None

            drone["signal_quality"] = round(max(0.0, min(100.0, 50 + snr)), 1)
            drone["gps_drift"] = round(0.1 if drone["status"] == "connected" else random.uniform(2.0, 9.0), 1)
            drone["secure_link"] = drone["status"] == "connected" and snr >= 10
            drone["anomaly_score"] = round(100.0 - drone["signal_quality"], 1) if drone["status"] != "connected" else 0.0

        self._safe_failsafe_check()

    def _simulate_future_step(self, drones_state, use_jammer_channel):
        future = copy.deepcopy(drones_state)
        for i in future:
            channel = future[i]["channel"]
            snr = 20
            if self.current_jammer == 1 and channel == use_jammer_channel:
                snr -= 25
            elif self.current_jammer == 2 and channel == use_jammer_channel:
                snr -= 30
            elif self.current_jammer == 3:
                snr -= 15

            status = "connected" if snr > 5 else "jammed"
            future[i]["status"] = status
            future[i]["relay_to"] = None

        for i in future:
            if future[i]["status"] == "jammed":
                best_relay = None
                min_dist = float('inf')
                for j in future:
                    if i != j and future[j]["status"] == "connected":
                        dist = math.hypot(future[i]["x"] - future[j]["x"], future[i]["y"] - future[j]["y"])
                        if dist < 400 and dist < min_dist:
                            min_dist = dist
                            best_relay = j

                if best_relay is not None:
                    future[i]["relay_to"] = best_relay
                    future[i]["channel"] = future[best_relay]["channel"]
                    future[i]["status"] = "relayed"

        for i in future:
            future[i]["signal_quality"] = round(max(0.0, min(100.0, 50 + (20 if future[i]["status"] == "connected" else 5))), 1)
            future[i]["gps_drift"] = round(0.1 if future[i]["status"] == "connected" else random.uniform(2.0, 9.0), 1)
            future[i]["secure_link"] = future[i]["status"] == "connected"
            future[i]["anomaly_score"] = round(100.0 - future[i]["signal_quality"], 1) if future[i]["status"] != "connected" else 0.0
        return future

    def generate_digital_twin(self, lookahead_steps=2):
        twin_drones = copy.deepcopy(self.drones)
        twin_jammer_channel = self.jammer_channel
        twin_sweep_direction = self.sweep_direction

        for _ in range(lookahead_steps):
            if self.current_jammer == 2 and twin_jammer_channel is not None:
                twin_jammer_channel += twin_sweep_direction
                if twin_jammer_channel >= self.num_channels - 1 or twin_jammer_channel <= 0:
                    twin_sweep_direction *= -1
            twin_drones = self._simulate_future_step(twin_drones, twin_jammer_channel)

        return {
            "drones": {k: {**v, "rf_fingerprint": None} for k, v in twin_drones.items()},
            "lookahead_steps": lookahead_steps,
            "jammer_channel": twin_jammer_channel,
            "jammer_type": self.current_jammer
        }

    def generate_spectrogram(self, time_steps=64):
        return self.rf_sensor.read_spectrum(self.drones, self.current_jammer, self.jammer_channel, time_steps, self.num_channels)

    def get_state(self):
        return {
            "drones": {k: {**v, "rf_fingerprint": None} for k, v in self.drones.items()},
            "jammer_type": self.current_jammer,
            "jammer_channel": self.jammer_channel,
            "spectrogram_summary": self.generate_spectrogram(time_steps=1)[0].tolist(),
            "environment": {
                "terrain_type": self.environment.terrain_type,
                "obstacle_density": self.environment.obstacle_density,
                "rain_intensity": self.environment.rain_intensity,
                "multipath_factor": self.environment.multipath_factor
            },
            "hardware_status": {
                "mode": self.mitigation_hardware.status,
                "last_action": self.mitigation_hardware.last_action,
                "command_queue": len(self.command_queue),
                "telemetry_buffer": len(self.telemetry_buffer),
                "safe_mode": self.safe_mode
            },
            "fail_safe_events": list(self.fail_safe_events[-5:])
        }
