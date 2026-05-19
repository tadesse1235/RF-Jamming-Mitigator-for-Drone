import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from simulation.simulator import DroneNetworkSimulator

class DroneJammingEnv:
    def __init__(self):
        self.sim = DroneNetworkSimulator()
        self.num_actions = self.sim.num_channels
        self.state_size = self.sim.num_channels  # Simple state: just the spectrogram summary
        self.target_drone_id = 0 # Train the agent for one drone to evade

    def reset(self):
        self.sim = DroneNetworkSimulator()
        # Random jammer type
        jammer_type = np.random.randint(0, 4)
        self.sim.set_jammer(jammer_type)
        return self._get_state()

    def _get_state(self):
        self.sim.update_simulation()
        state = self.sim.get_state()
        return np.array(state["spectrogram_summary"])

    def step(self, action):
        # Action is to choose a new channel for the target drone
        self.sim.drones[self.target_drone_id]["channel"] = action
        
        next_state = self._get_state()
        
        # Reward: +1 if connected, -1 if jammed
        drone_status = self.sim.drones[self.target_drone_id]["status"]
        reward = 1 if drone_status == "connected" else -1
        
        # Episode length
        done = False 
        
        return next_state, reward, done, {}

if __name__ == "__main__":
    env = DroneJammingEnv()
    state = env.reset()
    next_state, reward, done, _ = env.step(5)
    print("Reward:", reward)
