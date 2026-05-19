import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from models.mitigation.rl_env import DroneJammingEnv

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = []
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

    def act(self, state):
        state_np = np.asarray(state, dtype=np.float32)
        if state_np.ndim == 1:
            state_np = state_np.reshape(1, -1)
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state_t = torch.FloatTensor(state_np).to(self.device)
        with torch.no_grad():
            act_values = self.model(state_t)
        return int(torch.argmax(act_values[0]).item())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > 2000:
            self.memory.pop(0)

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                next_state_t = torch.FloatTensor(np.asarray(next_state, dtype=np.float32)).unsqueeze(0).to(self.device)
                target = reward + self.gamma * torch.max(self.model(next_state_t)[0]).item()

            state_t = torch.FloatTensor(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
            prediction = self.model(state_t)
            target_f = prediction.clone().detach()
            target_f[0][action] = target

            self.optimizer.zero_grad()
            loss = self.criterion(prediction, target_f)
            loss.backward()
            self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        if not os.path.exists(path):
            return False
        try:
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            self.model.eval()
            self.epsilon = 0.0
            return True
        except Exception:
            return False

def train_agent():
    env = DroneJammingEnv()
    state_size = env.state_size
    action_size = env.num_actions
    agent = DQNAgent(state_size, action_size)
    episodes = 200
    batch_size = 32

    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        for time in range(100):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break
            if len(agent.memory) > batch_size:
                agent.replay(batch_size)
        print(f"Episode: {e+1}/{episodes}, Score: {total_reward}, Epsilon: {agent.epsilon:.2f}")

    os.makedirs('models/weights', exist_ok=True)
    torch.save(agent.model.state_dict(), 'models/weights/dqn_agent.pth')
    print("Agent saved.")

if __name__ == "__main__":
    train_agent()
