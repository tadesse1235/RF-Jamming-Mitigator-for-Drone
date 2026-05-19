import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from models.detection.cnn_model import JammingDetectorCNN
from simulation.simulator import DroneNetworkSimulator

def generate_dataset(num_samples=1000):
    sim = DroneNetworkSimulator()
    X = []
    y = []
    
    for _ in range(num_samples):
        jammer_type = np.random.randint(0, 4)
        sim.set_jammer(jammer_type)
        spectrogram = sim.generate_spectrogram(time_steps=64)
        
        # Normalize
        spectrogram = (spectrogram - np.mean(spectrogram)) / np.std(spectrogram)
        
        X.append([spectrogram])
        y.append(jammer_type)
        
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    return X, y

def fgsm_attack(image, epsilon, data_grad):
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    return perturbed_image

def train_model():
    print("Generating dataset...")
    X_train, y_train = generate_dataset(2000)
    dataset = TensorDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    model = JammingDetectorCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 5
    epsilon = 0.1 # For adversarial training
    
    print("Training model...")
    for epoch in range(epochs):
        for data, target in dataloader:
            data.requires_grad = True
            optimizer.zero_grad()
            
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Adversarial Training Step
            data_grad = data.grad.data
            perturbed_data = fgsm_attack(data, epsilon, data_grad)
            
            # Train on perturbed data as well
            optimizer.zero_grad()
            output_adv = model(perturbed_data)
            loss_adv = criterion(output_adv, target)
            
            total_loss = loss + loss_adv
            total_loss.backward()
            optimizer.step()
            
        print(f"Epoch {epoch+1}/{epochs} completed. Loss: {total_loss.item():.4f}")
    
    # Save model
    os.makedirs('models/weights', exist_ok=True)
    torch.save(model.state_dict(), 'models/weights/cnn_detector.pth')
    print("Model saved to models/weights/cnn_detector.pth")

if __name__ == "__main__":
    train_model()
