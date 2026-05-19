import torch
import torch.nn as nn
import torch.nn.functional as F

class JammingDetectorCNN(nn.Module):
    def __init__(self, num_jamming_classes=4, num_drones=5):
        super(JammingDetectorCNN, self).__init__()
        # Input shape: (B, 1, 64, 10)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        
        # For Grad-CAM
        self.gradients = None
        self.activations = None
        
        self.fc1 = nn.Linear(32 * 16 * 2, 128)
        
        # Head 1: Jamming Classification
        self.fc_jamming = nn.Linear(128, num_jamming_classes)
        
        # Head 2: Drone ID Authentication (RF Fingerprinting)
        self.fc_auth = nn.Linear(128, num_drones)
        
        self.dropout = nn.Dropout(0.3)

    # Hook for gradients
    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        
        # We want to get activations from conv2 for Grad-CAM
        x = self.conv2(x)
        self.activations = x.clone() # Save activations
        if x.requires_grad:
            x.register_hook(self.activations_hook) # Register hook
            
        x = self.pool(F.relu(x))
        x = x.view(-1, 32 * 16 * 2)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        # Dual outputs
        out_jamming = self.fc_jamming(x)
        out_auth = self.fc_auth(x)
        
        return out_jamming, out_auth

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self):
        return self.activations
