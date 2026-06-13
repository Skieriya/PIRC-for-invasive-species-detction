import torch
import torch.nn as nn
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score, classification_report

# 1. ARCHITECTURE (Must match your saved model exactly)
class OcclusionPINN(nn.Module):
    def __init__(self, window_size=30):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(window_size * 2, 128), nn.BatchNorm1d(128), 
            nn.GELU(), nn.Linear(128, 64), nn.GELU()
        )
        self.z_head = nn.Linear(64, window_size)
        self.vz_head = nn.Linear(64, window_size)
        self.classifier = nn.Sequential(
            nn.Linear(64 + window_size * 2, 32), nn.ReLU(), 
            nn.Dropout(0.2), nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, z_noisy, mask):
        x = torch.cat([z_noisy, mask], dim=1)
        features = self.encoder(x)
        z_clean = self.z_head(features)
        vz_clean = self.vz_head(features)
        carp_prob = self.classifier(torch.cat([features, z_clean, vz_clean], dim=1)).squeeze(-1)
        return z_clean, vz_clean, carp_prob

# 2. LOAD DATA AND MODEL
with open("fish_kinematics_dataset.pkl", "rb") as f:
    real_data = pickle.load(f)

model = OcclusionPINN(window_size=30)
model.load_state_dict(torch.load("occlusion_resistant_pinn.pth", map_location=torch.device('cpu')))
model.eval()

# 3. EVALUATION ACROSS INTENSITIES
intensities = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
f1_results = []
cm_01 = None

for i in intensities:
    y_true, y_pred = [], []
    with torch.no_grad():
        for entry in real_data[:300]:
            z_clean = torch.tensor(entry['z'][:30], dtype=torch.float32).unsqueeze(0)
            label = 1.0 if entry['species'] == 'Carp' else 0.0
            
            # Apply AWGN
            z_noisy = z_clean + (torch.randn_like(z_clean) * i)
            
            mask = torch.ones(1, 30)
            mask[0, np.random.choice(30, 8, replace=False)] = 0.0
            
            _, _, prob = model(z_noisy, mask)
            y_pred.append(1 if prob.item() > 0.5 else 0)
            y_true.append(int(label))
    
    f1_results.append(f1_score(y_true, y_pred))
    if i == 0.1:
        cm_01 = confusion_matrix(y_true, y_pred)

# 4. VISUALIZATION
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot Performance Degradation
ax1.plot(intensities, f1_results, marker='o', linestyle='-', color='teal', linewidth=2)
ax1.set_title("Model Robustness: F1-Score vs AWGN Intensity")
ax1.set_xlabel("Noise Intensity (Std Dev)")
ax1.set_ylabel("F1-Score")
ax1.grid(True, linestyle='--', alpha=0.7)

# Plot Confusion Matrix for 0.1
disp = ConfusionMatrixDisplay(confusion_matrix=cm_01, display_labels=['Not Carp', 'Carp'])
disp.plot(ax=ax2, cmap=plt.cm.Blues, colorbar=False)
ax2.set_title("Confusion Matrix at Intensity 0.1")

plt.tight_layout()
plt.show()