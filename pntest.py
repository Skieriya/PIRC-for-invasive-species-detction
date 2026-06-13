import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score


# =====================================================
# MODEL DEFINITION
# =====================================================

class ThermalOcclusionPINN(nn.Module):
    def __init__(self, window_size=40):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(window_size * 2, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU()
        )

        self.t_head = nn.Linear(64, window_size)

        self.gamma_head = nn.Linear(64, 1)

        self.classifier = nn.Sequential(
            nn.Linear(64 + window_size + 1, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, t_noisy, mask):
        x = torch.cat([t_noisy, mask], dim=1)

        features = self.encoder(x)

        t_clean = self.t_head(features)

        gamma_est = torch.sigmoid(
            self.gamma_head(features)
        ) * 0.8

        invasive_prob = self.classifier(
            torch.cat(
                [features, t_clean, gamma_est],
                dim=1
            )
        ).squeeze(-1)

        return t_clean, gamma_est, invasive_prob


# =====================================================
# LOAD DATA
# =====================================================

with open("botanical_thermal_dataset.pkl", "rb") as f:
    real_data = pickle.load(f)

model = ThermalOcclusionPINN(window_size=40)

model.load_state_dict(
    torch.load(
        "thermal_occlusion_pinn.pth",
        map_location="cpu"
    )
)

model.eval()


# =====================================================
# ROBUSTNESS TEST
# =====================================================

intensities = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0]

f1_results = []

cm_target = None

CM_DRIFT = 1.0   # Drift level for confusion matrix

for intensity in intensities:

    y_true = []
    y_pred = []

    with torch.no_grad():

        for pd in real_data[:500]:

            start = pd['eval_start_frame']

            t_clean = torch.tensor(
                pd['temp'][start:start + 40],
                dtype=torch.float32
            ).unsqueeze(0)

            label = (
                1
                if pd['species'] == 'Invasive_Kudzu'
                else 0
            )

            # Brownian-like thermal drift
            drift = np.cumsum(
                np.random.normal(
                    loc=0,
                    scale=0.05,
                    size=40
                )
            ) * intensity

            t_noisy = t_clean + torch.tensor(
                drift,
                dtype=torch.float32
            )

            mask = torch.ones(1, 40)

            missing_idx = np.random.choice(
                40,
                10,
                replace=False
            )

            mask[0, missing_idx] = 0.0

            _, _, prob = model(
                t_noisy,
                mask
            )

            prediction = (
                1
                if prob.item() > 0.5
                else 0
            )

            y_pred.append(prediction)
            y_true.append(label)

    current_f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1_results.append(current_f1)

    if intensity == CM_DRIFT:
        cm_target = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )


# Safety fallback
if cm_target is None:
    cm_target = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )


# =====================================================
# VISUALIZATION
# =====================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(16, 6)
)

# F1 vs drift

ax1.plot(
    intensities,
    f1_results,
    marker='o',
    linewidth=2
)

ax1.set_title(
    "Performance vs Ambient Thermal Drift Intensity"
)

ax1.set_xlabel(
    "Drift Intensity"
)

ax1.set_ylabel(
    "F1 Score"
)

ax1.grid(True)

# Confusion Matrix

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_target,
    display_labels=[
        "Native",
        "Invasive"
    ]
)

disp.plot(
    ax=ax2,
    cmap=plt.cm.Reds,
    colorbar=False
)

ax2.set_title(
    f"Confusion Matrix (Drift = {CM_DRIFT})"
)

plt.tight_layout()
plt.show()