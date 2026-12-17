# import torch
# import torch.nn as nn

# # ---------------------------
# # 1. BiGRU Architecture
# # ---------------------------

# class ShotBiGRU(nn.Module):

#     def __init__(self):
#         super().__init__()

#         self.gru = nn.GRU(
#             input_size=37,
#             hidden_size=128,
#             num_layers=2,
#             batch_first=True,
#             bidirectional=True
#         )

#         self.dropout = nn.Dropout(0.3)

#         self.fc = nn.Linear(
#             256,
#             5
#         )

#     def forward(self, x):

#         out, _ = self.gru(x)

#         # Take output from the last time step
#         out = out[:, -1, :]

#         out = self.dropout(out)

#         return self.fc(out)


# # ---------------------------
# # 2. Load Model Weights
# # ---------------------------

# MODEL_PATH = "/Users/m5/Desktop/Sports Ai/train-sports-model/Batting _/notepad/cricket_shot_bigru.pth"

# model = ShotBiGRU()
# model.load_state_dict(
#     torch.load(
#         MODEL_PATH,
#         map_location="cpu"
#     )
# )
# model.eval()


# # ---------------------------
# # 3. Class Definitions
# # ---------------------------

# classes = [
#     "Flick",
#     "Lofted Legside",
#     "Lofted Offside",
#     "Square Cut",
#     "Sweep"
# ]


# # ---------------------------
# # 4. Prediction Function
# # ---------------------------

# def predict_shot(sequence):

#     x = torch.tensor(
#         sequence,
#         dtype=torch.float32
#     )

#     x = x.unsqueeze(0)  # Add batch dimension: [sequence_length, 37] -> [1, sequence_length, 37]

#     with torch.no_grad():

#         output = model(x)

#         probs = torch.softmax(
#             output,
#             dim=1
#         )

#         print("Probabilities:")
#         for i, p in enumerate(probs[0]):
#             print(
#                 classes[i],
#                 round(float(p) * 100, 2)
#             )

#         confidence = (
#             probs.max().item()
#             * 100
#         )

#         pred = (
#             probs.argmax()
#             .item()
#         )

#     return (
#         classes[pred],
#         float(round(confidence, 1))
#     )




import torch
import torch.nn as nn
from pathlib import Path

# --------------------------------------------------
# 1. Shot Classes — Keep this order consistent
# with the training labels.
# --------------------------------------------------

CLASSES = [
    "Cover Drive",
    "Straight Drive",
    "Off Drive",
    "On Drive",
    "Pull Shot",
    "Hook Shot",
    "Square Cut",
    "Late Cut",
    "Flick Shot",
    "Sweep Shot",
    "Reverse Sweep",
    "Lofted Drive",
    "Defensive Shot",
    "Backfoot Punch",
    "Other / Unknown",
]

NUM_CLASSES = len(CLASSES)
INPUT_SIZE = 37
HIDDEN_SIZE = 128
NUM_LAYERS = 2


# --------------------------------------------------
# 2. BiGRU Architecture
# --------------------------------------------------

class ShotBiGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(
            HIDDEN_SIZE * 2,
            NUM_CLASSES
        )

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)


# --------------------------------------------------
# 3. Model Loading
# --------------------------------------------------

# Save the newly trained 15-class model here.
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "cricket_shot_bigru_15class.pth"
)

model = None

if MODEL_PATH.exists():
    try:
        loaded_model = ShotBiGRU()
        state_dict = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
        loaded_model.load_state_dict(state_dict)
        loaded_model.eval()
        model = loaded_model
    except Exception as exc:
        print(f"Could not load 15-class model: {exc}")


# --------------------------------------------------
# 4. Prediction Function
# --------------------------------------------------

def predict_shot(sequence):
    if model is None:
        return "Model not loaded", 0.0

    x = torch.as_tensor(sequence, dtype=torch.float32)

    if x.ndim != 2 or x.shape[1] != INPUT_SIZE:
        raise ValueError(
            f"Expected [sequence_length, {INPUT_SIZE}], "
            f"got {tuple(x.shape)}"
        )

    x = x.unsqueeze(0)

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1)[0]

    pred = int(torch.argmax(probs).item())
    confidence = float(probs[pred].item() * 100)

    print("\n--- Cricket Shot Prediction ---")

    for i, probability in enumerate(probs.tolist()):
        print(f"{CLASSES[i]}: {probability * 100:.2f}%")

    print(f"Predicted shot: {CLASSES[pred]}")
    print(f"Confidence: {confidence:.2f}%")

    return CLASSES[pred], round(confidence, 1)
