import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

# Same transforms used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Load trained model
class DriverAttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.base(x)

model = DriverAttentionModel()
model.load_state_dict(torch.load("driver_attention_real.pth", map_location="cpu"))
model.eval()

# Load a test image (replace path)
img1 = Image.open("test1.jpg")  
img2 = Image.open("test2.jpg")  

 # <-- put your image name here
img_tensor1 = transform(img1).unsqueeze(0)
img_tensor2 = transform(img2).unsqueeze(0)

with torch.no_grad():
    output = model(img_tensor2)
    pred = torch.argmax(output).item()

print("Prediction:", "Drowsy" if pred == 1 else "Attentive")
with torch.no_grad():
    output = model(img_tensor1)
    pred = torch.argmax(output).item()

print("Prediction:", "Drowsy" if pred == 1 else "Attentive")


"""import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

# ================================
# ENCODING LAYER: Preprocessing
# ================================
# Same transforms used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),            # Resize image
    transforms.ToTensor(),                    # Convert image to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])  # Standard normalization
])

# ================================
# REASONING LAYER: PyTorch Model
# ================================
class DriverAttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Pretrained ResNet18 backbone
        self.base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Replace last layer with 2-class output (Attentive / Drowsy)
        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.base(x)

# Load trained model weights
model = DriverAttentionModel()
model.load_state_dict(torch.load("driver_attention_real.pth", map_location="cpu"))
model.eval()

# ================================
# OBSERVATION LAYER: Take Inputs
# ================================
# Load user test images (raw input from environment)
img1 = Image.open("test1.jpg")
img2 = Image.open("test2.jpg")

# ================================
# ENCODING LAYER: Convert raw image → tensor
# ================================
img_tensor1 = transform(img1).unsqueeze(0)   # Add batch dimension
img_tensor2 = transform(img2).unsqueeze(0)

# ================================
# REASONING LAYER: Model Prediction
# ================================
with torch.no_grad():
    output = model(img_tensor2)              # Forward pass
    pred = torch.argmax(output).item()       # Get class with highest score

# ================================
# POLICY LAYER: Interpret Model Output
# ================================
print("Prediction (Image 2):", "Drowsy" if pred == 1 else "Attentive")

# Predict for first image
with torch.no_grad():
    output = model(img_tensor1)
    pred = torch.argmax(output).item()

# ================================
# ACTION LAYER: What should system do?
# ================================
# For now we just print — in automotive this could trigger alarm/haptic feedback
print("Prediction (Image 1):", "Drowsy" if pred == 1 else "Attentive")
"""