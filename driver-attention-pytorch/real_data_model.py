import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ---- TRANSFORMS FOR REAL IMAGES ----
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---- LOAD DATA FROM FOLDERS ----
train_dataset = datasets.ImageFolder("data/", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# ---- MODEL: RESNET18 ----
class DriverAttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.base(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DriverAttentionModel().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ---- TRAINING LOOP ----
for epoch in range(5):
    running_loss = 0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}: Loss = {running_loss / len(train_loader):.4f}")

# ---- SAVE TRAINED MODEL ----
torch.save(model.state_dict(), "driver_attention_real.pth")
print("Model saved as driver_attention_real.pth")
