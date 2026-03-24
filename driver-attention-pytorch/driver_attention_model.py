import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models


# 1. Dummy dataset: fake driver images + labels
class DummyDriverDataset(Dataset):
    def __init__(self, length=64):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Fake RGB image: 3 x 224 x 224
        img = torch.rand(3, 224, 224)
        # Fake label: 0 = Attentive, 1 = Drowsy
        label = torch.randint(0, 2, (1,)).item()
        return img, label


# 2. Driver attention model using ResNet18 backbone
class DriverAttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Pretrained ResNet18
        self.base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # Replace final layer with 2-class head
        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.base(x)


def main():
    # 3. Device selection: GPU if available, else CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 4. Data pipeline
    dataset = DummyDriverDataset(length=64)
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # 5. Model, loss, optimizer
    model = DriverAttentionModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 6. Simple training loop (2 epochs on fake data)
    for epoch in range(2):
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")

    # 7. Inference on one fake frame
    test_img = torch.rand(1, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(test_img)
        pred = torch.argmax(output, dim=1).item()

    print("Prediction for test image:", "Drowsy" if pred == 1 else "Attentive")


if __name__ == "__main__":
    main()
