import torch

# Step 1: Initialize a trainable parameter (model weight)
w = torch.tensor(1.0, requires_grad=True)

# Step 2: Input and target
x = torch.tensor(3.0)
target = torch.tensor(20.0)

# Step 3: Define optimizer (SGD)
optimizer = torch.optim.SGD([w], lr=0.01)

# Step 4: Training loop (few steps for demo)
for step in range(1, 6):
    # Forward pass
    y_pred = w * x
    
    # Loss calculation
    loss = (y_pred - target) ** 2
    
    # Backward pass
    loss.backward()
    
    # Update weights
    optimizer.step()
    
    # Clear gradients
    optimizer.zero_grad()
    
    print(f"Step {step} | Prediction: {y_pred.item():.2f} | Loss: {loss.item():.2f} | Weight: {w.item():.4f}")
