import torch

# Step 1: Create an input tensor and enable gradient tracking
x = torch.tensor(2.0, requires_grad=True)

# Step 2: Perform operations (this builds the computation graph)
y = x * 3
z = y ** 2
out = z + 5

# Step 3: Print computation graph information
print("x:", x)
print("y:", y, "grad_fn:", y.grad_fn)
print("z:", z, "grad_fn:", z.grad_fn)
print("out:", out, "grad_fn:", out.grad_fn)

# Step 4: Backward pass
out.backward()

# Step 5: Check gradient
print("\nGradient of out w.r.t x:", x.grad)
