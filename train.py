import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import DigitClassifier

# --- Settings ---
EPOCHS = 5        # how many times to loop through all training data
BATCH_SIZE = 64   # how many images to process at once
LEARNING_RATE = 0.001

# --- Load the MNIST dataset (downloads automatically on first run) ---
transform = transforms.Compose([
    transforms.ToTensor(),           # convert image to numbers (0.0 to 1.0)
    transforms.Normalize((0.1307,), (0.3081,))  # standardise brightness
])

train_data = datasets.MNIST(root='./data', train=True,  download=True, transform=transform)
test_data  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=BATCH_SIZE, shuffle=False)

# --- Set up model, loss function, and optimiser ---
model = DigitClassifier()
criterion = nn.CrossEntropyLoss()          # measures how wrong the model's guesses are
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # adjusts weights to reduce error

# --- Training loop ---
print("Starting training...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()          # reset gradients from last step
        outputs = model(images)        # forward pass: make predictions
        loss = criterion(outputs, labels)  # calculate how wrong we were
        loss.backward()                # backward pass: figure out how to improve
        optimizer.step()               # update the model weights
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS}  |  Loss: {avg_loss:.4f}")

# --- Save the trained model ---
torch.save(model.state_dict(), 'model.pth')
print("\nModel saved to model.pth")
print("Training complete! Run evaluate.py to check accuracy.")