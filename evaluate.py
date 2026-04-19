import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import DigitClassifier

# --- Load test data (10,000 digits the model has never seen) ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_data   = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# --- Load the saved model ---
model = DigitClassifier()
model.load_state_dict(torch.load('model.pth', weights_only=True))
model.eval()  # switch to evaluation mode (disables dropout)

# --- Test accuracy ---
correct = 0
total = 0

with torch.no_grad():  # don't calculate gradients — we're just testing, not learning
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)  # pick the digit with the highest score
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"\nTest accuracy: {accuracy:.2f}%")
print(f"Correctly classified {correct} out of {total} digits")

if accuracy >= 97:
    print("Great result! Your model is ready.")
else:
    print("Try training for more epochs to improve accuracy.")