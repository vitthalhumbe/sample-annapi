import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
import io

# ==========================================
# 1. THE EMPTY BODY (Architecture)
# We MUST copy this class here so Python knows the shape of the model.
# This matches the code in your Jupyter Notebook exactly.
# ==========================================
class SimpleANN(nn.Module):
    def __init__(self):
        super(SimpleANN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# ==========================================
# 2. LOAD YOUR TRAINED "BRAIN"
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create the empty body
model = SimpleANN().to(DEVICE)

# Fill it with your trained weights
# Ensure 'mnist_simple_ann.pth' is in the same folder!
try:
    model.load_state_dict(torch.load("mnist_simple_ann.pth", map_location=DEVICE))
    model.eval() # Lock the model for prediction (not training)
    print("✅ YOUR trained model was loaded successfully!")
except FileNotFoundError:
    print("❌ CRITICAL ERROR: Could not find 'mnist_simple_ann.pth'. Please check the file path.")

# ==========================================
# 3. FASTAPI SETUP
# ==========================================
app = FastAPI()

# Allow the frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Image preprocessing to match how MNIST looks (28x28, Grayscale)
transform = transforms.Compose([
    transforms.Resize((28, 28)),    
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Read the image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert('L') # Convert to B&W
    
    # 2. Invert Colors 
    image = ImageOps.invert(image)

    # --- DEBUGGING LINE ---
    # This saves the image exactly as the model will see it. 
    # Open "debug_check.png" in your folder to make sure it looks like a white 5 on black background.
    # image.save("debug_check.png") 
    # ----------------------

    # 3. Prepare for model
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, predicted = torch.max(probabilities, 0)

    return {
        "digit": int(predicted.item()),
        "confidence": float(confidence.item())
    }
