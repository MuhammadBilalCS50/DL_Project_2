import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

# Transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Model Definition
class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        resnet = models.resnet50(pretrained=True)
        resnet.fc = nn.Identity()
        self.backbone = resnet
        self.fc = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Linear(512, 128)
        )

    def forward(self, x1, x2):
        e1 = self.fc(self.backbone(x1))
        e2 = self.fc(self.backbone(x2))
        return e1, e2
    
# Function to test model on two images
def test_model(image1_path, image2_path, model_path, device):
    model = SiameseNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    img1 = Image.open(image1_path).convert("RGB")
    img2 = Image.open(image2_path).convert("RGB")
    
    img1 = transform(img1).unsqueeze(0).to(device)
    img2 = transform(img2).unsqueeze(0).to(device)
    
    with torch.no_grad():
        e1, e2 = model(img1, img2)
        distance = torch.norm(e1 - e2, dim=1).item()
    
    print(f"Similarity Score (Lower means similar): {distance:.4f}")
    if distance < 0.5:
        print("The images are similar.")
    else:
        print("The images are different.")



# Test the model
image1_path = "C:\\Users\\MUHAMMAD BILAL\\Desktop\\Documents\\MS Data Science\\Semester 2\\Deep Learning\\Assignment-2 (Image Retrieval)\\caltech-101_\\accordion\\image_0001.jpg"
image2_path = "C:\\Users\\MUHAMMAD BILAL\\Desktop\\Documents\\MS Data Science\\Semester 2\\Deep Learning\\Assignment-2 (Image Retrieval)\\caltech-101_\\accordion\\image_0002.jpg"
model_path = "best_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test_model(image1_path, image2_path, model_path, device)
