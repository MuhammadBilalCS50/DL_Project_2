import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import random
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report
from sklearn.manifold import TSNE


# Dataset Splitting Function
def split_dataset(data_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    image_paths = []
    labels = []
    class_names = sorted(os.listdir(data_dir))
    
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        class_images = [os.path.join(class_path, img) for img in os.listdir(class_path) if img.endswith(('jpg', 'png'))]
        
        train, temp = train_test_split(class_images, test_size=(1 - train_ratio), random_state=42)
        val, test = train_test_split(temp, test_size=test_ratio/(val_ratio + test_ratio), random_state=42)
        
        image_paths.extend([(img, class_idx, "train") for img in train])
        image_paths.extend([(img, class_idx, "val") for img in val])
        image_paths.extend([(img, class_idx, "test") for img in test])
    
    train_data = [(img, label) for img, label, dtype in image_paths if dtype == "train"]
    val_data = [(img, label) for img, label, dtype in image_paths if dtype == "val"]
    test_data = [(img, label) for img, label, dtype in image_paths if dtype == "test"]
    
    return train_data, val_data, test_data

# Dataset Preparation
class SiameseDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.class_indices = self._create_class_indices()

    def _create_class_indices(self):
        class_indices = {}
        for idx, label in enumerate(self.labels):
            if label not in class_indices:
                class_indices[label] = []
            class_indices[label].append(idx)
        return class_indices

    def __getitem__(self, index):
        img1_path = self.image_paths[index]
        label1 = self.labels[index]
        
        if random.random() > 0.5:
            # Select similar pair
            img2_index = random.choice(self.class_indices[label1])
        else:
            # Select different pair
            different_label = random.choice(list(set(self.class_indices.keys()) - {label1}))
            img2_index = random.choice(self.class_indices[different_label])
        
        img2_path = self.image_paths[img2_index]
        label = int(label1 != self.labels[img2_index])  # 0 if same, 1 if different

        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")
        
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, torch.tensor(label, dtype=torch.float32)

    def __len__(self):
        return len(self.image_paths)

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

# Contrastive Loss
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    
    def forward(self, e1, e2, label):
        distance = torch.norm(e1 - e2, dim=1)
        loss = torch.mean((1 - label) * torch.pow(distance, 2) + label * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2))
        return loss


def compare_embeddings(model, dataloader, device,title):
    model.eval()
    embeddings = []
    labels = []
    with torch.no_grad():
        for img1, _, label in dataloader:
            img1 = img1.to(device)
            e1, _ = model(img1, img1)  # Extract features
            embeddings.append(e1.cpu().numpy())
            labels.append(label.cpu().numpy())
    
    embeddings = np.concatenate(embeddings, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced_embeddings = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=labels, cmap='viridis', alpha=0.7)
    plt.colorbar(scatter, label="Class Labels")
    plt.title(title)
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.show()

# Training Function
def train(model, dataloader, criterion, optimizer, device, num_epochs=3):
    model.train()
    best_loss = float('inf')
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for img1, img2, labels in dataloader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            optimizer.zero_grad()
            e1, e2 = model(img1, img2)
            loss = criterion(e1, e2, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        # Learning rate decay
        scheduler.step(avg_loss)
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("Best model saved.")

# Custom Evaluation Metrics
def compute_accuracy(y_true, y_pred):
    return np.mean(np.array(y_true) == np.array(y_pred))

def compute_precision(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) > 0 else 0

def compute_recall(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) > 0 else 0

def compute_f1_score(y_true, y_pred):
    p = compute_precision(y_true, y_pred)
    r = compute_recall(y_true, y_pred)
    return 2 * (p * r) / (p + r) if (p + r) > 0 else 0

def compute_confusion_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}

# Evaluation Metrics
def compute_metrics(model, dataloader, device):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for img1, img2, labels in dataloader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            e1, e2 = model(img1, img2)
            distances = torch.norm(e1 - e2, dim=1)
            predictions = (distances > 0.5).float()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
    
    accuracy = compute_accuracy(y_true, y_pred)
    precision = compute_precision(y_true, y_pred)
    recall = compute_recall(y_true, y_pred)
    f1 = compute_f1_score(y_true, y_pred)
    conf_matrix = compute_confusion_matrix(y_true, y_pred)
    class_report = classification_report(y_true, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix}")
    print(f"Classification Report:\n{class_report}")
    
    return accuracy, precision, recall, f1, conf_matrix

# Main Execution
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SiameseNetwork().to(device)
criterion = ContrastiveLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Dataset Split
data_dir = "C:/Users/MUHAMMAD BILAL/Desktop/Documents/MS Data Science/Semester 2/Deep Learning/Assignment-2 (Image Retrieval)/caltech-101_"
train_data, val_data, test_data = split_dataset(data_dir)

# Train Model
train_loader = DataLoader(SiameseDataset([img[0] for img in train_data], [img[1] for img in train_data], transform), batch_size=200, shuffle=True)
test_loader = DataLoader(SiameseDataset([img[0] for img in test_data], [img[1] for img in test_data], transform), batch_size=100, shuffle=False)
val_loader = DataLoader(SiameseDataset([img[0] for img in val_data], [img[1] for img in val_data], transform), batch_size=100, shuffle=True)

accuracy_val=[]
precision_val=[]
recall_val=[]
f1_val=[]
conf_matrix_val=[]
epochs = [1,2,3]
compare_embeddings(model, test_loader, device,title="Before Training")
for ep in epochs:
  train(model, train_loader, criterion, optimizer, device, num_epochs=ep)
  accuracy, precision, recall, f1, conf_matrix = compute_metrics(model, val_loader, device)
  accuracy_val.append(accuracy)
  precision_val.append(precision)
  recall_val.append(recall)
  f1_val.append(f1)
  conf_matrix_val.append(conf_matrix)

compare_embeddings(model, test_loader, device,title="After Training")
plt.figure()
plt.plot(epochs, accuracy_val)
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Accuracy")
plt.xticks(epochs)
plt.show()

plt.plot(epochs, precision_val)
plt.xlabel("Epochs")
plt.ylabel("Precision")
plt.title("Precision")
plt.xticks(epochs)
plt.show()

plt.plot(epochs, recall_val)
plt.xlabel("Epochs")
plt.ylabel("Recall")
plt.title("Recall")
plt.xticks(epochs)
plt.show()

plt.plot(epochs, f1_val)
plt.xlabel("Epochs")
plt.ylabel("F1 Score")
plt.title("F1 Score")
plt.xticks(epochs)
plt.show()
    
for conf_mat in conf_matrix_val:
  plt.figure()
  sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
  plt.xlabel("Predicted Label")
  plt.ylabel("True Label")
  plt.title(f"Confusion Matrix")
  plt.show()
# Example usage of test function
#test_model("image1.jpg", "image2.jpg", "best_model.pth", device)