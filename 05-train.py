import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim

from dataset import DeepfakeDataset
from model import DeepfakeCNN

# transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

dataset = DeepfakeDataset("dataset", transform)

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = torch.utils.data.random_split(dataset,[train_size,test_size])

train_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=32)

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model
model = DeepfakeCNN().to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(),lr=0.001)

epochs = 10

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images,labels in train_loader:

        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        outputs = model(images)

        loss = criterion(outputs,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss}")