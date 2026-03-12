import torch
from PIL import Image
import torchvision.transforms as transforms

from model import DeepfakeCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DeepfakeCNN().to(device)

model.load_state_dict(torch.load("model.pth"))

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

img = Image.open("test.jpg").convert("RGB")
img = transform(img).unsqueeze(0).to(device)

output = model(img)

if output.item() > 0.5:
    print("Fake Image")
else:
    print("Real Image") 