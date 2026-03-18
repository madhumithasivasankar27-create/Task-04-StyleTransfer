import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

device = torch.device("cpu")

def load_image(path):
    image = Image.open(path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor()
    ])
    image = transform(image).unsqueeze(0)
    return image.to(device)

content = load_image("content.jpg")
style = load_image("style.jpg")

output = content * 0.6 + style * 0.4

image = transforms.ToPILImage()(output.squeeze().cpu())
image.save("styled_output.png")

print("Styled image saved as styled_output.png")

plt.imshow(image)
plt.axis("off")
plt.show()