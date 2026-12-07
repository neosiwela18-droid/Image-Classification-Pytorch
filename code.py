import torch 
import torchvision 
import torch.nn as nn
from torch.utils.data import DataLoader
import cv2 as cv
import torch.optim as optim
import torchvision.transforms as transforms

transfom = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  
]) 

training_data = torchvision.datasets.MNIST(
    root='./data', train = True, download = True, transform = transfom
)

test_data = torchvision.datasets.MNIST(
    root='./data', train=False, download=False, transform=transfom
)

training_loader = DataLoader(training_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=10000, shuffle=False)


class MinstClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
                                    nn.Linear(784, 130),
                                    nn.ReLU(),
                                    nn.Linear(130, 10)
        )
        
        
    def forward(self, x):
        x = self.flatten(x)
        x = self.layers(x)
        return x
    
        
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using: {device}')

model = MinstClassifier().to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train_epoch(model, train_loader, loss_function, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() 
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        
        if batch_idx % 100 == 0 and batch_idx > 0:
            avg_loss = running_loss / 100
            accuracy = 100. * correct / total
            print(f'[{batch_idx * 64} / {60000}] Loss: {avg_loss:.3f} | Accuracy: {accuracy:.1f}%')  
            running_loss = 0.0  
        
def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predictions = outputs.max(0)
            total+= targets.size(0)
            correct += predictions.eq(targets).sum().item()
            
        return 100. * correct / total 
            
num_epoch = 10
name = 0

for epoch in range(num_epoch):
    print(f'Epoch: {epoch+1}')
    train_epoch(model, training_loader, loss_function, optimizer, device)
    accuracy = evaluate(model, test_loader, device)
    print(f'Test Accuracy: {accuracy:.1f}%')

'''
Running Inference on seen data
'''

    
model.eval()

with torch.no_grad():
    image, label = training_data[0]
    image = image.unsqueeze(0).to(device)
    output = model(image)
    predicted_class = output.argmax(dim =1).item()
    
print(f'Predicted Class: {predicted_class}')
print(f'Actual Class: {label}')
    
    
'''  Ends '''


'''
Running Inference on unseen data
'''

image_path = r'C:\Users\siwel\OneDrive\Documents\MEGA\code\torches\Deeplearning_ai\part3\values\six.png'
image_read = cv.imread(image_path)
gray = cv.cvtColor(image_read, cv.COLOR_BGR2GRAY)
resized = cv.resize(gray, (28, 28))
    
    
tensor = transfom(resized)
tensor = tensor.unsqueeze(0)
tensor = tensor.to(device)

model.eval()

with torch.no_grad():
    output = model(tensor)
    predicted = output.argmax(dim=1).item()
    

print(f'Prediction: {predicted}')

''' Ends '''
