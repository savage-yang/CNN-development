import numpy as np
import matplotlib.pyplot as plt
import torch
from torchsummary import summary
import torch.nn.functional as F
from torch import nn


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        self.ReLu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(1, 96,
                               kernel_size=11, stride=4, padding=0)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.conv4 = nn.Conv2d(96, 256,
                               kernel_size=5, stride=1, padding=2)
        self.pool5 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.conv6 = nn.Conv2d(256, 384,
                               kernel_size=3, stride=1, padding=1)
        self.conv7 = nn.Conv2d(384, 384,
                               kernel_size=3, stride=1, padding=1)
        self.conv8 = nn.Conv2d(384, 256,
                               kernel_size=3, stride=1, padding=1)
        self.pool9 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.Flatten = nn.Flatten()
        self.fc10 = nn.Linear(9216, 4096)
        self.fc11 = nn.Linear(4096, 4096)
        self.fc12 = nn.Linear(4096, 10)

    def forward(self, x):
        x = self.ReLu(self.conv2(x))
        x = self.pool3(x)
        x = self.ReLu(self.conv4(x))
        x = self.pool5(x)
        x = self.ReLu(self.conv6(x))
        x = self.ReLu(self.conv7(x))
        x = self.ReLu(self.conv8(x))
        x = self.pool9(x)
        x = self.Flatten(x)
        x = self.ReLu(self.fc10(x))
        x = F.dropout(x, p=0.5)
        x = self.ReLu(self.fc11(x))
        x = F.dropout(x, p=0.5)
        x = self.fc12(x)
        return x

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AlexNet().to(device)
    model.to(device)
    print(summary(model, (1, 227, 227)))
