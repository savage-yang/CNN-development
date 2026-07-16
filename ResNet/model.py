import torch
from torch import nn
from torchsummary import summary


class Residual(nn.Module):
    def __init__(self, in_channels, out_channels, stride:int = 1,use_1conv: bool = False, ):
        super(Residual, self).__init__()
        self.ReLU = nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if use_1conv:
            self.conv3 = nn.Conv2d(in_channels, out_channels,
                                   kernel_size=1, stride=stride, padding=0)
        else:
            self.conv3 = None

    def forward(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.ReLU(y)
        y = self.conv2(y)
        y = self.bn2(y)
        if self.conv3 is not None:
            x = self.conv3(x)
        y = self.ReLU(y+x)
        return y


class ResNet(nn.Module):
    def __init__(self, Residual):
        super(ResNet, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64,
                      kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.block2 = nn.Sequential(
            Residual(64, 64, 1, False),
            Residual(64, 64, 1 , False),
        )
        self.block3 = nn.Sequential(
            Residual(64, 128, 2, True),
            Residual(128, 128, 1 , False),
        )
        self.block4 = nn.Sequential(
            Residual(128, 256, 2, True),
            Residual(256, 256, 1 , False),
        )
        self.block5 = nn.Sequential(
            Residual(256, 512, 2, True),
            Residual(512, 512, 1 , False),
        )
        self.block6 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512 * 1 * 1, 2),
        )

    def forward(self, x):
        y = self.block1(x)
        y = self.block2(y)
        y = self.block3(y)
        y = self.block4(y)
        y = self.block5(y)
        y = self.block6(y)
        return y

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(Residual).to(device)
    print(summary(model,(3, 224, 224)))