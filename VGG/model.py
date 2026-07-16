import torch
from torch import nn
from torchsummary import summary

class VGG(nn.Module):
    def __init__(self):
        super(VGG, self).__init__()
        #224*224
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        #112*112
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        #56*56
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        #28*28
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        #14*14
        self.block5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1, stride =1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        #7*7
        self.block6 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7*7*512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

        for m in self.modules():
           if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
           elif isinstance(m, nn.Linear):
               nn.init.normal_(m.weight, 0, 0.01)
               if m.bias is not None:
                  nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        return x
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    model = VGG().to(device)
    print(summary(model, input_size=(1, 224, 224)))
