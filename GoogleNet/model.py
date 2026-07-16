import torch
from torch import nn
from torchsummary import summary

class Inception(nn.Module):
    def __init__(self, in_channels, c1, c2, c3, c4):
        super(Inception, self).__init__()
        self.ReLu = nn.ReLU()
        #路线一 1*1卷积层
        self.p1_1 = nn.Conv2d(in_channels, c1, kernel_size=1, stride=1, padding=0)
        #路线二 1*1卷积层->3*3卷积层
        self.p2_1 = nn.Conv2d(in_channels, c2[0], kernel_size=1, stride=1, padding=0)
        self.p2_2 = nn.Conv2d(c2[0], c2[1], kernel_size=3, stride=1, padding=1)
        #路线三 1*1卷积层->3*3卷积层
        self.p3_1 = nn.Conv2d(in_channels, c3[0], kernel_size=1, stride=1, padding=0)
        self.p3_2 = nn.Conv2d(c3[0], c3[1], kernel_size=3, stride=1, padding=1)
        #路线四 3*3最大池化->1*1卷积层
        self.p4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.p4_2 = nn.Conv2d(in_channels, c4, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        p1 = self.ReLu(self.p1_1(x))
        p2 = self.ReLu(self.p2_2(self.ReLu(self.p2_1(x))))
        p3 = self.ReLu(self.p3_2(self.ReLu(self.p3_1(x))))
        p4 = self.ReLu(self.p4_2(self.ReLu(self.p4_1(x))))
        # print(p1.shape, p2.shape, p3.shape, p4.shape)
        return torch.cat([p1, p2, p3, p4], dim=1)

class GooglNet(nn.Module):
    def __init__(self, Inception):
        super(GooglNet, self).__init__()
        #224*224*1
        self.block1 = nn.Sequential(
        nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        #56*56*64
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        #28*28*192
        self.block3 = nn.Sequential(
            Inception(192, 64, [96, 128], [16, 32], 32),
            #28*28*256
            Inception(256, 128, [128, 192], [32, 96], 64),
            #28*28*480
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            #14*14*480
        )
        self.block4 = nn.Sequential(
            Inception(480, 192, [96, 208], [16, 48], 64),
            #14*14*512
            Inception(512, 160, [112, 224], [24, 64], 64),
            #14*14*512
            Inception(512, 128, [128, 256], [24, 64], 64),
            #14*14*512
            Inception(512, 112, [144, 288], [32, 64], 64),
            #14*14*528
            Inception(528, 256, [160, 320], [32, 128], 128),
            #14*14*832
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            #7*7*832
        )
        self.block5 = nn.Sequential(
            Inception(832, 256, [160, 320], [32, 128], 128),
            #7*7*832
            Inception(832, 384, [192, 384], [48, 128], 128),
            #7*7*1024
            nn.AdaptiveAvgPool2d((1, 1)),
            #1*1*1024
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1024, 10))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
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
        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    model = GooglNet(Inception).to(device)
    print(summary(model, input_size=(1, 224, 224)))

