import torch
import torch.utils.data as data
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import  ResNet
from model import  Residual
from torch import nn
import time
import copy
import torch.utils.data as Data
from torchvision.datasets import ImageFolder

def test_data_process():
    Root_train_data = r"C:\Users\shaobo.yang\Desktop\ResNet口罩\data\test"
    normalize = transforms.Normalize(mean=[0.17263502, 0.15147281, 0.14267276],
                                     std=[0.07360361, 0.06215812, 0.05929757])
    data_transforms = transforms.Compose([transforms.Resize((224, 224)),
                                          transforms.ToTensor(),
                                          normalize])

    # 会自动根据文件夹的分类生成标签
    test = ImageFolder(root=Root_train_data, transform=data_transforms)

    test_loader = Data.DataLoader(dataset=test,
                                   batch_size=128,
                                   shuffle=True,
                                   num_workers=0)

    # print(len(train))
    return test_loader

def test_model_process(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    classes = ['cat', 'dog']

    #初始化参数
    test_correct = 0
    test_loss = 0
    test_num = 0

    #只进行前向传播计算，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        model.eval()
        for step, (bx, by) in enumerate(test_loader):
            bx, by = bx.to(device), by.to(device)
            # forward pass
            output = model(bx)

            # 获取预测标签（最大概率的类别） / Get predicted labels (class with highest probability)
            pre_label = torch.argmax(output, dim=1)

            for i in range(len(bx)):  # 遍历批次中的每个样本
                result = pre_label[i].item()  # ✅ 对单个样本使用 .item()
                label = by[i].item()  # ✅ 对单个样本使用 .item()

                result_class = classes[result]  # 获取预测结果对应的类别名称
                label_class = classes[label]  # 获取真实标签对应的类别名称
                print("预测值", result_class, "----"*20,
                      "真实值", label_class)

            # 计算损失 / Calculate loss
            loss = criterion(output, by)

            # 累计训练损失（乘以批次大小以正确平均） / Accumulate training loss (multiply by batch size for correct averaging)
            test_loss += loss.item() * bx.size(0)

            # 累计正确预测数 / Accumulate number of correct predictions
            test_correct += torch.sum(pre_label == by.data)

            # 累计总样本数 / Accumulate total number of samples
            test_num += bx.size(0)
    test_acc = test_correct.double().item() / test_num
    print("Test Accuracy: {:.3f}".format(test_acc))
    print("Test num: {:.0f}".format(test_num))


 #特定数据集
def test_process(model, test_data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    classes = ['cat', 'dog']

    with torch.no_grad():
        model.eval()
        for bx, by in test_data :
            bx, by = bx.to(device), by.to(device)
            # forward pass
            output = model(bx)
            # 获取预测标签（最大概率的类别） / Get predicted labels (class with highest probability)
            pre_label = torch.argmax(output, dim=1)

            result = pre_label.item()

            label = by.item()

            result_class = classes[result]  # 获取预测结果对应的类别名称

            label_class = classes[label]  # 获取真实标签对应的类别名称

            print("预测值", result_class, "真实值", label_class)

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(Residual).to(device)
    model.load_state_dict(torch.load("./best_model.pth"))
    test_loader = test_data_process()
    test_model_process(model, test_loader)

