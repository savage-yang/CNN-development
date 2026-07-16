import copy
import time
from torch import nn
from torch.nn.init import normal_
# from torchvision.datasets import FashionMNIST
from torchvision.datasets import ImageFolder
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
import torch
import pandas as pd
from model import  ResNet
from model import  Residual

Root_train_data =r"C:\Users\shaobo.yang\Desktop\ResNet口罩\data\train"
normalize = transforms.Normalize(mean = [0.17263502, 0.15147281, 0.14267276],
                                 std = [0.07360361, 0.06215812, 0.05929757])
data_transforms = transforms.Compose([transforms.Resize((224, 224)),
                                      transforms.ToTensor(),
                                      normalize])

#会自动根据文件夹的分类生成标签
data = ImageFolder(root=Root_train_data, transform=data_transforms)
# print(len(train))

def train_val_data_process( ):
    train_dataset = data
    train_data, val_data = Data.random_split(train_dataset, [round(0.8*len(train_dataset)),
                                                             round(0.2*len(train_dataset))])
    train_loader = Data.DataLoader(dataset=train_data,
                                   batch_size=128,
                                   shuffle=True,
                                   num_workers=0)

    val_loader = Data.DataLoader(dataset=val_data,
                                   batch_size=128,
                                   shuffle=True,
                                   num_workers=0)
    return train_loader, val_loader

def train_model_process(model, train_loader, val_loader, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    criterion = nn.CrossEntropyLoss()

    model = model.to(device)

    best_model_parameters = copy.deepcopy(model.state_dict())

    best_accuracy = 0
    train_losses_list = []
    train_accuracy_list = []
    val_losses_list = []
    val_accuracy_list = []

    since = time.time()

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch+1, num_epochs))
        print("-" * 10, end='\n')

        # 初始化当前epoch的指标 / Initialize metrics for current epoch
        train_loss =0.0
        train_correct = 0.0

        val_loss = 0.0
        val_correct = 0.0

        train_num = 0
        val_num = 0

        # ========== 训练阶段 / Training Phase ==========
        model.train()  # 设置模型为训练模式 / Set model to training mod
        for step, (bx, by) in enumerate(train_loader):
            bx, by = bx.to(device), by.to(device)
            #forward pass
            output = model(bx)
            # 获取预测标签（最大概率的类别） / Get predicted labels (class with highest probability)
            pre_label = torch.argmax(output, dim=1)
            # 计算损失 / Calculate loss
            loss = criterion(output, by)
            #提出初始化
            optimizer.zero_grad()
            #方向传播计算
            loss.backward()
            # 更新模型参数 / Update model parameters
            optimizer.step()
            # 累计训练损失（乘以批次大小以正确平均） / Accumulate training loss (multiply by batch size for correct averaging)
            train_loss += loss.item()*bx.size(0)
            # 累计正确预测数 / Accumulate number of correct predictions
            train_correct += torch.sum(pre_label == by.data)
            # 累计总样本数 / Accumulate total number of samples
            train_num += bx.size(0)


        # ========== 验证阶段 / Validation Phase ==========
        model.eval()  # 设置模型为评估模式 / Set model to evaluation mode
        for step, (bx, by) in enumerate(val_loader):
            bx, by = bx.to(device), by.to(device)
            # forward pass
            output = model(bx)
            # 获取预测标签（最大概率的类别） / Get predicted labels (class with highest probability)
            pre_label = torch.argmax(output, dim=1)
            # 计算损失 / Calculate loss
            loss = criterion(output, by)
            # 提出初始化
            optimizer.zero_grad()
            # 方向传播计算
            loss.backward()
            # 更新模型参数 / Update model parameters
            optimizer.step()
            # 累计训练损失（乘以批次大小以正确平均） / Accumulate training loss (multiply by batch size for correct averaging)
            val_loss += loss.item() * bx.size(0)
            # 累计正确预测数 / Accumulate number of correct predictions
            val_correct += torch.sum(pre_label == by.data)
            # 累计总样本数 / Accumulate total number of samples
            val_num += bx.size(0)

        train_losses_list.append(train_loss/train_num)
        val_losses_list.append(val_loss/val_num)

        train_accuracy_list.append(train_correct.double().item()/train_num)
        val_accuracy_list.append(val_correct.double().item()/val_num)

        print('epoch{} train loss: {:.4f} train acc:{:.4f} '.format(epoch+1, train_losses_list[-1], train_accuracy_list[-1]))
        print('epoch{} val loss: {:.4f} val acc:{:.4f} '.format(epoch+1, val_losses_list[-1], val_accuracy_list[-1]))

        if val_accuracy_list[-1] > best_accuracy:
            #保存当前的最高精确度
            best_accuracy = val_accuracy_list[-1]
            best_model_parameters = copy.deepcopy(model.state_dict())
        time_elapsed = time.time() - since
        print('训练和验证耗费的时间{:.0f}m{:.0f}s.'.format(time_elapsed//60, time_elapsed%60))

    #选择最优参数
    #加载最高准确率下的模型参数
    torch.save(best_model_parameters, './best_model.pth')
    print("保存成功至路径{}".format('./best_model.pth'))
    train_process = pd.DataFrame(data = {"epoch": range(1, num_epochs+1),
                                         "train_loss": train_losses_list, "train_acc": train_accuracy_list,
                                         "val_loss": val_losses_list, "val_acc": val_accuracy_list})
    return train_process

def matplotlib_acc_and_loss(train_process):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process["epoch"], train_process["train_loss"], "ro-", label="train loss")
    plt.plot(train_process["epoch"], train_process["val_loss"], "bs-", label="val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_process["epoch"], train_process["train_acc"], "ro-", label="train accuracy")
    plt.plot(train_process["epoch"], train_process["val_acc"], "bs-", label="val accuracy")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("accuracy")

    plt.legend()
    plt.show()

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(Residual).to(device)
    train_loader, val_loader = train_val_data_process()
    train_process = train_model_process(model,
                                        train_loader, val_loader,
                                        num_epochs = 50)
    matplotlib_acc_and_loss(train_process)

