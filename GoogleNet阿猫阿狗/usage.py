import torch
import torch.utils.data as data
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import GooglNet, Inception
from torch import nn
import time
import copy
import torch.utils.data as Data
from torchvision.datasets import ImageFolder
from PIL import Image

def test_data_process():
    image = Image.open(r"C:\Users\shaobo.yang\Desktop\GoogleNet阿猫阿狗\2fcca0a538bafbda5436bd517432ec6b.jpg")
    normalize = transforms.Normalize(mean=[0.16207108, 0.15101928, 0.13847153],
                                     std=[0.05800501, 0.05212834, 0.04776142])
    data_transforms = transforms.Compose([transforms.Resize((224, 224)),
                                          transforms.ToTensor(),
                                          normalize])

    # 会自动根据文件夹的分类生成标签
    image = data_transforms(image)
    image = image.unsqueeze(0)
    print(image.shape)
    return image

def test_model_process(model, image):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    image = image.to(device)
    classes = ['cat', 'dog']

    #只进行前向传播计算，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        model.eval()
        output = model(image)
        pre_label = torch.argmax(output, dim=1)
        result = pre_label.item()  # ✅ 对单个样本使用 .item()
        result_class = classes[result]  # 获取预测结果对应的类别名称
        print("预测值", result_class)



if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GooglNet(Inception).to(device)
    model.load_state_dict(torch.load("./best_model.pth"))
    test_loader = test_data_process()
    test_model_process(model, test_loader)
