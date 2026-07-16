from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt


train =  FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.Compose([transforms.Resize(size=28),
                                  transforms.ToTensor()]))

print("=== 数据集基本信息 ===")
print(f"训练集样本总数: {len(train)}")
print(f"每个样本的形状: {train[0][0].shape}")

train_loader = Data.DataLoader(dataset=train,
                               shuffle=True,
                               batch_size=64,
                               num_workers=0)

#获得一个Batch的数据
for step, (b_x, b_y) in enumerate(train_loader):
    if step > 0:
        break
batch_x = b_x.squeeze().numpy()  #将四维张量移除第1维，并转换为Numpy数组
batch_y = b_y.numpy()           #将张量转换为Numpy数组
class_labels = train.classes #训练集的标签
print(class_labels)

#可视化一个Batch的数据
plt.figure(figsize=(12,5))
for ii in np.arange(len(batch_y)):
    plt.subplot(4,16,ii + 1)
    plt.imshow(batch_x[ii, :, :], cmap=plt.cm.binary)
    plt.title(class_labels[batch_y[ii]], size=10)
    plt.axis('off')
    plt.subplots_adjust(wspace=0.05)
plt.show()