第一部分：PyTorch框架基础

一、PyTorch是什么？

PyTorch = Python + Torch，是一个开源的深度学习框架，由Facebook开发。它就像是一个AI领域的"乐高积木"，让你可以方便地搭建各种神经网络。

二、PyTorch三大核心组件

| 组件 | 作用 | 通俗理解 |
| --- | --- | --- |
| torch | 核心框架，提供张量计算 | AI领域的"计算器" |
| torchvision | 视觉工具包，提供预训练模型 | 装满现成模型的"工具箱" |
| Pillow/PIL | 图片处理库 | 图片的"美工刀" |


三、核心概念详解

3.1 张量（Tensor）- AI的数据格式

import torch
````
张量就是多维数组
scalar = torch.tensor(5)              # 0维：单个数字
vector = torch.tensor([1, 2, 3])       # 1维：一列数字
matrix = torch.tensor([[1,2],[3,4]])   # 2维：表格
image = torch.randn(3, 224, 224)       # 3维：图片 (通道,高,宽)
batch = torch.randn(32, 3, 224, 224)   # 4维：一批图片
````

模型（Model）- 数学函数

from torchvision import models

模型 = 巨大的数学函数（1100万个参数）

model = models.resnet18(pretrained=True)

两种模式

model.train()  # 训练模式：用于学习

model.eval()   # 评估模式：用于预测


预处理（Preprocess）- 图片翻译官

from torchvision import transforms
````
preprocess = transforms.Compose([
    transforms.Resize(256),        # 统一尺寸
    transforms.CenterCrop(224),     # 裁剪中心
    transforms.ToTensor(),           # 转成张量
    transforms.Normalize(...)         # 标准化
])
# 作用：把各种图片转成模型能理解的格式
````


第二部分：动物识别项目实战

一、项目完整代码
````
import torch
from torchvision import models, transforms
from PIL import Image
import requests
from datetime import datetime
import os

# ==================== 初始化 ====================
print("🔍 PyTorch通用物体识别器 v3.0")
print("="*60)

# 1. 加载模型
print("正在加载ResNet18模型...")
model = models.resnet18(pretrained=True)
model.eval()
print(f"✅ 模型加载成功！可识别1000种物体")
print("="*60)

# 2. 加载ImageNet类别标签
LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
try:
    labels = requests.get(LABELS_URL).json()
    print(f"✅ 成功加载 {len(labels)} 个物体类别")
except:
    # 如果网络有问题，使用本地备份（简化版）
    labels = ["未知物体"] * 1000
    print("⚠️ 使用本地标签库")

# 3. 预处理函数
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 4. 物体类别分类（按功能分类）
OBJECT_CATEGORIES = {
    '动物': list(range(0, 400)),  # 大致范围
    '交通工具': [400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645, 646, 647, 648, 649, 650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661, 662, 663, 664, 665, 666, 667, 668, 669, 670, 671, 672, 673, 674, 675, 676, 677, 678, 679, 680, 681, 682, 683, 684, 685, 686, 687, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699, 700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719, 720, 721, 722, 723, 724, 725, 726, 727, 728, 729, 730, 731, 732, 733, 734, 735, 736, 737, 738, 739, 740, 741, 742, 743, 744, 745, 746, 747, 748, 749, 750, 751, 752, 753, 754, 755, 756, 757, 758, 759, 760, 761, 762, 763, 764, 765, 766, 767, 768, 769, 770, 771, 772, 773, 774, 775, 776, 777, 778, 779, 780, 781, 782, 783, 784, 785, 786, 787, 788, 789, 790, 791, 792, 793, 794, 795, 796, 797, 798, 799, 800, 801, 802, 803, 804, 805, 806, 807, 808, 809, 810, 811, 812, 813, 814, 815, 816, 817, 818, 819, 820, 821, 822, 823, 824, 825, 826, 827, 828, 829, 830, 831, 832, 833, 834, 835, 836, 837, 838, 839, 840, 841, 842, 843, 844, 845, 846, 847, 848, 849, 850, 851, 852, 853, 854, 855, 856, 857, 858, 859, 860, 861, 862, 863, 864, 865, 866, 867, 868, 869, 870, 871, 872, 873, 874, 875, 876, 877, 878, 879, 880, 881, 882, 883, 884, 885, 886, 887, 888, 889, 890, 891, 892, 893, 894, 895, 896, 897, 898, 899, 900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919, 920, 921, 922, 923, 924, 925, 926, 927, 928, 929, 930, 931, 932, 933, 934, 935, 936, 937, 938, 939, 940, 941, 942, 943, 944, 945, 946, 947, 948, 949, 950, 951, 952, 953, 954, 955, 956, 957, 958, 959, 960, 961, 962, 963, 964, 965, 966, 967, 968, 969, 970, 971, 972, 973, 974, 975, 976, 977, 978, 979, 980, 981, 982, 983, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995, 996, 997, 998, 999],
    '电子设备': [480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645, 646, 647, 648, 649, 650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661, 662, 663, 664, 665, 666, 667, 668, 669, 670, 671, 672, 673, 674, 675, 676, 677, 678, 679, 680, 681, 682, 683, 684, 685, 686, 687, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699, 700],
    '食物': [920, 921, 922, 923, 924, 925, 926, 927, 928, 929, 930, 931, 932, 933, 934, 935, 936, 937, 938, 939, 940, 941, 942, 943, 944, 945, 946, 947, 948, 949, 950, 951, 952, 953, 954, 955, 956, 957, 958, 959, 960, 961, 962, 963, 964, 965, 966, 967, 968, 969, 970, 971, 972, 973, 974, 975, 976, 977, 978, 979, 980, 981, 982, 983, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995, 996, 997, 998, 999],
    '家具': [400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480],
    '自然景观': [970, 971, 972, 973, 974, 975, 976, 977, 978, 979, 980, 981, 982, 983, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995, 996, 997, 998, 999],
}


# ==================== 核心功能 ====================

def identify_object(image_source, source_type='url', save_history=True):
    """
    识别图片中的物体
    :param image_source: 图片URL或本地路径
    :param source_type: 'url' 或 'file'
    :param save_history: 是否保存识别历史
    :return: 识别结果
    """
    try:
        # 加载图片
        if source_type == 'url':
            print(f"📥 正在下载图片...")
            response = requests.get(image_source, stream=True, timeout=10)
            img = Image.open(response.raw).convert('RGB')
            img_name = image_source.split('/')[-1][:30]
        else:
            print(f"📂 正在打开本地图片...")
            img = Image.open(image_source).convert('RGB')
            img_name = os.path.basename(image_source)

        print(f"   图片尺寸：{img.size}")

        # 预处理
        img_tensor = preprocess(img)
        img_batch = img_tensor.unsqueeze(0)

        # 推理
        print("🤔 正在分析...")
        with torch.no_grad():
            output = model(img_batch)

        # 计算概率
        probabilities = torch.nn.functional.softmax(output[0], dim=0)

        # 获取Top-5结果
        top5_prob, top5_indices = torch.topk(probabilities, 5)

        # 输出结果
        print("\n📊 识别结果：")
        print("-" * 50)

        results = []
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_indices), 1):
            label = labels[idx] if idx < len(labels) else f"类别{idx}"
            confidence = prob.item() * 100

            # 判断物体类别
            category = get_object_category(idx.item())

            print(f"{i}. {label}")
            print(f"   置信度: {confidence:.2f}%")
            print(f"   类别: {category}")
            print()

            results.append({
                'rank': i,
                'label': label,
                'confidence': confidence,
                'category': category,
                'index': idx.item()
            })

        print("-" * 50)

        # 保存历史
        if save_history:
            save_to_history(img_name, results[0])

        return results

    except Exception as e:
        print(f"❌ 出错啦：{e}")
        return None

def get_object_category(class_idx):
    """判断物体属于哪个大类"""
    for category, indices in OBJECT_CATEGORIES.items():
        if class_idx in indices:
            return category
    return "其他"

def save_to_history(img_name, top_result):
    """保存识别历史到文件"""
    try:
        with open('识别历史.txt', 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now()}|{img_name}|{top_result['label']}|{top_result['confidence']:.2f}%\n")
    except:
        pass  # 保存失败不影响主程序


def batch_identify(image_list, source_type='url'):
    """批量识别多张图片"""
    print(f"\n🔍 开始批量识别 {len(image_list)} 张图片...")
    print("=" * 50)

    all_results = []
    for i, img_source in enumerate(image_list, 1):
        print(f"\n--- 图片 {i}/{len(image_list)} ---")
        results = identify_object(img_source, source_type, save_history=False)
        if results:
            all_results.append({
                'source': img_source,
                'top_result': results[0]
            })
        print("-" * 50)

    # 输出汇总
    print("\n📈 批量识别汇总")
    print("=" * 50)
    for item in all_results:
        print(f"📸 {item['source'][:50]}...")
        print(f"   → {item['top_result']['label']} ({item['top_result']['confidence']:.2f}%)")

    return all_results


def interactive_mode():
    """交互式识别模式"""
    print("\n🎮 进入交互模式")
    print("输入图片URL或'quit'退出")
    print("-" * 50)

    while True:
        user_input = input("\n请输入图片URL: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            break

        if user_input:
            identify_object(user_input)
            print("-" * 50)

# ==================== 测试 ====================

if __name__ == "__main__":
    # 选择测试模式
    print("\n🔧 请选择测试模式：")
    print("1. 交互模式")
    print("2. 自定义URL")

    choice = input("\n请输入选择 (1/2): ").strip()

    if choice == '1':
        # 交互模式
        interactive_mode()
    elif choice == '2':
        # 自定义URL
        url = input("请输入图片URL: ").strip()
        if url:
            identify_object(url)
    else:
        # 非法操作
        print("\n非法操作，请重新运行程序")

````


二、代码执行流程详解
````
输入图片URL
    ↓
【requests库】下载图片
    ↓
【PIL库】打开图片 → Image.open()
    ↓
【transforms】预处理图片
    ├─ Resize(256)     调整大小
    ├─ CenterCrop(224) 中心裁剪
    ├─ ToTensor()      转张量
    └─ Normalize()     标准化
    ↓
【torch】unsqueeze(0)  增加batch维度
    ↓
【model】模型推理 → with torch.no_grad()
    ↓
【softmax】转成概率
    ↓
【topk】取前5个结果
    ↓
输出识别结果
````


三、关键代码解释

3.1 这行代码在做什么？

img_batch = img_tensor.unsqueeze(0)

原来：[3, 224, 224]（一张图）

之后：[1, 3, 224, 224]（一批图，虽然只有一张）

原因：模型设计成一次处理多张图，单张也要包装成批次

3.2 这行代码在做什么？
````
with torch.no_grad():
    output = model(img_batch)
````
作用：告诉PyTorch"只要结果，不要记录过程"

好处：计算更快，内存更省

类比：用计算器直接出结果，不要草稿纸

3.3 这行代码在做什么？

probabilities = torch.nn.functional.softmax(output[0], dim=0)

输入：模型的原始分数（可以是负数，可以很大）

输出：0-1之间的概率，总和为1


3.4 这段代码在做什么？
````
cat_indices = list(range(281, 294))
cat_prob = sum(probabilities[idx].item() for idx in cat_indices)
````

原因：ImageNet中有13种猫（虎斑猫、波斯猫等）

做法：把所有猫的概率加起来

结果：得到"是猫"的总概率


第三部分：运行与测试

一、环境搭建

安装所有依赖

pip install torch torchvision pillow requests


二、运行结果示例
````
🐯 PyTorch动物识别器
==================================================
✅ 模型加载成功！可识别1000种物体
✅ 加载了 1000 个类别标签
📥 正在下载图片...
   图片尺寸：(1200, 800)
   处理后格式：torch.Size([1, 3, 224, 224])
🤔 正在分析...

📊 识别结果：
----------------------------------------
1. 虎斑猫: 95.23%
2. 埃及猫: 3.45%
3. 豹猫: 0.87%
----------------------------------------

🐱 是猫的概率：99.55%
````

第四部分：学习要点总结

一、PyTorch工作流程
````
准备模型 → 预处理数据 → 推理计算 → 输出结果
````

二、常用API速查

| 功能 | 代码 | 说明 |
| --- | --- | --- |
| 加载模型 | models.resnet18(pretrained=True) | 使用预训练模型 |
| 预处理 | transforms.Compose([...]) | 组合多个处理步骤 |
| 推理模式 | model.eval() + with torch.no_grad() | 固定搭配 |
| 概率计算 | softmax(output, dim=0) | 转成概率分布 |
| 取TopK | torch.topk(probabilities, k) | 取前k个结果 |

三、常见错误及解决

| 错误 | 原因 | 解决 |
| --- | --- | --- |
| ModuleNotFoundError | 没安装库 | pip install xxx |
| 网络超时 | 图片URL不可用 | 换一张图片 |
| 结果总是同一类 | 忘记model.eval() | 加上评估模式 |

四、项目可以怎么扩展

批量识别：循环处理多张图片

本地图片：支持读取本地文件

保存结果：把识别结果存到文件

图形界面：用tkinter做个简单界面

摄像头实时识别：结合OpenCV

写在最后

通过这个项目，关键点：

✅ PyTorch是什么

✅ 如何加载预训练模型

✅ 图片预处理流程

✅ 模型推理方法

✅ 结果解析与输出

下一步可以尝试：

换不同的模型（如MobileNet、SqueezeNet）

识别特定物体（如只识别猫、狗、车）

批量识别多张图片

添加简单的图形界面