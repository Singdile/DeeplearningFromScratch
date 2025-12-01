import os
import numpy as np
import struct


def find_actual_file(directory_path, expected_filename):
    """
    在指定目录中递归查找实际的数据文件

    参数:
        directory_path: 包含实际数据文件的目录路径
        expected_filename: 期望的文件名

    返回:
        找到的文件完整路径
    """
    # 如果目录路径本身就是一个文件（异常情况），直接返回
    if os.path.isfile(directory_path):
        return directory_path

    # 递归搜索目录
    for root, dirs, files in os.walk(directory_path):
        if expected_filename in files:
            return os.path.join(root, expected_filename)

    # 如果没找到，尝试直接拼接路径（文件可能在目录根下）
    direct_path = os.path.join(directory_path, expected_filename)
    if os.path.isfile(direct_path):
        return direct_path

    raise FileNotFoundError(f"在 {directory_path} 中未找到文件 {expected_filename}")


def load_mnist_images(filepath):
    """
    加载MNIST图像文件并转换为NumPy数组

    参数:
        filepath: 图像文件路径

    返回:
        图像数据数组 (n, 28, 28)
    """
    with open(filepath, 'rb') as f:
        # 读取文件头：魔数、图像数量、行数、列数
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))

        if magic != 2051:
            raise ValueError(f"无效的图像文件魔数: {magic}, 期望: 2051")

        # 读取所有图像数据
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num, rows, cols)

    print(f"加载图像: {filepath}, 形状: {images.shape}")
    return images


def load_mnist_labels(filepath):
    """
    加载MNIST标签文件并转换为NumPy数组

    参数:
        filepath: 标签文件路径

    返回:
        标签数据数组 (n,)
    """
    with open(filepath, 'rb') as f:
        # 读取文件头：魔数、标签数量
        magic, num = struct.unpack('>II', f.read(8))

        if magic != 2049:
            raise ValueError(f"无效的标签文件魔数: {magic}, 期望: 2049")

        # 读取所有标签数据
        labels = np.frombuffer(f.read(), dtype=np.uint8)

    print(f"加载标签: {filepath}, 形状: {labels.shape}")
    return labels


def load_mnist_dataset(base_dir="~/Projects/ch3"):
    """
    加载完整的MNIST数据集

    参数:
        base_dir: 数据集基础目录

    返回:
        (训练图像, 训练标签), (测试图像, 测试标签)
    """

    # 查找实际文件路径
    actual_paths = {}
    actual_paths['train_images'] = "/home/signdile/PythonProjects/ch3/train-images-idx3-ubyte/train-images-idx3-ubyte"
    actual_paths['train_labels'] = "/home/signdile/PythonProjects/ch3/train-labels-idx1-ubyte/train-labels-idx1-ubyte"
    actual_paths['test_images'] = "/home/signdile/PythonProjects/ch3/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte"
    actual_paths['test_labels'] = "/home/signdile/PythonProjects/ch3/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte"
    

    # 加载数据
    train_images = load_mnist_images(actual_paths['train_images'])
    train_labels = load_mnist_labels(actual_paths['train_labels'])
    test_images = load_mnist_images(actual_paths['test_images'])
    test_labels = load_mnist_labels(actual_paths['test_labels'])

    return (train_images, train_labels), (test_images, test_labels)


def preprocess_mnist_data(train_data, test_data, normalize=True, flatten=False, one_hot=False):
    """
    对MNIST数据进行预处理

    参数:
        train_data: (训练图像, 训练标签)
        test_data: (测试图像, 测试标签)
        normalize: 是否归一化像素值到0-1
        flatten: 是否展平图像
        one_hot: 是否对标签进行one-hot编码

    返回:
        预处理后的数据
    """
    train_images, train_labels = train_data
    test_images, test_labels = test_data

    # 归一化
    if normalize:
        train_images = train_images.astype('float32') / 255.0
        test_images = test_images.astype('float32') / 255.0

    # 展平
    if flatten:
        train_images = train_images.reshape(train_images.shape[0], -1)
        test_images = test_images.reshape(test_images.shape[0], -1)

    # One-hot编码
    if one_hot:
        def to_one_hot(labels, num_classes=10):
            one_hot = np.zeros((len(labels), num_classes))
            for i, label in enumerate(labels):
                one_hot[i, label] = 1
            return one_hot

        train_labels = to_one_hot(train_labels)
        test_labels = to_one_hot(test_labels)

    return (train_images, train_labels), (test_images, test_labels)


# 主程序
if __name__ == "__main__":
    try:
        # 1. 加载原始数据
        print("开始加载MNIST数据集...")
        (train_images, train_labels), (test_images, test_labels) = load_mnist_dataset()

        print("\n" + "=" * 50)
        print("数据加载完成!")
        print(f"训练图像形状: {train_images.shape}, 数据类型: {train_images.dtype}")
        print(f"训练标签形状: {train_labels.shape}, 数据类型: {train_labels.dtype}")
        print(f"测试图像形状: {test_images.shape}, 数据类型: {test_images.dtype}")
        print(f"测试标签形状: {test_labels.shape}, 数据类型: {test_labels.dtype}")
        print(f"像素值范围: [{train_images.min()}, {train_images.max()}]")

        # 2. 数据预处理
        print("\n" + "=" * 50)
        print("进行数据预处理...")

        # 预处理选项1：保持图像格式，只归一化
        (train_norm, train_lbl), (test_norm, test_lbl) = preprocess_mnist_data(
            (train_images, train_labels),
            (test_images, test_labels),
            normalize=True, flatten=False, one_hot=False
        )

        print("预处理完成:")
        print(f"归一化后像素范围: [{train_norm.min():.3f}, {train_norm.max():.3f}]")

        # 预处理选项2：展平图像 + one-hot编码（适用于全连接网络）
        (train_flat, train_onehot), (test_flat, test_onehot) = preprocess_mnist_data(
            (train_images, train_labels),
            (test_images, test_labels),
            normalize=True, flatten=True, one_hot=True
        )

        print(f"展平后训练图像形状: {train_flat.shape}")
        print(f"One-hot编码后训练标签形状: {train_onehot.shape}")

        # 3. 验证数据完整性
        print("\n" + "=" * 50)
        print("数据验证:")

        # 检查标签分布
        unique, counts = np.unique(train_labels, return_counts=True)
        print("训练集标签分布:")
        for label, count in zip(unique, counts):
            print(f"  数字 {label}: {count} 张图片")

        # 显示样本图像信息
        print(f"\n样本检查 - 第一张图片:")
        print(f"  标签: {train_labels[0]}")
        print(f"  图像形状: {train_images[0].shape}")
        print(
            f"  像素统计: 最小值={train_images[0].min()}, 最大值={train_images[0].max()}, 平均值={train_images[0].mean():.2f}")

        # 4. 可选：保存处理后的数据
        save_processed = input("\n是否保存处理后的数据? (y/n): ").lower().strip()
        if save_processed == 'y':
            save_path = "./processed_mnist.npz"
            np.savez(save_path,
                     train_images=train_norm, train_labels=train_lbl,
                     test_images=test_norm, test_labels=test_lbl,
                     train_images_flat=train_flat, train_labels_onehot=train_onehot,
                     test_images_flat=test_flat, test_labels_onehot=test_onehot)
            print(f"数据已保存到: {save_path}")

        print("\nMNIST数据处理完成! 数据已准备好用于机器学习模型。")

    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        print("请检查文件是否存在且路径正确")