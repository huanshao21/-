import torch
import numpy as np

# 生成两个随机 Tensor
tensor_a = torch.rand(3, 3)
tensor_b = torch.rand(3, 3)

# 将 Tensor 转换为 NumPy 数组
array_a = tensor_a.numpy()
array_b = tensor_b.numpy()

# 计算矩阵自身的皮尔逊相关系数
self_corr_a = np.corrcoef(array_a.flatten(), array_a.flatten())[0, 1]

# 计算两个矩阵之间的皮尔逊相关系数
corr_ab = np.corrcoef(array_a.flatten(), array_b.flatten())[0, 1]

# 计算矩阵自身的 L2 范数
l2_norm_a = np.linalg.norm(array_a)
l2_norm_b = np.linalg.norm(array_b)

print("Matrix A:")
print(array_a)
print("\nMatrix B:")
print(array_b)

print("\nPearson Correlation Coefficient of Matrix A:", self_corr_a)
print("Pearson Correlation Coefficient between Matrix A and B:", corr_ab)
print("L2 Norm of Matrix A:", l2_norm_a)
print("L2 Norm of Matrix B:", l2_norm_b)
