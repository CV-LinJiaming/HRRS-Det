需求：硬件
任何16GB内存的NVIDIA显卡都没问题。
Documentation
See below for quickstart installation and usage examples. For comprehensive guidance on training, validation, prediction, and deployment,


实验参数：
本实验详细的实验环境硬件环境包括 Intel(R) Core i5-14600KF 处理器、32GB 内存（2×16GB）以及 NVIDIA GeForce RTX 4060Ti 图形处理器。
深度学习框架为基于 Python 3.9 与 PyTorch 2.5.1 的实现，运行于 CUDA 12.4 支持下。
采用随机梯度下降作为优化器，初始学习率为 0.01，动量0.937，权重衰减为 0.0005。输入尺寸统一设定为 640x640x3。


环境配置：
在 Python 3.8 及以上版本、PyTorch 1.8 及以上版本的环境中安装 ultralytics 包及其所有依赖项。
PyPI  Version Ultralytics Downloads PyPI  Python Version
使用以下命令进行安装：pip install ultralytics
如需了解其他安装方法（包括使用 Conda、Docker 或通过 Git 从源代码构建），请查阅快速入门指南。

