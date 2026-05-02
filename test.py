# test_target_position.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from final_homework.car import DifferentialDriveCar
import numpy as np

car = DifferentialDriveCar()
car.reset()

print("=== 测试目标位置 ===")
# car.collect_tracking_dataset("final_homework/vision/test",num_steps=50)
# 初始化目标
car.randomize_target_pos(True)

# 获取相对位置
rel_pos = car.get_relative_pos()
print(f"相对位置 (X前, Y左, Z上): {rel_pos}")

# 获取相机图像
img = car.get_camera_image()
print(f"图像尺寸: {img.shape}")

# 模拟步进，观察变化
for i in range(10):
    car.step()
    rel_pos = car.get_relative_pos()
    print(f"Step {i+1}: 距离 = {np.sqrt(rel_pos[0]**2 + rel_pos[1]**2):.3f}m, 前方={rel_pos[0]:.3f}m")