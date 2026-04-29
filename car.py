import mujoco
import numpy as np
import cv2
import csv
import os
import math
import random
  
class DifferentialDriveCar:
    def __init__(self, xml_path="final_homework/car.xml"):
        # 加载模型
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        # 获取电机ID
        self.left_motor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_motor")
        self.right_motor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_motor")
        
        # 获取摄像机ID
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "camera")
        
        # 获取关节ID（用于读取速度）
        self.left_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_wheel_joint")
        self.right_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_wheel_joint")
        
        # 获取ID
        self.target_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.camera_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "camera")
        self.roof_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "roof_cam")
        
        # 获取目标自由关节的地址
        self.joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_freejoint")
        
        # 图像
        self.cam_width = 640
        self.cam_height = 480
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        
    def set_motor_velocities(self, left_vel, right_vel):
        """
        设置左右电机速度
        Args:
            left_vel: 左轮速度 (rad/s)
            right_vel: 右轮速度 (rad/s)
        """
        # 设置控制信号（电机输入）
        self.data.ctrl[self.left_motor_id] = left_vel
        self.data.ctrl[self.right_motor_id] = right_vel
    
    def get_wheel_velocities(self):
        """
        获取当前车轮速度
        Returns:
            (left_vel, right_vel): 左右轮速度 (rad/s)
        """
        left_vel = self.data.qvel[self.left_joint_id]
        right_vel = self.data.qvel[self.right_joint_id]
        return left_vel, right_vel
    
    def get_camera_image(self):
        """
        获取车载摄像机图像
        Returns:
            rgb_image: (H, W, 3) uint8, BGR格式（适配cv2）
        """
        # 更新场景（用camera名字更稳）
        self.renderer.update_scene(self.data, camera="roof_cam")
        
        # 渲染
        rgb = self.renderer.render()
        
        # 2. RGB → BGR（给cv2用）
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        return bgr
    
    def get_car_position(self):
        """
        获取小车位置和朝向
        Returns:
            position: [x, y, z] 位置
            orientation: [w, x, y, z] 四元数朝向
        """
        # 小车的freejoint关节索引
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "camera")
        
        # 获取位置
        position = self.data.xpos[body_id].copy()
        
        # 获取朝向（四元数）
        orientation = self.data.xquat[body_id].copy()
        
        return position, orientation
    
    def get_car_velocity(self):
        """
        获取小车线速度和角速度
        Returns:
            linear_vel: [vx, vy, vz] 线速度
            angular_vel: [wx, wy, wz] 角速度
        """
        # 获取质心速度
        linear_vel = self.data.qvel[:3].copy()
        angular_vel = self.data.qvel[3:6].copy()
        
        return linear_vel, angular_vel
    
    def step(self, n_steps=1):
        """
        执行仿真步进
        Args:
            n_steps: 步进次数（每次步进 timestep 秒）
        """
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
    
    def reset(self):
        """重置仿真状态"""
        mujoco.mj_resetData(self.model, self.data)
    
    def get_relative_pos(self):
        """
            注意，摄像机相比于小车在z轴有180 deg旋转，所以x,y相比于小车是负数
        """
        target_pos = self.data.xpos[self.target_id]
        cam_pos = self.data.cam_xpos[self.roof_cam_id]
        cam_mat = self.data.xmat[self.camera_body_id].reshape(3, 3)
        world_vec = target_pos - cam_pos
        rel_cam = cam_mat.T @ world_vec  # [X_cam, Y_cam, Z_cam]
        return rel_cam
    
    def init_target_pos(self,visable=True):
        # 获取当前相机位姿
        cam_pos = self.data.xpos[self.camera_body_id]
        cam_mat = self.data.xmat[self.camera_body_id].reshape(3, 3)

        qpos_addr = self.model.jnt_qposadr[self.joint_id]
        
        target_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
        # 随机生成视野内的目标位置
        depth = random.uniform(0.2, 0.7)
        angle_h = random.uniform(-0.75, 0.75)
        angle_v = random.uniform(-0.0, 0.75)
        offset = np.array([
            -depth,                      # 前方（相机前方是负Z）
            depth * math.tan(angle_h),   # 左右
            depth * math.tan(angle_v)    # 上下
        ], dtype=np.float32)
        
        target_world = cam_pos + cam_mat @ offset
        print(cam_pos,offset)
        self.data.qpos[qpos_addr:qpos_addr+3] = target_world
        
        self.model.geom_rgba[target_geom_id, 3] = 1.0  if visable else 0.0
        
        # 步进让物理稳定
        self.step(5)

    def collect_tracking_dataset(self, save_root="final_homework/dataset", num_steps=10000):
        # ===== 创建目录 =====
        train_img_dir = os.path.join(save_root, "data/train")
        val_img_dir = os.path.join(save_root, "data/val")
        empty_img_dir = os.path.join(save_root, "data/empty")

        os.makedirs(train_img_dir, exist_ok=True)
        os.makedirs(val_img_dir, exist_ok=True)
        os.makedirs(empty_img_dir, exist_ok=True)
        os.makedirs(os.path.join(save_root, "3dlabel"), exist_ok=True)

        train_csv = open(os.path.join(save_root, "3dlabel/train.csv"), "w", newline="")
        val_csv = open(os.path.join(save_root, "3dlabel/val.csv"), "w", newline="")
        empty_csv = open(os.path.join(save_root, "3dlabel/empty.csv"), "w", newline="")

        train_writer = csv.writer(train_csv)
        val_writer = csv.writer(val_csv)
        empty_writer = csv.writer(empty_csv)

        train_writer.writerow(["filename", "x", "y", "z"])
        val_writer.writerow(["filename", "x", "y", "z"])
        empty_writer.writerow(["filename"])

        img_count = 0

        for step in range(num_steps):
            # ===== 小车随机运动 =====
            self.set_motor_velocities(
                random.uniform(-1.5, 1.5),
                random.uniform(-1.5, 1.5)
            )

            for _ in range(20):
                self.step()
            
            # ===== 随机决定是否有目标物体 =====
            has_target = random.random() < 0.7  # 70% 概率有目标

            self.init_target_pos(has_target)
            
            rel_cam = self.get_relative_pos()
            
            if(has_target):
                filename = f"img_{img_count:06d}.png"
                if random.random() < 0.1:
                    save_path = os.path.join(val_img_dir, filename)
                    val_writer.writerow([filename, rel_cam[0], rel_cam[1], rel_cam[2]])
                else:
                    save_path = os.path.join(train_img_dir, filename)
                    train_writer.writerow([filename, rel_cam[0], rel_cam[1], rel_cam[2]])
            else:
                filename = f"empty_{img_count:06d}.png"
                empty_writer.writerow([filename])
                save_path = os.path.join(empty_img_dir, filename)
            
            # 渲染并保存图像
            img = self.get_camera_image()
            cv2.imwrite(save_path, img)
            img_count += 1

            if step % 100 == 0:
                print(f"Step {step}, saved {img_count} images (has_target: {has_target})")
        
        train_csv.close()
        val_csv.close()
        empty_csv.close()
        print(f"Finished. Total images: {img_count}")

if __name__ == "__main__":

    car = DifferentialDriveCar()
    car.collect_tracking_dataset("final_homework/vision/dataset",num_steps=5000)