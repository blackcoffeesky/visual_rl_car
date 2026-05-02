import mujoco
import numpy as np
import cv2
import csv
import os
import math
import random
import xml.etree.ElementTree as ET

class DifferentialDriveCar:
    def __init__(self, template_xml="final_homework/car.xml", 
                 output_xml="final_homework/car_current.xml"):
        
        self.template_xml = template_xml
        self.output_xml = output_xml
        
        # 资源目录
        self.skybox_dir = "skybox" # mujoco是从当前目录加载，不能加final_homework
        self.floor_dir = "floor"
        
        # 加载可用资源
        self.skybox_textures,self.floor_textures=[],[]
        for item in os.listdir("final_homework/"+self.skybox_dir):
            if item.endswith(('.png')):
                self.skybox_textures.append(os.path.join(self.skybox_dir, item))
        for item in os.listdir("final_homework/"+self.floor_dir):
            if item.endswith(('.png')):
                self.floor_textures.append(os.path.join(self.floor_dir, item))
        
        # 生成初始XML并加载模型
        self.cam_width = 640
        self.cam_height = 480
        self.init_env(True)
        
        print(f"发现 {len(self.skybox_textures)} 个天空盒")
        print(f"发现 {len(self.floor_textures)} 个地面纹理")
    
    def _generate_xml(self, skybox_path=None, floor_path=None, 
                      light_pos=None, light_diffuse=None):
        """生成随机环境XML"""
        template_tree = ET.parse(self.template_xml)
        template_root = template_tree.getroot()
        template_asset = template_root.find('asset')
        template_worldbody = template_root.find('worldbody')
        
        # 修改天空盒纹理
        if skybox_path:
            for tex in template_asset.findall('texture'):
                if tex.get('type') == 'skybox':
                    tex.set('file', skybox_path)
                    tex.set('gridsize', '3 4')
                    tex.set('gridlayout', '.U..LFRB.D..')
                    break
        
        # 修改地面纹理
        if floor_path:
            for tex in template_asset.findall('texture'):
                if tex.get('name') == 'ground_tex':
                    tex.set('file', floor_path)
                    break
        
        # 修改光照
        if light_pos:
            for light in template_worldbody.findall('light'):
                if light.get('name') == 'main_light':
                    light.set('pos', f"{light_pos[0]} {light_pos[1]} {light_pos[2]}")
                    light.set('dir', f"{-light_pos[0]/5:.2f} {-light_pos[1]/5:.2f} -1")
                    break
        
        if light_diffuse:
            for light in template_worldbody.findall('light'):
                if light.get('name') == 'main_light':
                    light.set('diffuse', f"{light_diffuse[0]} {light_diffuse[1]} {light_diffuse[2]}")
                    break
        
        # 修改小车颜色
        for geom in template_root.findall(".//geom[@name='base']"):
            geom.set('rgba', f"{random.random():.3f} {random.random():.3f} {random.random():.3f} {1.0}")
        for geom in template_root.findall(".//geom[@name='camera_mount']"):
            geom.set('rgba', f"{random.random():.3f} {random.random():.3f} {random.random():.3f} {1.0}")
        
        # 保存最终XML
        template_tree.write(self.output_xml, encoding='utf-8', xml_declaration=True)
    
    def load_model(self):
        """重新加载模型"""
        if hasattr(self, 'renderer'):del self.renderer
        if hasattr(self, 'model'):del self.model
        if hasattr(self, 'data'):del self.data
        self.model = mujoco.MjModel.from_xml_path(self.output_xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.cam_height, width=self.cam_width)
        self._get_component_ids()
    
    def _get_component_ids(self):
        """获取组件ID"""
        self.left_motor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_motor")
        self.right_motor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_motor")
        self.left_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_wheel_joint")
        self.right_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_wheel_joint")
        self.target_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.camera_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "camera")
        self.roof_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "roof_cam")
        self.joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_freejoint")
    
    def randomize_environment(self):
        """随机化整个环境"""
        # 随机选择天空盒
        skybox = random.choice(self.skybox_textures) if self.skybox_textures else None
        # 随机选择地面纹理
        floor = random.choice(self.floor_textures) if self.floor_textures else None
        # 随机光照位置
        angle = random.uniform(0, 360)
        distance = random.uniform(3, 8)
        height = random.uniform(2, 6)
        light_pos = [math.cos(math.radians(angle)) * distance,
                     math.sin(math.radians(angle)) * distance, height]
        
        # 随机光照强度
        intensity = random.uniform(0.4, 1.0)
        light_diffuse = [intensity * 0.6, intensity * 0.6, intensity * 0.6]
        
        # 生成新XML
        self._generate_xml(
            skybox_path=skybox,
            floor_path=floor,
            light_pos=light_pos,
            light_diffuse=light_diffuse,
        )
        
        # 重新加载模型
        self.load_model()
    
    def set_motor_velocities(self, left_vel, right_vel):
        self.data.ctrl[self.left_motor_id] = left_vel
        self.data.ctrl[self.right_motor_id] = right_vel
    
    def get_wheel_velocities(self):
        return self.data.qvel[self.left_joint_id], self.data.qvel[self.right_joint_id]
    
    def get_camera_image(self):
        self.renderer.update_scene(self.data, camera="roof_cam")
        rgb = self.renderer.render()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def step(self, n_steps=1):
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
    
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.step(1)
    
    def get_relative_pos(self):
        target_pos = self.data.xpos[self.target_id]
        cam_pos = self.data.cam_xpos[self.roof_cam_id]
        cam_mat = self.data.xmat[self.camera_body_id].reshape(3, 3)
        world_vec = target_pos - cam_pos
        return cam_mat.T @ world_vec
    
    def randomize_target_pos(self, visable=True):
        cam_pos = self.data.cam_xpos[self.roof_cam_id]
        cam_mat = self.data.xmat[self.camera_body_id].reshape(3, 3)
        qpos_addr = self.model.jnt_qposadr[self.joint_id]
        target_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
        
        depth = random.uniform(0.25, 1.2)
        
        # 根据深度动态调整角度范围
        if depth < 0.5:
            max_angle = 0.5   # 浅深度：小角度
        elif depth < 0.8:
            max_angle = 0.6   # 中等深度：中等角度
        else:
            max_angle = 0.75   # 大深度：大角度
        angle_h = random.uniform(-max_angle, max_angle)
        angle_v = random.uniform(0.0, max_angle)  

        offset = np.array([-depth, 0.9 * depth * math.tan(angle_h), 0.8 * depth * math.tan(angle_v)], dtype=np.float32)
        
        target_world = cam_pos + cam_mat @ offset
        self.data.qpos[qpos_addr:qpos_addr+3] = target_world
        self.model.geom_rgba[target_geom_id, 3] = 1.0 if visable else 0.0
        self.step(5)
    
    def init_env(self, visable=True):
        self.randomize_environment()
        self.randomize_target_pos(visable)
    
    def collect_tracking_dataset(self, save_root="final_homework/vision/dataset", 
                                   num_steps=5000, env_change_interval=200):
        """收集数据集，每 env_change_interval 步更换环境"""
        # 创建目录...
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
            if step % env_change_interval == 0 and step > 0:
                print(f"\n--- 更换环境 (step {step}) ---")
                self.randomize_environment()
            
            self.set_motor_velocities(random.uniform(-1.5, 1.5), random.uniform(-1.5, 1.5))
            for _ in range(20):
                self.step()
            
            has_target = random.random() < 0.8
            self.randomize_target_pos(has_target)
            rel_cam = self.get_relative_pos()
            
            filename = f"img_{img_count:06d}.png" if has_target else f"empty_{img_count:06d}.png"
            
            if has_target:
                if random.random() < 0.1:
                    save_path = os.path.join(val_img_dir, filename)
                    val_writer.writerow([filename, rel_cam[0], rel_cam[1], rel_cam[2]])
                else:
                    save_path = os.path.join(train_img_dir, filename)
                    train_writer.writerow([filename, rel_cam[0], rel_cam[1], rel_cam[2]])
            else:
                save_path = os.path.join(empty_img_dir, filename)
                empty_writer.writerow([filename])
            
            image = self.get_camera_image()
            image = cv2.resize(image,(128,128))
            cv2.imwrite(save_path, image)
            img_count += 1
            
            if step % 100 == 0:
                print(f"Step {step}, saved {img_count} images")
        
        train_csv.close()
        val_csv.close()
        empty_csv.close()
        print(f"Finished. Total images: {img_count}")


if __name__ == "__main__":
    car = DifferentialDriveCar()
    car.collect_tracking_dataset("final_homework/vision/enhanced_dataset",num_steps=6000)
    # print("测试环境随机化...")
    # for i in range(1):
    #     print(f"\n--- 随机环境 {i+1} ---")
    #     car.init_env()
        
    #     img = car.get_camera_image()
    #     cv2.imshow(f"Environment {i+1}", img)
    #     cv2.waitKey(0)
    
    # cv2.destroyAllWindows()
