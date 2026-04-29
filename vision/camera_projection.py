import numpy as np
import torch
import mujoco
import pandas as pd

class CameraProjection:
    """
        注意，这里z轴是深度，x是宽度，y是高度（cp）
        在实际使用中x是深度，y是宽度，z是高度（cam）
        要通过_cp_to和_to_cp转换
    """
    def __init__(self, xml_path="final_homework/car.xml", cam_name="roof_cam", device='cpu'):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        # 获取相机 ID
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.camera_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "camera")
        
        # 获取图像尺寸
        self.width = self.model.vis.global_.offwidth
        self.height = self.model.vis.global_.offheight
        
        # 计算内参矩阵
        self.K = self._compute_intrinsics()
        
        # 预存 tensor 版本的内参（用于 torch 模式）
        self.device = device
        self.K_tensor = torch.tensor(self.K, dtype=torch.float32, device=device)
        
    def _compute_intrinsics(self):
        """从 MuJoCo 相机参数计算内参矩阵"""
        cam = self.model.cam(self.cam_id)
        
        # 获取垂直视场角（度）转弧度
        fovy = np.radians(cam.fovy[0])
        
        # 计算焦距（以像素为单位）
        f = (self.height / 2.0) / np.tan(fovy / 2.0)
        
        # 主点通常在图像中心
        cx = self.width / 2.0
        cy = self.height / 2.0
        
        # 构建内参矩阵
        K = np.array([
            [f, 0, cx],
            [0, f, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        return K
    
    def _cp_to(self,points_3d_cp):
        points_3d_cam = np.zeros_like(points_3d_cp)
        points_3d_cam[...,0] = points_3d_cp[...,2]
        points_3d_cam[...,1] = points_3d_cp[...,0]
        points_3d_cam[...,2] = points_3d_cp[...,1]
        return points_3d_cam

    def _to_cp(self,points_3d_cam):
        points_3d_cp = np.zeros_like(points_3d_cam)
        points_3d_cp[...,0] = points_3d_cam[...,1]
        points_3d_cp[...,1] = points_3d_cam[...,2]
        points_3d_cp[...,2] = points_3d_cam[...,0]
        return points_3d_cp

    def project_3d_to_2d(self, points_3d_cam, return_tensor=False):
        """
        将相机坐标系下的 3D 点投影到像素坐标
        
        参数:
        - points_3d_cam: [N, 3] 或 [3] 相机坐标系下的点 (numpy 或 torch tensor)
        - return_tensor: 是否返回 torch tensor（否则返回 numpy）
        
        返回:
        - uv: [N, 2] 或 [2] 像素坐标
        - depth: [N] 或 float 深度值（Z坐标）
        """
        # 统一转为 numpy 处理（投影计算用 numpy 更快）
        points_3d_cp = self._to_cp(points_3d_cam)
        is_tensor = torch.is_tensor(points_3d_cp)
        if is_tensor:
            points_np = points_3d_cp.detach().cpu().numpy()
        else:
            points_np = points_3d_cp
        
        points = np.atleast_2d(points_np)
        
        X = points[:, 0]
        Y = points[:, 1]
        Z = points[:, 2]
        
        # 透视投影
        u = np.zeros_like(Z)
        v = np.zeros_like(Z)
        u = (self.K[0, 0] * X / Z + self.K[0, 2])
        v = (self.K[1, 1] * Y / Z + self.K[1, 2])
        uv = np.stack([u, v], axis=-1)
        
        # 根据输入类型返回
        if is_tensor and return_tensor:
            uv = torch.from_numpy(uv).to(points_3d_cp.device)
            depth = torch.from_numpy(Z).to(points_3d_cp.device)
            if points_3d_cp.ndim == 1:
                return uv[0], depth[0]
            return uv, depth
        else:
            if points_3d_cp.ndim == 1:
                return uv[0], Z[0]
            return uv, Z
    
    def unproject_2d_to_3d(self, u, v, depth, return_tensor=False):
        """
        从像素坐标和深度反算相机坐标系下的 3D 点
        
        参数:
        - u, v: 像素坐标（可以是标量或数组，numpy 或 torch tensor）
        - depth: 深度值（可以是标量或数组）
        - return_tensor: 是否返回 torch tensor（否则返回 numpy）
        
        返回:
        - points_3d_cam: [..., 3] 相机坐标系下的点
        """
        # 检测输入类型
        is_tensor = torch.is_tensor(u) or torch.is_tensor(v) or torch.is_tensor(depth)
        
        # 统一转为 numpy 处理
        if torch.is_tensor(u):
            u_np = u.detach().cpu().numpy()
        else:
            u_np = np.asarray(u)
            
        if torch.is_tensor(v):
            v_np = v.detach().cpu().numpy()
        else:
            v_np = np.asarray(v)
            
        if torch.is_tensor(depth):
            depth_np = depth.detach().cpu().numpy()
        else:
            depth_np = np.asarray(depth)
        
        # 反投影公式
        X = (u_np - self.K[0, 2]) * depth_np / self.K[0, 0]
        Y = (v_np - self.K[1, 2]) * depth_np / self.K[1, 1]
        Z = depth_np
        
        points_3d = np.stack([X, Y, Z], axis=-1).astype(np.float32)
        
        # 根据请求返回类型
        if is_tensor and return_tensor:
            # 获取原始设备
            if torch.is_tensor(u):
                device = u.device
            elif torch.is_tensor(v):
                device = v.device
            else:
                device = depth.device
            points_3d = torch.from_numpy(points_3d).to(device)
        
        return self._cp_to(points_3d)
    
    def get_intrinsics(self, as_tensor=False):
        """获取相机内参"""
        if as_tensor:
            return self.K_tensor.clone()
        return self.K.copy()