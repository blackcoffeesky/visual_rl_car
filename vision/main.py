import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.models as models
from torchvision.models import ResNet18_Weights, EfficientNet_B0_Weights
from camera_projection import CameraProjection
from torch.utils.data import Dataset, DataLoader
import random
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gc
MIN_DEPTH = 0.25
MAX_DEPTH = 1.2
EMPTY_RATIO = 0.2
IMG_SIZE = (128,128)
DATASET_PATH = "final_homework/vision/enhanced_dataset"

def img_enhance(image):
    # ========== 图像增强（模拟真实相机） ==========
    # 1. 高斯模糊（模拟相机对焦不准/运动模糊）
    if random.random() < 0.6:
        ksize = random.choice([3, 5, 7])
        sigma = random.uniform(1.0, 4.0)
        image = cv2.GaussianBlur(image, (ksize, ksize), sigma)
    
    # 2. 亮度调整（模拟光照变化）
    if random.random() < 0.4:
        brightness = random.uniform(0.5, 1.5)
        image = np.clip(image * brightness, 0, 255).astype(np.uint8)
    
    # 3. 对比度调整
    if random.random() < 0.3:
        contrast = random.uniform(0.8, 1.2)
        mean = np.mean(image, axis=(0, 1), keepdims=True)
        image = np.clip((image - mean) * contrast + mean, 0, 255).astype(np.uint8)
    
    # 4. 色彩抖动（轻微改变色调）
    if random.random() < 0.2:
        # HSV 空间调整饱和度
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        saturation_scale = random.uniform(0.8, 1.2)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_scale, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    
    # 5. 随机噪声（模拟传感器噪声）
    if random.random() < 0.2:
        noise = np.random.normal(0, random.uniform(2, 10), image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image

def precompute_labels(label_csv,empty_csv, output_path, cam_proj, max_samples=None):
    """
    一次性计算所有标签并保存为 .npz 文件
    参数:
    - label_csv: CSV 标签文件路径
    - empty_csv: 无目标物体 CSV路径 
    - data_dir: 图像目录（用于验证图片是否存在）
    - output_path: 输出 .npz 文件路径
    - cam_proj: CameraProjection 实例
    - max_samples: 最大样本数（None=全部，或指定数字）
    """
    print(f"Loading labels from {label_csv}...")
    labels = pd.read_csv(label_csv)
    empty_labels = pd.read_csv(empty_csv)
    n_positive = int((1 - EMPTY_RATIO) * max_samples)
    n_empty = int(EMPTY_RATIO * max_samples)
    # 可选：限制样本数
    if max_samples and len(labels)+len(empty_labels) > max_samples:
        labels = labels.sample(n= n_positive, random_state=42).reset_index(drop=True)
        empty_labels = empty_labels.sample(n=n_empty, random_state=42).reset_index(drop=True)
        print(f"Sampled {max_samples} from {len(labels)} total")
    
    # 提取原始数据
    filenames = labels['filename'].values
    xs = labels['x'].values.astype(np.float32)
    ys = labels['y'].values.astype(np.float32)
    zs = labels['z'].values.astype(np.float32)
    
    W_orig, H_orig = cam_proj.width, cam_proj.height
    total_n = n_positive + n_empty
    
    # 预分配数组 - 修复：需要为所有样本分配空间
    uv_norms = np.zeros((total_n, 2), dtype=np.float32)
    depths = np.zeros(total_n, dtype=np.float32)
    depth_norms = np.zeros(total_n, dtype=np.float32)
    valid_mask = np.zeros(total_n, dtype=bool)  # 默认为 False
    points_3d_all = np.zeros((total_n, 3), dtype=np.float32)
    all_filenames = []
    
    print(f"Processing {n_positive} positive samples...")
    for idx in range(n_positive):
        points_3d_cam = np.array([-xs[idx], ys[idx],zs[idx]], dtype=np.float32)
        uv, depth = cam_proj.project_3d_to_2d(points_3d_cam)
        uv_norms[idx] = uv / np.array([W_orig, H_orig])
        depths[idx] = depth
        depth_norms[idx] = np.clip((depth - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH), 0, 1)
        points_3d_all[idx] = points_3d_cam
        valid_mask[idx] = True  # 正样本标记为有效
        all_filenames.append(filenames[idx])
    
    print(f"Processing {n_empty} empty samples...")
    for idx in range(n_empty):
        file_idx = n_positive + idx
        filename = empty_labels.iloc[idx]['filename']
        all_filenames.append(filename)
        valid_mask[file_idx] = False
        uv_norms[file_idx] = [0.5, 0.5]
        depths[file_idx] = MIN_DEPTH
        depth_norms[file_idx] = 0.0
        points_3d_all[file_idx] = [0.0, 0.0, MIN_DEPTH]
    
    # 保存时使用 all_filenames 和 points_3d_all
    np.savez_compressed(
        output_path,
        uv_norms=uv_norms,
        depths=depths,
        depth_norms=depth_norms,
        valid_mask=valid_mask,
        points_3d=points_3d_all,  # 修复：使用 points_3d_all
        min_depth=MIN_DEPTH,
        max_depth=MAX_DEPTH,
        width=W_orig,
        height=H_orig,
        filenames=np.array(all_filenames, dtype=object),
    )
    # 释放原始数据
    del labels, xs, ys, zs
    gc.collect()
    
class Mujoco3DDataset(Dataset):
    def __init__(self, exist_img_dir,empty_img_dir, precomputed_path):
        self.data_dir = exist_img_dir
        self.empty_dir = empty_img_dir
        with np.load(precomputed_path,allow_pickle=True) as data:
            self.depth_min = float(data['min_depth'])
            self.depth_max = float(data['max_depth'])
            
            # 复制出需要的轻量数据（关闭文件后仍存在）
            self.uv_norms = data['uv_norms'].copy()  # [N, 2]
            self.depths = data['depths'].copy()      # [N]
            self.depth_norms = data['depth_norms'].copy()  # [N]
            self.valid_mask = data['valid_mask'].copy()    # [N]
            self.name = data['filenames'].copy()
            self.points_3d = data['points_3d'].copy()
        
        self.image_size = IMG_SIZE
        
    def __len__(self):
        return len(self.valid_mask)
    
    def __getitem__(self, idx):
        path = self.data_dir+'/'+self.name[idx] if self.valid_mask[idx] else self.empty_dir+'/'+self.name[idx]
        image = cv2.imread(path)

        if image is None:
            return self.__getitem__((idx + 1) % len(self))
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = img_enhance(image)
        image = cv2.resize(image, self.image_size)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'uv_norm': torch.from_numpy(self.uv_norms[idx]).float(),
            'depth_norm': torch.tensor([self.depth_norms[idx]]).float(),
            'depth': torch.tensor([self.depths[idx]]).float(),
            'points_3d': torch.from_numpy(self.points_3d[idx]).float(),
            'exist':torch.tensor([self.valid_mask[idx]]).float()
        }

class Mono3DDetector(nn.Module):
    """
        训练时使用
    """
    def __init__(self, backbone='resnet18', pretrained=True, device="cuda"):
        super().__init__()
        
        self.input_size = IMG_SIZE
        self.depth_min, self.depth_max = MIN_DEPTH, MAX_DEPTH
        # Backbone
        if backbone == 'resnet18':
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            self.feature_dim = 512
            self.backbone.fc = nn.Identity()
        elif backbone == 'efficientnet-b0':
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            self.feature_dim = 1280
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.backbone.to(device)

        # 共享特征处理
        self.shared_fc = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        ).to(device)
        
        # 分支1: 像素坐标预测 [0, 1]
        self.uv_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
            nn.Sigmoid()
        ).to(device)
        
        # 分支2: 深度预测 [0, 1]
        self.depth_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        ).to(device)

        # 分支3：置信度检测
        self.confidence_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        ).to(device)
        
    def forward(self, x):
        features = self.backbone(x)
        shared = self.shared_fc(features)
        uv_norm = self.uv_head(shared)
        depth_norm = self.depth_head(shared)
        confidence = self.confidence_head(shared)
        return uv_norm, depth_norm,confidence
    
class Mono3DLoss(nn.Module):
    def __init__(self, cam_proj:CameraProjection, lambda_uv=1.0, lambda_depth=1.0, lambda_3d=0.5, lambda_conf=1.0):
        super().__init__()
        
        self.cam_proj = cam_proj  # 传入相机投影对象
        self.image_size = IMG_SIZE
        self.depth_min, self.depth_max = MIN_DEPTH, MAX_DEPTH
        
        self.lambda_uv = lambda_uv
        self.lambda_depth = lambda_depth
        self.lambda_3d = lambda_3d
        self.lambda_conf = lambda_conf
        
    def forward(self, predictions, targets):
        """
        参数:
        - predictions: (uv_norm, depth_norm)
        - targets: 包含 'uv_norm', 'depth', 'points_3d' (相机坐标系下的3D点)
        """
        pred_uv, pred_depth_norm,pred_conf = predictions
        exists = targets['exists']  # [B, 1] 物体是否存在
        
        # ========== 1. 置信度损失 ==========
        loss_conf = F.binary_cross_entropy(pred_conf, exists)
        
        # ========== 2. 对于存在的物体，计算其他损失 ==========
        exist_mask = exists.squeeze(-1).bool()  # [B]
        if exist_mask.any():
            # 1. 像素坐标损失  
            pred_uv_pixel = pred_uv * torch.tensor(self.image_size, device=pred_uv.device)
            target_uv_pixel = targets['uv_norm'] * torch.tensor(self.image_size, device=pred_uv.device)
            loss_uv = F.smooth_l1_loss(pred_uv_pixel, target_uv_pixel)
            
            # 2. 深度损失
            pred_depth = pred_depth_norm * (self.depth_max - self.depth_min) + self.depth_min
            
            # 对数深度损失
            log_pred = torch.log(pred_depth + 1e-6)
            log_target = torch.log(targets['depth'] + 1e-6)
            loss_depth_log = F.mse_loss(log_pred, log_target)
            
            # 相对深度损失
            loss_depth_rel = torch.mean(
                torch.abs(pred_depth - targets['depth']) / (targets['depth'] + 1e-6)
            )
            loss_depth = loss_depth_log + 0.5 * loss_depth_rel
            
            # 3. 3D 坐标损失（新增）
            pred_points_3d = self.cam_proj.unproject_2d_to_3d(
                pred_uv_pixel[..., 0], 
                pred_uv_pixel[..., 1], 
                pred_depth[..., 0],
                is_tensor=True
            )
            target_points_3d = targets['points_3d']  # 需要预先计算并存储在数据集中
            
            # 3D 坐标损失 - 使用多种度量
            # a) L1 损失
            loss_3d_l1 = F.l1_loss(pred_points_3d, target_points_3d)
            
            # b) 欧氏距离损失（更符合几何意义）
            loss_3d_euclidean = torch.mean(torch.norm(pred_points_3d - target_points_3d, dim=-1))
            
            # 组合 3D 损失（可以调整权重）
            loss_3d = loss_3d_l1 + 0.5 * loss_3d_euclidean
        else:
            # 如果 batch 中没有存在的物体，这些损失为 0
            loss_uv = torch.tensor(0.0, device=pred_uv.device)
            loss_depth = torch.tensor(0.0, device=pred_uv.device)
            loss_3d = torch.tensor(0.0, device=pred_uv.device)

        # 总损失
        total_loss = (
            self.lambda_conf * loss_conf +
            self.lambda_uv * loss_uv +
            self.lambda_depth * loss_depth +
            self.lambda_3d * loss_3d
        )
        
        # 记录各项损失
        loss_dict = {
            'loss_conf': loss_conf.item(),
            'loss_uv': loss_uv.item(),
            'loss_depth': loss_depth.item(),
            'loss_3d': loss_3d.item(),
            'total_loss': total_loss.item()
        }
        
        return total_loss, loss_dict

def train(step,batch_size=128,precompute=False,model_path=None,load_size=5000):
    # 清空缓存
    gc.collect()
    torch.cuda.empty_cache()
    cp1,cp2 = CameraProjection(),CameraProjection(device="cuda")
    dataset_path = DATASET_PATH
    if(precompute):
        precompute_labels(dataset_path+"/3dlabel/train.csv",dataset_path+"/3dlabel/empty.csv",dataset_path+"/precomputed_labels.npz",cp1,load_size)
    dataset = Mujoco3DDataset(exist_img_dir=dataset_path+"/data/train",
                              empty_img_dir=dataset_path+"/data/empty",
                              precomputed_path=dataset_path+"/precomputed_labels.npz")
    dataloader = DataLoader(dataset,batch_size,shuffle=True,num_workers=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Mono3DDetector()
    if model_path:
        # 加载旧模型权重（只加载匹配的部分）
        old_state_dict = torch.load(model_path, map_location=device)
        model_state_dict = model.state_dict()
        
        # 过滤掉不匹配的键
        filtered_state_dict = {k: v for k, v in old_state_dict.items() 
                               if k in model_state_dict and v.shape == model_state_dict[k].shape}
        # 加载匹配的权重
        model_state_dict.update(filtered_state_dict)
        model.load_state_dict(model_state_dict)
    loss = Mono3DLoss(cam_proj=cp2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses=[]

    for i in range(step):
        tot_loss = 0
        for batch in dataloader:
            optimizer.zero_grad()
            images = batch['image'].to(device)
            targets = {
                'uv_norm': batch['uv_norm'].to(device),
                'depth': batch['depth'].to(device), 
                "points_3d":batch['points_3d'].to(device),
                'exists': batch['exist'].to(device)
            }
            # if(not torch.all(targets['uv_norm']<1)):
            #     print("no")

            uv_norm, depth_norm, confidence = model(images)
            tot_ls, _ = loss((uv_norm, depth_norm, confidence), targets)
            tot_ls.backward()
            optimizer.step()
            tot_loss+=_['total_loss']
              
        losses.append(tot_loss/dataset.__len__())
        print(f"step{i},loss:{tot_loss}")
    torch.save(model.state_dict(), f'final_homework/vision/model_{step}.pth')
    plt.plot(losses)
    plt.show()

class Mono3DDetector_Use():
    """
        使用训练好的模型
    """
    def __init__(self,cp:CameraProjection,model_path):
        self.model = Mono3DDetector(device='cpu')
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()
        self.cp = cp

    def forward(self,img,img_enhanced=True):
        # 预处理
        img_resized = cv2.resize(img, IMG_SIZE)
        if(img_enhanced):img_resized = img_enhance(img_resized)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(next(self.model.parameters()).device)
        
        # 推理
        with torch.no_grad():
            uv_norm, depth_norm, confidence = self.model(img_tensor)

        # 反归一化
        u = uv_norm[0, 0].item() * self.cp.width
        v = uv_norm[0, 1].item() * self.cp.height
        depth = depth_norm.item() * (MAX_DEPTH - MIN_DEPTH) + MIN_DEPTH
        
        pos_cam = self.cp.unproject_2d_to_3d(u, v, depth)
        # pos_cam[1] *= -1 # 模型训练的是左手系，强化学习的模型也是左手系，不用取负
        return pos_cam,confidence
    
if __name__=="__main__":
    # train(15,350,False,"final_homework\\vision\\models&loss_history\\model_15(v5).pth",5000) 
    model=Mono3DDetector(device='cpu')
    model.load_state_dict(torch.load("final_homework/vision/model_15.pth"))
    model.eval() 
    cp = CameraProjection()
    targets = pd.read_csv(DATASET_PATH+"/3dlabel/val.csv")
    x,y,z=0.0,0.0,0.0
    cnt = 0
    for i in range(targets.shape[0]):
        img = cv2.imread(DATASET_PATH+"/data/val/"+targets.iloc[i]['filename'])
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        image = img_enhance(image)
        image = cv2.resize(image, IMG_SIZE)
        img = image
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image = image.unsqueeze(0)
        with torch.no_grad():
            uv_norm,depth_norm,conf = model.forward(image)
        if(conf<0.5):
            # cv2.imshow("test",img)
            # cv2.waitKey(0)
            cnt+=1
            continue
        u = uv_norm[0, 0].item() * cp.width
        v = uv_norm[0, 1].item() * cp.height
        
        depth = depth_norm.item() * (MAX_DEPTH - MIN_DEPTH) + MIN_DEPTH
        pos3d = cp.unproject_2d_to_3d(u, v, depth)
        # print(pos3d)
        cur = targets.iloc[i]
        true_x = -float(cur['x'])  # 深度（转正）
        true_y = float(cur['y'])
        true_z = float(cur['z'])
        x+=abs(true_x-pos3d[0])
        y+=abs(true_y-pos3d[1])
        z+=abs(true_z-pos3d[2])
        # # 打印预测结果
        # print(f"\n样本 {i}:")
        # print(f"  预测 3D (相机坐标系): {pos3d}")
        # print(f"  预测 UV: ({u:.1f}, {v:.1f}), Depth: {depth:.3f}")

        # print(f"  真实 3D: [{true_y},{true_z},{true_x}]")
        # pos = cp.project_3d_to_2d(np.array((true_y,true_z,true_x)))
        # print(f"真实UV:{pos}")
        
    print("3d坐标误差平均： ",x/300,y/300,z/300)
    print("target invisable:",cnt)
    targets = pd.read_csv(DATASET_PATH+"/3dlabel/empty.csv")
    cnt=0
    for i in range(50):
        img = cv2.imread(DATASET_PATH+"/data/empty/"+targets.iloc[i]['filename'])
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMG_SIZE)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image = image.unsqueeze(0)
        with torch.no_grad():
            uv_norm,depth_norm,conf = model.forward(image)
        if(conf<0.5):
            # print("target dont exists!")
            cnt+=1
            continue
    print("不存在的图像有：",cnt)


