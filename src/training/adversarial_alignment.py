"""
对抗性对齐模块
使用GAN策略对齐教师模型与学生模型的输出分布
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union, Tuple, Any
from dataclasses import dataclass


@dataclass
class AdversarialOutput:
    """对抗性对齐输出"""
    generator_loss: Optional[torch.Tensor] = None
    discriminator_loss: Optional[torch.Tensor] = None
    feature_matching_loss: Optional[torch.Tensor] = None
    real_score: Optional[torch.Tensor] = None
    fake_score: Optional[torch.Tensor] = None
    discriminator_features: Optional[List[torch.Tensor]] = None


class NLayerDiscriminator(nn.Module):
    """
    多层判别器 (PatchGAN)
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_layers: int = 3,
        norm_type: str = "instance",
        use_sigmoid: bool = False
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_layers = num_layers
        self.use_sigmoid = use_sigmoid
        
        if norm_type == "instance":
            norm_layer = nn.InstanceNorm2d
        elif norm_type == "batch":
            norm_layer = nn.BatchNorm2d
        else:
            norm_layer = nn.Identity
        
        layers = []
        layers.append(
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1)
        )
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        current_channels = base_channels
        for i in range(1, num_layers):
            next_channels = base_channels * min(2 ** i, 8)
            layers.append(
                nn.Conv2d(current_channels, next_channels, kernel_size=4, stride=2, padding=1)
            )
            if norm_layer is not nn.Identity:
                layers.append(norm_layer(next_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            current_channels = next_channels
        
        next_channels = base_channels * min(2 ** num_layers, 8)
        layers.append(
            nn.Conv2d(current_channels, next_channels, kernel_size=4, stride=1, padding=1)
        )
        if norm_layer is not nn.Identity:
            layers.append(norm_layer(next_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        current_channels = next_channels
        
        layers.append(
            nn.Conv2d(current_channels, 1, kernel_size=4, stride=1, padding=1)
        )
        
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        
        self.model = nn.Sequential(*layers)
        self._feature_layers = self._get_feature_layers()
    
    def _get_feature_layers(self) -> List[int]:
        """获取用于特征匹配的层索引"""
        feature_layers = []
        for i, layer in enumerate(self.model):
            if isinstance(layer, nn.LeakyReLU):
                feature_layers.append(i)
        return feature_layers[:-1]
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        前向传播
        """
        if not return_features:
            return self.model(x)
        
        features = []
        h = x
        
        for i, layer in enumerate(self.model):
            h = layer(h)
            if i in self._feature_layers:
                features.append(h)
        
        return h, features


class MultiScaleDiscriminator(nn.Module):
    """
    多尺度判别器
    在不同分辨率下进行判别
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_discriminators: int = 3,
        num_layers: int = 3,
        norm_type: str = "instance"
    ):
        super().__init__()
        
        self.num_discriminators = num_discriminators
        
        self.discriminators = nn.ModuleList()
        for i in range(num_discriminators):
            self.discriminators.append(
                NLayerDiscriminator(
                    in_channels=in_channels,
                    base_channels=base_channels,
                    num_layers=num_layers,
                    norm_type=norm_type,
                    use_sigmoid=False
                )
            )
        
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], List[List[torch.Tensor]]]]:
        """
        前向传播
        """
        outputs = []
        all_features = []
        
        h = x
        for i, disc in enumerate(self.discriminators):
            if return_features:
                output, features = disc(h, return_features=True)
                outputs.append(output)
                all_features.append(features)
            else:
                output = disc(h, return_features=False)
                outputs.append(output)
            
            if i < self.num_discriminators - 1:
                h = self.downsample(h)
        
        if return_features:
            return outputs, all_features
        return outputs


class AdversarialLoss(nn.Module):
    """
    对抗损失
    支持多种GAN损失类型
    """
    
    def __init__(self, gan_type: str = "lsgan", target_real_label: float = 1.0, target_fake_label: float = 0.0):
        super().__init__()
        
        self.gan_type = gan_type
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        
        if gan_type == "lsgan":
            self.loss = nn.MSELoss()
        elif gan_type == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_type == "hinge":
            self.loss = None
        else:
            self.loss = nn.MSELoss()
    
    def get_target_tensor(self, input_tensor: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        """获取目标张量"""
        target = self.real_label if target_is_real else self.fake_label
        return target.expand_as(input_tensor)
    
    def __call__(
        self,
        prediction: torch.Tensor,
        target_is_real: bool,
        for_discriminator: bool = True
    ) -> torch.Tensor:
        """计算损失"""
        if self.gan_type == "hinge":
            if for_discriminator:
                if target_is_real:
                    loss = F.relu(1.0 - prediction).mean()
                else:
                    loss = F.relu(1.0 + prediction).mean()
            else:
                loss = -prediction.mean()
            return loss
        
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        return self.loss(prediction, target_tensor)


class FeatureMatchingLoss(nn.Module):
    """
    特征匹配损失
    对齐真实样本和生成样本在判别器中间层的特征
    """
    
    def __init__(self, loss_type: str = "l1"):
        super().__init__()
        
        if loss_type == "l1":
            self.loss_fn = F.l1_loss
        elif loss_type == "mse":
            self.loss_fn = F.mse_loss
        else:
            self.loss_fn = F.l1_loss
    
    def forward(
        self,
        real_features: List[List[torch.Tensor]],
        fake_features: List[List[torch.Tensor]],
        weights: Optional[List[float]] = None
    ) -> torch.Tensor:
        """
        计算特征匹配损失
        """
        if weights is None:
            weights = [1.0 / len(real_features)] * len(real_features)
        
        total_loss = 0.0
        num_scales = len(real_features)
        
        for scale_idx, (real_feat_scale, fake_feat_scale) in enumerate(zip(real_features, fake_features)):
            scale_loss = 0.0
            num_layers = len(real_feat_scale)
            
            for layer_idx, (real_feat, fake_feat) in enumerate(zip(real_feat_scale, fake_feat_scale)):
                real_feat_detached = real_feat.detach()
                
                layer_loss = self.loss_fn(fake_feat, real_feat_detached)
                scale_loss = scale_loss + layer_loss / num_layers
            
            total_loss = total_loss + weights[scale_idx] * scale_loss
        
        return total_loss / num_scales


class AdversarialAligner(nn.Module):
    """
    对抗性对齐器
    使用GAN策略对齐教师模型与学生模型的输出分布
    """
    
    def __init__(
        self,
        use_gan: bool = True,
        gan_type: str = "lsgan",
        disc_model: str = "patchgan",
        disc_in_channels: int = 3,
        disc_num_layers: int = 3,
        disc_base_channels: int = 64,
        adv_weight: float = 0.1,
        use_feature_matching: bool = True,
        fm_weight: float = 10.0,
        num_discriminators: int = 3,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_gan = use_gan
        self.adv_weight = adv_weight
        self.use_feature_matching = use_feature_matching
        self.fm_weight = fm_weight
        
        if not use_gan:
            self.discriminator = None
            self.adv_loss = None
            self.fm_loss = None
            return
        
        if disc_model == "multiscale":
            self.discriminator = MultiScaleDiscriminator(
                in_channels=disc_in_channels,
                base_channels=disc_base_channels,
                num_discriminators=num_discriminators,
                num_layers=disc_num_layers
            )
        else:
            self.discriminator = NLayerDiscriminator(
                in_channels=disc_in_channels,
                base_channels=disc_base_channels,
                num_layers=disc_num_layers,
                use_sigmoid=False
            )
        
        self.adv_loss = AdversarialLoss(gan_type=gan_type)
        
        if use_feature_matching:
            self.fm_loss = FeatureMatchingLoss(loss_type="l1")
        else:
            self.fm_loss = None
    
    def compute_discriminator_loss(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算判别器损失
        """
        if not self.use_gan or self.discriminator is None:
            zero_loss = torch.tensor(0.0, device=real_images.device)
            return zero_loss, zero_loss, zero_loss
        
        if isinstance(self.discriminator, MultiScaleDiscriminator):
            real_outputs = self.discriminator(real_images, return_features=False)
            fake_outputs = self.discriminator(fake_images.detach(), return_features=False)
            
            loss_real = 0.0
            loss_fake = 0.0
            
            for real_out, fake_out in zip(real_outputs, fake_outputs):
                loss_real = loss_real + self.adv_loss(real_out, True, for_discriminator=True)
                loss_fake = loss_fake + self.adv_loss(fake_out, False, for_discriminator=True)
            
            loss_real = loss_real / len(real_outputs)
            loss_fake = loss_fake / len(fake_outputs)
            
            avg_real_score = sum([out.mean() for out in real_outputs]) / len(real_outputs)
            avg_fake_score = sum([out.mean() for out in fake_outputs]) / len(fake_outputs)
        
        else:
            real_output = self.discriminator(real_images, return_features=False)
            fake_output = self.discriminator(fake_images.detach(), return_features=False)
            
            loss_real = self.adv_loss(real_output, True, for_discriminator=True)
            loss_fake = self.adv_loss(fake_output, False, for_discriminator=True)
            
            avg_real_score = real_output.mean()
            avg_fake_score = fake_output.mean()
        
        total_loss = (loss_real + loss_fake) * 0.5
        
        return total_loss, avg_real_score, avg_fake_score
    
    def compute_generator_loss(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        计算生成器（学生模型）损失
        """
        if not self.use_gan or self.discriminator is None:
            zero_loss = torch.tensor(0.0, device=real_images.device)
            return zero_loss, zero_loss, None
        
        adv_loss = 0.0
        fm_loss = None
        
        if self.use_feature_matching and self.fm_loss is not None:
            if isinstance(self.discriminator, MultiScaleDiscriminator):
                fake_outputs, fake_features = self.discriminator(fake_images, return_features=True)
                real_outputs, real_features = self.discriminator(real_images, return_features=True)
                
                for fake_out in fake_outputs:
                    adv_loss = adv_loss + self.adv_loss(fake_out, True, for_discriminator=False)
                
                adv_loss = adv_loss / len(fake_outputs)
                fm_loss = self.fm_loss(real_features, fake_features)
                
            else:
                fake_output, fake_features = self.discriminator(fake_images, return_features=True)
                real_output, real_features = self.discriminator(real_images, return_features=True)
                
                adv_loss = self.adv_loss(fake_output, True, for_discriminator=False)
                
                real_features_list = [real_features]
                fake_features_list = [fake_features]
                fm_loss = self.fm_loss(real_features_list, fake_features_list)
        
        else:
            if isinstance(self.discriminator, MultiScaleDiscriminator):
                fake_outputs = self.discriminator(fake_images, return_features=False)
                
                for fake_out in fake_outputs:
                    adv_loss = adv_loss + self.adv_loss(fake_out, True, for_discriminator=False)
                
                adv_loss = adv_loss / len(fake_outputs)
            else:
                fake_output = self.discriminator(fake_images, return_features=False)
                adv_loss = self.adv_loss(fake_output, True, for_discriminator=False)
        
        weighted_adv_loss = adv_loss * self.adv_weight
        weighted_fm_loss = fm_loss * self.fm_weight if fm_loss is not None else None
        
        return weighted_adv_loss, adv_loss, weighted_fm_loss
    
    def forward(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        mode: str = "both"
    ) -> AdversarialOutput:
        """
        完整的对抗性对齐流程
        
        Args:
            real_images: 真实图像/教师模型生成的图像
            fake_images: 学生模型生成的图像
            mode: 模式 ('discriminator', 'generator', 'both')
        """
        if not self.use_gan:
            return AdversarialOutput()
        
        disc_loss = None
        gen_loss = None
        fm_loss = None
        real_score = None
        fake_score = None
        disc_features = None
        
        if mode in ['discriminator', 'both']:
            disc_loss, real_score, fake_score = self.compute_discriminator_loss(
                real_images, fake_images
            )
        
        if mode in ['generator', 'both']:
            gen_loss, raw_adv_loss, fm_loss = self.compute_generator_loss(
                real_images, fake_images
            )
        
        return AdversarialOutput(
            generator_loss=gen_loss,
            discriminator_loss=disc_loss,
            feature_matching_loss=fm_loss,
            real_score=real_score,
            fake_score=fake_score,
            discriminator_features=disc_features
        )
    
    def get_discriminator_parameters(self) -> List[nn.Parameter]:
        """获取判别器参数"""
        if self.discriminator is None:
            return []
        return list(self.discriminator.parameters())
