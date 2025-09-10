"""
质量控制器 - 评估和控制图像生成质量
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageStat
from typing import Dict, List, Tuple, Optional, Any
import math
from dataclasses import dataclass
from enum import Enum


class QualityLevel(Enum):
    """质量等级"""
    POOR = "poor"
    BELOW_AVERAGE = "below_average"
    AVERAGE = "average"
    GOOD = "good"
    EXCELLENT = "excellent"


@dataclass
class QualityMetrics:
    """质量指标"""
    overall_score: float
    technical_score: float
    aesthetic_score: float
    content_score: float
    
    # 技术指标
    sharpness: float
    noise_level: float
    contrast: float
    brightness: float
    color_balance: float
    
    # 美学指标
    composition: float
    color_harmony: float
    lighting: float
    
    # 内容指标
    subject_clarity: float
    background_quality: float
    detail_richness: float
    
    # 质量等级
    quality_level: QualityLevel
    recommendations: List[str]


class QualityController:
    """质量控制器"""
    
    def __init__(self):
        """初始化质量控制器"""
        self.quality_thresholds = {
            "sharpness_min": 0.3,
            "noise_max": 0.25,
            "contrast_min": 0.4,
            "brightness_range": (0.2, 0.8),
            "color_balance_tolerance": 0.3
        }
        
        # 美学评估权重
        self.aesthetic_weights = {
            "composition": 0.3,
            "color_harmony": 0.25,
            "lighting": 0.25,
            "subject_clarity": 0.2
        }
    
    def evaluate_image(self, image: Image.Image) -> QualityMetrics:
        """
        全面评估图像质量
        
        Args:
            image: 输入图像
            
        Returns:
            QualityMetrics: 质量评估结果
        """
        # 确保图像是RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 转换为numpy数组和OpenCV格式
        np_image = np.array(image)
        cv_image = cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)
        gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # 技术质量评估
        sharpness = self._evaluate_sharpness(gray_image)
        noise_level = self._evaluate_noise(gray_image)
        contrast = self._evaluate_contrast(gray_image)
        brightness = self._evaluate_brightness(gray_image)
        color_balance = self._evaluate_color_balance(np_image)
        
        # 美学质量评估
        composition = self._evaluate_composition(gray_image)
        color_harmony = self._evaluate_color_harmony(np_image)
        lighting = self._evaluate_lighting(np_image)
        
        # 内容质量评估
        subject_clarity = self._evaluate_subject_clarity(gray_image)
        background_quality = self._evaluate_background_quality(gray_image)
        detail_richness = self._evaluate_detail_richness(gray_image)
        
        # 计算综合分数
        technical_score = self._calculate_technical_score(
            sharpness, noise_level, contrast, brightness, color_balance
        )
        
        aesthetic_score = self._calculate_aesthetic_score(
            composition, color_harmony, lighting, subject_clarity
        )
        
        content_score = self._calculate_content_score(
            subject_clarity, background_quality, detail_richness
        )
        
        overall_score = (technical_score * 0.4 + aesthetic_score * 0.4 + content_score * 0.2)
        
        # 确定质量等级
        quality_level = self._determine_quality_level(overall_score)
        
        # 生成改进建议
        recommendations = self._generate_recommendations(
            sharpness, noise_level, contrast, brightness, color_balance,
            composition, color_harmony, lighting
        )
        
        return QualityMetrics(
            overall_score=overall_score,
            technical_score=technical_score,
            aesthetic_score=aesthetic_score,
            content_score=content_score,
            sharpness=sharpness,
            noise_level=noise_level,
            contrast=contrast,
            brightness=brightness,
            color_balance=color_balance,
            composition=composition,
            color_harmony=color_harmony,
            lighting=lighting,
            subject_clarity=subject_clarity,
            background_quality=background_quality,
            detail_richness=detail_richness,
            quality_level=quality_level,
            recommendations=recommendations
        )
    
    def _evaluate_sharpness(self, gray_image: np.ndarray) -> float:
        """评估图像清晰度"""
        # 使用Laplacian算子计算清晰度
        laplacian_var = cv2.Laplacian(gray_image, cv2.CV_64F).var()
        
        # 使用Sobel算子作为补充
        sobelx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobelx**2 + sobely**2).mean()
        
        # 归一化分数
        sharpness_score = min(1.0, (laplacian_var + sobel_magnitude) / 10000)
        
        return sharpness_score
    
    def _evaluate_noise(self, gray_image: np.ndarray) -> float:
        """评估图像噪声"""
        # 使用高斯滤波去噪，然后计算差异
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        noise = np.abs(gray_image.astype(np.float32) - blurred.astype(np.float32))
        noise_level = noise.mean() / 255.0
        
        return min(1.0, noise_level)
    
    def _evaluate_contrast(self, gray_image: np.ndarray) -> float:
        """评估图像对比度"""
        # 计算标准差作为对比度指标
        contrast = np.std(gray_image) / 255.0
        
        # 使用直方图分析
        hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256])
        hist_contrast = np.std(hist) / np.max(hist) if np.max(hist) > 0 else 0
        
        # 结合两种方法
        final_contrast = (contrast + hist_contrast * 0.1) / 1.1
        
        return min(1.0, final_contrast * 2)  # 增强对比度权重
    
    def _evaluate_brightness(self, gray_image: np.ndarray) -> float:
        """评估图像亮度"""
        mean_brightness = np.mean(gray_image) / 255.0
        
        # 理想亮度范围是0.3-0.7
        if 0.3 <= mean_brightness <= 0.7:
            brightness_score = 1.0
        elif mean_brightness < 0.3:
            brightness_score = mean_brightness / 0.3
        else:  # mean_brightness > 0.7
            brightness_score = (1.0 - mean_brightness) / 0.3
        
        return max(0.0, brightness_score)
    
    def _evaluate_color_balance(self, rgb_image: np.ndarray) -> float:
        """评估色彩平衡"""
        # 计算RGB通道的均值
        r_mean = np.mean(rgb_image[:, :, 0])
        g_mean = np.mean(rgb_image[:, :, 1])
        b_mean = np.mean(rgb_image[:, :, 2])
        
        # 计算通道间的差异
        max_mean = max(r_mean, g_mean, b_mean)
        min_mean = min(r_mean, g_mean, b_mean)
        
        if max_mean > 0:
            color_balance = 1.0 - (max_mean - min_mean) / max_mean
        else:
            color_balance = 1.0
        
        return color_balance
    
    def _evaluate_composition(self, gray_image: np.ndarray) -> float:
        """评估构图质量"""
        height, width = gray_image.shape
        
        # 三分法线条
        third_lines_v = [width // 3, 2 * width // 3]
        third_lines_h = [height // 3, 2 * height // 3]
        
        # 计算三分法交点附近的兴趣点
        composition_score = 0.0
        
        # 使用Harris角点检测
        corners = cv2.goodFeaturesToTrack(gray_image, maxCorners=100, qualityLevel=0.01, minDistance=10)
        
        if corners is not None:
            for corner in corners:
                x, y = corner.ravel()
                
                # 检查是否接近三分法线
                for v_line in third_lines_v:
                    if abs(x - v_line) < width * 0.05:
                        composition_score += 0.1
                
                for h_line in third_lines_h:
                    if abs(y - h_line) < height * 0.05:
                        composition_score += 0.1
        
        # 检查中心对称性
        center_x, center_y = width // 2, height // 2
        left_half = gray_image[:, :center_x]
        right_half = gray_image[:, center_x:]
        right_half_flipped = np.fliplr(right_half)
        
        if left_half.shape == right_half_flipped.shape:
            symmetry = 1.0 - np.mean(np.abs(left_half.astype(np.float32) - right_half_flipped.astype(np.float32))) / 255.0
            composition_score += symmetry * 0.3
        
        return min(1.0, composition_score)
    
    def _evaluate_color_harmony(self, rgb_image: np.ndarray) -> float:
        """评估色彩和谐度"""
        # 转换到HSV色彩空间
        hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        hue_channel = hsv_image[:, :, 0]
        
        # 计算主要色调
        hue_hist = cv2.calcHist([hue_channel], [0], None, [180], [0, 180])
        dominant_hues = np.argsort(hue_hist.flatten())[-5:]  # 前5个主要色调
        
        # 计算色调分布的均匀性
        hue_variance = np.var(hue_hist)
        harmony_score = 1.0 / (1.0 + hue_variance / 10000)
        
        # 检查互补色和类似色
        for i, hue1 in enumerate(dominant_hues):
            for hue2 in dominant_hues[i+1:]:
                hue_diff = abs(hue1 - hue2)
                hue_diff = min(hue_diff, 180 - hue_diff)  # 处理色相环形特性
                
                # 互补色 (差异约90度)
                if 80 <= hue_diff <= 100:
                    harmony_score += 0.2
                # 类似色 (差异小于30度)
                elif hue_diff <= 30:
                    harmony_score += 0.1
        
        return min(1.0, harmony_score)
    
    def _evaluate_lighting(self, rgb_image: np.ndarray) -> float:
        """评估光照质量"""
        # 转换到LAB色彩空间
        lab_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        l_channel = lab_image[:, :, 0]
        
        # 计算光照分布
        light_histogram = cv2.calcHist([l_channel], [0], None, [256], [0, 256])
        
        # 检查光照的动态范围
        min_light = np.min(l_channel)
        max_light = np.max(l_channel)
        dynamic_range = (max_light - min_light) / 255.0
        
        # 检查光照梯度
        grad_x = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(l_channel, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        gradient_score = np.mean(gradient_magnitude) / 255.0
        
        # 计算光照均匀性
        mean_light = np.mean(l_channel)
        light_variance = np.var(l_channel)
        uniformity = 1.0 / (1.0 + light_variance / 10000)
        
        # 综合评分
        lighting_score = (dynamic_range * 0.4 + gradient_score * 0.3 + uniformity * 0.3)
        
        return min(1.0, lighting_score)
    
    def _evaluate_subject_clarity(self, gray_image: np.ndarray) -> float:
        """评估主体清晰度"""
        # 使用边缘检测评估主体轮廓
        edges = cv2.Canny(gray_image, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # 使用梯度强度评估细节
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        detail_richness = np.mean(gradient_magnitude) / 255.0
        
        # 结合边缘密度和细节丰富度
        subject_clarity = (edge_density * 0.6 + detail_richness * 0.4)
        
        return min(1.0, subject_clarity * 5)  # 增强权重
    
    def _evaluate_background_quality(self, gray_image: np.ndarray) -> float:
        """评估背景质量"""
        height, width = gray_image.shape
        
        # 假设背景主要在边缘区域
        border_width = min(width // 10, height // 10)
        
        # 提取边缘区域
        top_border = gray_image[:border_width, :]
        bottom_border = gray_image[-border_width:, :]
        left_border = gray_image[:, :border_width]
        right_border = gray_image[:, -border_width:]
        
        # 计算背景区域的一致性
        background_regions = [top_border, bottom_border, left_border, right_border]
        background_variances = [np.var(region) for region in background_regions]
        
        # 低方差表示背景均匀（高质量）
        avg_variance = np.mean(background_variances)
        background_score = 1.0 / (1.0 + avg_variance / 1000)
        
        return background_score
    
    def _evaluate_detail_richness(self, gray_image: np.ndarray) -> float:
        """评估细节丰富度"""
        # 使用多尺度边缘检测
        detail_scores = []
        
        for ksize in [3, 5, 7]:
            grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=ksize)
            grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=ksize)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            detail_scores.append(np.mean(gradient_magnitude))
        
        # 使用纹理分析
        # 计算局部二值模式(LBP)的方差
        height, width = gray_image.shape
        lbp_variance = 0
        
        for y in range(1, height-1):
            for x in range(1, width-1):
                center = gray_image[y, x]
                neighbors = [
                    gray_image[y-1, x-1], gray_image[y-1, x], gray_image[y-1, x+1],
                    gray_image[y, x+1], gray_image[y+1, x+1], gray_image[y+1, x],
                    gray_image[y+1, x-1], gray_image[y, x-1]
                ]
                
                lbp_value = sum([1 if neighbor >= center else 0 for neighbor in neighbors])
                lbp_variance += lbp_value
        
        lbp_variance /= ((height-2) * (width-2) * 8)  # 归一化
        
        # 结合梯度和纹理信息
        detail_richness = (np.mean(detail_scores) / 255.0 * 0.7 + lbp_variance * 0.3)
        
        return min(1.0, detail_richness * 2)
    
    def _calculate_technical_score(
        self, 
        sharpness: float, 
        noise_level: float, 
        contrast: float, 
        brightness: float, 
        color_balance: float
    ) -> float:
        """计算技术质量分数"""
        # 噪声是负面因素，需要反向计算
        noise_score = 1.0 - noise_level
        
        # 权重分配
        weights = {
            "sharpness": 0.3,
            "noise": 0.2,
            "contrast": 0.25,
            "brightness": 0.15,
            "color_balance": 0.1
        }
        
        technical_score = (
            sharpness * weights["sharpness"] +
            noise_score * weights["noise"] +
            contrast * weights["contrast"] +
            brightness * weights["brightness"] +
            color_balance * weights["color_balance"]
        )
        
        return technical_score
    
    def _calculate_aesthetic_score(
        self,
        composition: float,
        color_harmony: float,
        lighting: float,
        subject_clarity: float
    ) -> float:
        """计算美学质量分数"""
        aesthetic_score = (
            composition * self.aesthetic_weights["composition"] +
            color_harmony * self.aesthetic_weights["color_harmony"] +
            lighting * self.aesthetic_weights["lighting"] +
            subject_clarity * self.aesthetic_weights["subject_clarity"]
        )
        
        return aesthetic_score
    
    def _calculate_content_score(
        self,
        subject_clarity: float,
        background_quality: float,
        detail_richness: float
    ) -> float:
        """计算内容质量分数"""
        content_score = (
            subject_clarity * 0.4 +
            background_quality * 0.3 +
            detail_richness * 0.3
        )
        
        return content_score
    
    def _determine_quality_level(self, overall_score: float) -> QualityLevel:
        """确定质量等级"""
        if overall_score >= 0.9:
            return QualityLevel.EXCELLENT
        elif overall_score >= 0.75:
            return QualityLevel.GOOD
        elif overall_score >= 0.6:
            return QualityLevel.AVERAGE
        elif overall_score >= 0.4:
            return QualityLevel.BELOW_AVERAGE
        else:
            return QualityLevel.POOR
    
    def _generate_recommendations(
        self,
        sharpness: float,
        noise_level: float,
        contrast: float,
        brightness: float,
        color_balance: float,
        composition: float,
        color_harmony: float,
        lighting: float
    ) -> List[str]:
        """生成改进建议"""
        recommendations = []
        
        # 技术改进建议
        if sharpness < 0.4:
            recommendations.append("建议增加图像清晰度，可尝试提高分辨率或优化聚焦")
        
        if noise_level > 0.3:
            recommendations.append("检测到较高噪声，建议使用降噪处理或提高生成质量")
        
        if contrast < 0.4:
            recommendations.append("对比度偏低，建议增强明暗对比以提升视觉效果")
        
        if brightness < 0.3 or brightness > 0.8:
            if brightness < 0.3:
                recommendations.append("图像偏暗，建议增加整体亮度")
            else:
                recommendations.append("图像过亮，建议降低曝光度")
        
        if color_balance < 0.6:
            recommendations.append("色彩平衡需要调整，建议校正白平衡")
        
        # 美学改进建议
        if composition < 0.5:
            recommendations.append("构图可以优化，考虑使用三分法或增强视觉焦点")
        
        if color_harmony < 0.5:
            recommendations.append("色彩搭配可以改善，建议使用更和谐的色彩组合")
        
        if lighting < 0.5:
            recommendations.append("光照效果需要改善，考虑调整光线角度和强度")
        
        # 如果没有明显问题，给出积极反馈
        if not recommendations:
            recommendations.append("图像质量良好，各项指标表现优秀")
        
        return recommendations
    
    def batch_evaluate(self, images: List[Image.Image]) -> List[QualityMetrics]:
        """批量评估图像质量"""
        return [self.evaluate_image(image) for image in images]
    
    def filter_by_quality(
        self, 
        images: List[Image.Image], 
        min_score: float = 0.6
    ) -> List[Tuple[Image.Image, QualityMetrics]]:
        """根据质量阈值过滤图像"""
        results = []
        
        for image in images:
            metrics = self.evaluate_image(image)
            if metrics.overall_score >= min_score:
                results.append((image, metrics))
        
        return results
    
    def rank_images(self, images: List[Image.Image]) -> List[Tuple[Image.Image, QualityMetrics]]:
        """按质量分数排序图像"""
        results = [(image, self.evaluate_image(image)) for image in images]
        
        # 按综合分数降序排序
        results.sort(key=lambda x: x[1].overall_score, reverse=True)
        
        return results