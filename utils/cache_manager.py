"""
缓存管理器 - 智能缓存Gemini API结果
"""

import os
import json
import time
import hashlib
import pickle
from typing import Any, Optional, Dict, List
from pathlib import Path
import diskcache as dc
from PIL import Image
import io
import asyncio
from dataclasses import dataclass
from enum import Enum


class CachePolicy(Enum):
    """缓存策略"""
    NO_CACHE = "no_cache"
    SHORT_TERM = "short_term"  # 1小时
    MEDIUM_TERM = "medium_term"  # 24小时
    LONG_TERM = "long_term"  # 7天
    PERSISTENT = "persistent"  # 永久


@dataclass
class CacheConfig:
    """缓存配置"""
    max_size: int = 1024 * 1024 * 1024  # 1GB
    default_ttl: int = 3600  # 1小时
    cleanup_interval: int = 3600  # 1小时清理一次
    compress_images: bool = True
    image_quality: int = 85
    
    # TTL设置（秒）
    ttl_mapping = {
        CachePolicy.NO_CACHE: 0,
        CachePolicy.SHORT_TERM: 3600,      # 1小时
        CachePolicy.MEDIUM_TERM: 86400,    # 24小时
        CachePolicy.LONG_TERM: 604800,     # 7天
        CachePolicy.PERSISTENT: None       # 永久
    }


class CacheManager:
    """缓存管理器"""
    
    def __init__(self, cache_dir: Optional[str] = None, config: Optional[CacheConfig] = None):
        """
        初始化缓存管理器
        
        Args:
            cache_dir: 缓存目录路径
            config: 缓存配置
        """
        self.config = config or CacheConfig()
        
        # 设置缓存目录
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path.home() / ".gemini_cache"
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化磁盘缓存
        self.disk_cache = dc.Cache(
            str(self.cache_dir / "disk_cache"),
            size_limit=self.config.max_size
        )
        
        # 内存缓存（小对象）
        self.memory_cache: Dict[str, Any] = {}
        self.memory_cache_times: Dict[str, float] = {}
        
        # 图像缓存目录
        self.image_cache_dir = self.cache_dir / "images"
        self.image_cache_dir.mkdir(exist_ok=True)
        
        # 缓存统计
        self.stats = {
            "hits": 0,
            "misses": 0,
            "memory_hits": 0,
            "disk_hits": 0,
            "total_requests": 0
        }
        
        # 最后清理时间
        self.last_cleanup = time.time()
    
    async def get(self, key: str, default: Any = None) -> Any:
        """
        获取缓存值
        
        Args:
            key: 缓存键
            default: 默认值
            
        Returns:
            缓存的值或默认值
        """
        self.stats["total_requests"] += 1
        
        # 首先检查内存缓存
        if key in self.memory_cache:
            # 检查TTL
            if self._is_memory_cache_valid(key):
                self.stats["hits"] += 1
                self.stats["memory_hits"] += 1
                return self.memory_cache[key]
            else:
                # 过期，删除
                del self.memory_cache[key]
                del self.memory_cache_times[key]
        
        # 检查磁盘缓存
        try:
            if key in self.disk_cache:
                value = self.disk_cache[key]
                self.stats["hits"] += 1
                self.stats["disk_hits"] += 1
                
                # 如果是小对象，同时缓存到内存
                if self._should_cache_in_memory(value):
                    self.memory_cache[key] = value
                    self.memory_cache_times[key] = time.time()
                
                return value
        except Exception as e:
            print(f"磁盘缓存读取错误: {e}")
        
        # 缓存未命中
        self.stats["misses"] += 1
        return default
    
    async def set(
        self, 
        key: str, 
        value: Any, 
        policy: CachePolicy = CachePolicy.MEDIUM_TERM,
        ttl: Optional[int] = None
    ) -> bool:
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            policy: 缓存策略
            ttl: 自定义TTL（秒）
            
        Returns:
            是否设置成功
        """
        if policy == CachePolicy.NO_CACHE:
            return False
        
        # 确定TTL
        if ttl is None:
            ttl = self.config.ttl_mapping.get(policy, self.config.default_ttl)
        
        try:
            # 处理图像类型
            if isinstance(value, Image.Image):
                return await self._cache_image(key, value, ttl)
            
            # 处理GenerationResult类型
            elif hasattr(value, 'images') and hasattr(value, 'metadata'):
                return await self._cache_generation_result(key, value, ttl)
            
            # 普通对象缓存
            else:
                # 小对象存储到内存缓存
                if self._should_cache_in_memory(value):
                    self.memory_cache[key] = value
                    self.memory_cache_times[key] = time.time()
                
                # 存储到磁盘缓存
                if ttl:
                    self.disk_cache.set(key, value, expire=ttl)
                else:
                    self.disk_cache.set(key, value)
                
                return True
                
        except Exception as e:
            print(f"缓存设置错误: {e}")
            return False
    
    async def delete(self, key: str) -> bool:
        """
        删除缓存
        
        Args:
            key: 缓存键
            
        Returns:
            是否删除成功
        """
        deleted = False
        
        # 从内存缓存删除
        if key in self.memory_cache:
            del self.memory_cache[key]
            del self.memory_cache_times[key]
            deleted = True
        
        # 从磁盘缓存删除
        try:
            if key in self.disk_cache:
                del self.disk_cache[key]
                deleted = True
        except Exception as e:
            print(f"磁盘缓存删除错误: {e}")
        
        # 删除图像文件
        image_path = self.image_cache_dir / f"{key}.jpg"
        if image_path.exists():
            image_path.unlink()
            deleted = True
        
        return deleted
    
    async def clear(self, pattern: Optional[str] = None):
        """
        清空缓存
        
        Args:
            pattern: 键模式（可选）
        """
        if pattern:
            # 清空匹配模式的缓存
            keys_to_delete = []
            
            # 内存缓存
            for key in self.memory_cache:
                if pattern in key:
                    keys_to_delete.append(key)
            
            for key in keys_to_delete:
                del self.memory_cache[key]
                del self.memory_cache_times[key]
            
            # 磁盘缓存
            try:
                for key in list(self.disk_cache):
                    if pattern in key:
                        del self.disk_cache[key]
            except Exception as e:
                print(f"磁盘缓存清理错误: {e}")
            
        else:
            # 清空所有缓存
            self.memory_cache.clear()
            self.memory_cache_times.clear()
            self.disk_cache.clear()
            
            # 清空图像缓存目录
            for image_file in self.image_cache_dir.glob("*.jpg"):
                image_file.unlink()
    
    async def cleanup(self, force: bool = False):
        """
        清理过期缓存
        
        Args:
            force: 是否强制清理
        """
        current_time = time.time()
        
        if not force and (current_time - self.last_cleanup) < self.config.cleanup_interval:
            return
        
        # 清理内存缓存
        expired_keys = []
        for key, cache_time in self.memory_cache_times.items():
            if (current_time - cache_time) > self.config.default_ttl:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.memory_cache[key]
            del self.memory_cache_times[key]
        
        # 磁盘缓存自动清理过期项
        try:
            self.disk_cache.expire()
        except Exception as e:
            print(f"磁盘缓存清理错误: {e}")
        
        self.last_cleanup = current_time
    
    def generate_key(self, *args, **kwargs) -> str:
        """
        生成缓存键
        
        Args:
            *args: 位置参数
            **kwargs: 关键字参数
            
        Returns:
            缓存键
        """
        # 创建唯一键
        key_data = {
            "args": args,
            "kwargs": kwargs,
            "timestamp": int(time.time() / 3600)  # 按小时分组
        }
        
        key_string = json.dumps(key_data, sort_keys=True, default=str)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        total_requests = self.stats["total_requests"]
        hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
        
        return {
            "总请求数": total_requests,
            "缓存命中数": self.stats["hits"],
            "缓存未命中数": self.stats["misses"],
            "内存命中数": self.stats["memory_hits"],
            "磁盘命中数": self.stats["disk_hits"],
            "命中率": f"{hit_rate:.2f}%",
            "内存缓存大小": len(self.memory_cache),
            "磁盘缓存大小": len(self.disk_cache),
            "图像缓存数量": len(list(self.image_cache_dir.glob("*.jpg")))
        }
    
    def get_cache_size(self) -> Dict[str, int]:
        """获取缓存大小信息"""
        # 计算内存缓存大小
        memory_size = 0
        for value in self.memory_cache.values():
            try:
                memory_size += len(pickle.dumps(value))
            except:
                memory_size += 1024  # 估算值
        
        # 计算磁盘缓存大小
        disk_size = sum(f.stat().st_size for f in Path(self.disk_cache.directory).rglob('*') if f.is_file())
        
        # 计算图像缓存大小
        image_size = sum(f.stat().st_size for f in self.image_cache_dir.glob("*.jpg"))
        
        return {
            "内存缓存": memory_size,
            "磁盘缓存": disk_size,
            "图像缓存": image_size,
            "总计": memory_size + disk_size + image_size
        }
    
    async def _cache_image(self, key: str, image: Image.Image, ttl: Optional[int]) -> bool:
        """缓存图像"""
        try:
            # 保存图像到文件
            image_path = self.image_cache_dir / f"{key}.jpg"
            
            if self.config.compress_images:
                # 压缩图像
                image.save(image_path, "JPEG", quality=self.config.image_quality, optimize=True)
            else:
                image.save(image_path, "JPEG")
            
            # 在磁盘缓存中记录图像路径和元数据
            image_info = {
                "path": str(image_path),
                "size": image.size,
                "mode": image.mode,
                "cached_at": time.time()
            }
            
            if ttl:
                self.disk_cache.set(f"img_{key}", image_info, expire=ttl)
            else:
                self.disk_cache.set(f"img_{key}", image_info)
            
            return True
            
        except Exception as e:
            print(f"图像缓存错误: {e}")
            return False
    
    async def _cache_generation_result(self, key: str, result, ttl: Optional[int]) -> bool:
        """缓存生成结果"""
        try:
            cached_result = {
                "images": [],
                "metadata": result.metadata,
                "cost": result.cost,
                "generation_time": result.generation_time,
                "quality_score": result.quality_score,
                "cached_at": time.time()
            }
            
            # 缓存每个图像
            for i, image in enumerate(result.images):
                image_key = f"{key}_img_{i}"
                if await self._cache_image(image_key, image, ttl):
                    cached_result["images"].append(image_key)
            
            # 缓存结果元数据
            if ttl:
                self.disk_cache.set(f"result_{key}", cached_result, expire=ttl)
            else:
                self.disk_cache.set(f"result_{key}", cached_result)
            
            return True
            
        except Exception as e:
            print(f"生成结果缓存错误: {e}")
            return False
    
    def _should_cache_in_memory(self, value: Any) -> bool:
        """判断是否应该缓存到内存"""
        try:
            # 小于100KB的对象缓存到内存
            size = len(pickle.dumps(value))
            return size < 100 * 1024
        except:
            return False
    
    def _is_memory_cache_valid(self, key: str) -> bool:
        """检查内存缓存是否有效"""
        if key not in self.memory_cache_times:
            return False
        
        cache_time = self.memory_cache_times[key]
        current_time = time.time()
        
        return (current_time - cache_time) < self.config.default_ttl
    
    async def preload_cache(self, keys: List[str]):
        """预加载缓存"""
        for key in keys:
            await self.get(key)
    
    def set_cache_policy(self, operation_type: str, policy: CachePolicy):
        """设置操作类型的默认缓存策略"""
        if not hasattr(self, 'operation_policies'):
            self.operation_policies = {}
        
        self.operation_policies[operation_type] = policy
    
    def get_cache_policy(self, operation_type: str) -> CachePolicy:
        """获取操作类型的缓存策略"""
        if hasattr(self, 'operation_policies'):
            return self.operation_policies.get(operation_type, CachePolicy.MEDIUM_TERM)
        return CachePolicy.MEDIUM_TERM
    
    async def warmup_cache(self, common_prompts: List[str]):
        """缓存预热"""
        # 这个方法可以在应用启动时调用，预生成常用提示词的结果
        print(f"开始缓存预热，共{len(common_prompts)}个提示词")
        
        for prompt in common_prompts:
            key = self.generate_key("warmup", prompt)
            # 这里可以调用实际的生成逻辑
            print(f"预热提示词: {prompt[:50]}...")
    
    def export_cache_stats(self, filepath: str):
        """导出缓存统计信息"""
        stats = self.get_stats()
        size_info = self.get_cache_size()
        
        export_data = {
            "统计信息": stats,
            "大小信息": size_info,
            "导出时间": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    def __del__(self):
        """析构函数，关闭缓存"""
        try:
            if hasattr(self, 'disk_cache'):
                self.disk_cache.close()
        except:
            pass