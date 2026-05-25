import numpy as np

from yolov8.vision.rendering.particle_system import Particle, ParticleType

class _TempMixin:
    def emit_smoke(self, position: np.ndarray, num_particles: int = 30):
        """
        发射烟雾粒子
        
        Args:
            position: 位置
            num_particles: 粒子数量
        """
        for _ in range(num_particles):
            # 向上飘散
            velocity = np.array([
                np.random.uniform(-0.5, 0.5),
                np.random.uniform(-0.5, 0.5),
                np.random.uniform(1.0, 2.0)
            ])
            
            particle = Particle(
                position=position.copy(),
                velocity=velocity,
                lifetime=np.random.uniform(2.0, 4.0),
                particle_type=ParticleType.SMOKE
            )
            
            # 灰色
            gray = np.random.uniform(0.3, 0.6)
            particle.color = np.array([gray, gray, gray, 0.8])
            particle.size = np.random.uniform(0.5, 1.5)
            
            self._add_particle(particle)
            
    def emit_fire(self, position: np.ndarray, num_particles: int = 50):
        """
        发射火焰粒子
        
        Args:
            position: 位置
            num_particles: 粒子数量
        """
        for _ in range(num_particles):
            # 向上飘动
            velocity = np.array([
                np.random.uniform(-0.3, 0.3),
                np.random.uniform(-0.3, 0.3),
                np.random.uniform(2.0, 4.0)
            ])
            
            particle = Particle(
                position=position.copy(),
                velocity=velocity,
                lifetime=np.random.uniform(0.5, 1.5),
                particle_type=ParticleType.FIRE
            )
            
            # 红橙黄渐变
            r = np.random.uniform(0.8, 1.0)
            g = np.random.uniform(0.3, 0.7)
            b = np.random.uniform(0.0, 0.2)
            particle.color = np.array([r, g, b, 1.0])
            particle.size = np.random.uniform(0.4, 1.0)
            
            self._add_particle(particle)
            
    def emit_electric_arc(self, start: np.ndarray, end: np.ndarray, num_particles: int = 20):
        """
        发射电弧粒子
        
        Args:
            start: 起点
            end: 终点
            num_particles: 粒子数量
        """
        direction = end - start
        length = np.linalg.norm(direction)
        
        for i in range(num_particles):
            # 沿着路径分布
            t = i / num_particles
            position = start + direction * t
            
            # 添加随机偏移
            offset = np.random.randn(3) * 0.2
            position += offset
            
            particle = Particle(
                position=position,
                velocity=np.random.randn(3) * 0.5,
                lifetime=np.random.uniform(0.1, 0.3),
                particle_type=ParticleType.ELECTRIC_ARC
            )
            
            # 蓝白色
            particle.color = np.array([0.5, 0.7, 1.0, 1.0])
            particle.size = 0.3
            
            self._add_particle(particle)
            
    def emit_sparks(self, position: np.ndarray, num_particles: int = 40):
        """
        发射火花粒子
        
        Args:
            position: 位置
            num_particles: 粒子数量
        """
        for _ in range(num_particles):
            # 随机方向,向下偏移
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi / 2)  # 下半球
            speed = np.random.uniform(3.0, 6.0)
            
            velocity = np.array([
                speed * np.sin(phi) * np.cos(theta),
                speed * np.sin(phi) * np.sin(theta),
                -speed * np.cos(phi)  # 向下
            ])
            
            # 添加重力
            velocity[2] -= 2.0
            
            particle = Particle(
                position=position.copy(),
                velocity=velocity,
                lifetime=np.random.uniform(0.3, 0.8),
                particle_type=ParticleType.SPARK
            )
            
            # 金黄色
            particle.color = np.array([1.0, 0.8, 0.2, 1.0])
            particle.size = 0.2
            
            self._add_particle(particle)
