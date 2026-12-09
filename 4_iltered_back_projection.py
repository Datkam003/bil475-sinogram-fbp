import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import iradon, radon

# 1. Создаём картинку с одной точкой сбоку и делаем синограмму
image = np.zeros((200, 200))
image[98:103, 158:163] = 1.0
theta = np.linspace(0.0, 180.0, 180, endpoint=False)
sinogram = radon(image, theta=theta, circle=True)

# 2. Восстанавливаем картинку на разных этапах
# Всего 2 угла (0° и 90°)
recon_2 = iradon(sinogram[:, [0, 90]], theta=[0, 90],
                 filter_name=None, circle=True)

# 10 углов
idx_10 = np.linspace(0, 179, 10, dtype=int)
recon_10 = iradon(sinogram[:, idx_10], theta=theta[idx_10],
                  filter_name=None, circle=True)

# Все 180 углов БЕЗ фильтра (виден туманный ореол)
recon_180_raw = iradon(sinogram, theta=theta, filter_name=None, circle=True)

# Все 180 углов С ФИЛЬТРОМ (идеальная чёткость)
recon_180_filtered = iradon(sinogram, theta=theta, filter_name='ramp', circle=True)

# 3. Выводим синограмму и все 4 этапа сборки в один ряд
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

axes[0].set_title('0. Синограмма')
axes[0].imshow(sinogram, cmap='gray', aspect='auto',
               extent=(0, 180, sinogram.shape[0], 0))
axes[0].set_xlabel('Угол (0° — 180°)')
axes[0].set_ylabel('Датчики')

axes[1].set_title('1. Всего 2 луча (крест)')
axes[1].imshow(recon_2, cmap='gray')
axes[1].axis('off')

axes[2].set_title('2. Уже 10 лучей (звезда)')
axes[2].imshow(recon_10, cmap='gray')
axes[2].axis('off')

axes[3].set_title('3. Все 180 лучей (ореол)')
axes[3].imshow(recon_180_raw, cmap='gray')
axes[3].axis('off')

axes[4].set_title('4. 180 лучей + Фильтр')
axes[4].imshow(recon_180_filtered, cmap='gray')
axes[4].axis('off')

plt.tight_layout()
plt.show()
