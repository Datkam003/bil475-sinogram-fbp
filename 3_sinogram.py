# -*- coding: utf-8 -*-
"""
Создаёт чёрный квадрат и ставит на нём две белые точки
(одну в самом центре, а вторую сбоку), затем строит их синограмму.
"""

import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import radon

# 1. Создаём пустое чёрное изображение 200x200 пикселей
image = np.zeros((200, 200))

# Ставим первую яркую точку РОВНО В ЦЕНТР (координаты 100, 100)
image[98:103, 98:103] = 1.0

# Ставим вторую яркую точку СБОКУ (смещаем её на 60 пикселей вправо от центра)
image[98:103, 158:163] = 1.0

# 2. Делаем 180 снимков (проекций) при вращении на 180 градусов
theta = np.linspace(0.0, 180.0, 180, endpoint=False)
sinogram = radon(image, theta=theta, circle=True)

# 3. Рисуем результат
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

ax1.set_title('1. Исходные две точки')
ax1.imshow(image, cmap='gray')
ax1.axis('off')

ax2.set_title('2. Их синограмма (следы от теней)')
ax2.imshow(sinogram, cmap='gray', aspect='auto',
           extent=(0, 180, sinogram.shape[0], 0))
ax2.set_xlabel('Угол поворота сканера (0° — 180°)')
ax2.set_ylabel('Позиция на линейке датчиков')

plt.tight_layout()
plt.show()
