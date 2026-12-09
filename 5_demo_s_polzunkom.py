# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 15:33:28 2026

@author: Kyrgyz
"""

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import iradon, radon, rescale

# 1. Подготавливаем фантом (уменьшаем для мгновенного отклика ползунка)
image = shepp_logan_phantom()
image = rescale(image, scale=0.375, mode='reflect', channel_axis=None)

# 2. Генерируем полную синограмму на 180 градусов
max_angles = 180
theta_full = np.linspace(0.0, 180.0, max_angles, endpoint=False)
sinogram_full = radon(image, theta=theta_full, circle=True)

# 3. Настраиваем окно и графики
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
plt.subplots_adjust(bottom=0.25)  # Оставляем место снизу для ползунка

# Начальное количество лучей при запуске
init_rays = 10
idx_init = np.linspace(0, max_angles - 1, init_rays, dtype=int)

# Левый график: использованная часть синограммы
# (vmin/vmax фиксируем, чтобы яркость не «прыгала» при движении ползунка)
im_sino = axes[0].imshow(
    sinogram_full[:, idx_init],
    cmap='gray',
    aspect='auto',
    extent=[0, 180, sinogram_full.shape[0], 0],
    vmin=0,
    vmax=sinogram_full.max(),
)
axes[0].set_title(f'1. Синограмма ({init_rays} проекций)')
axes[0].set_xlabel('Угол (градусы)')
axes[0].set_ylabel('Датчики')

# Средний график: без фильтра
recon_raw = iradon(
    sinogram_full[:, idx_init], theta=theta_full[idx_init],
    filter_name=None, circle=True
)
im_raw = axes[1].imshow(recon_raw, cmap='gray')
axes[1].set_title('2. Без фильтра (туман)')
axes[1].axis('off')

# Правый график: с фильтром
recon_filt = iradon(
    sinogram_full[:, idx_init], theta=theta_full[idx_init],
    filter_name='ramp', circle=True
)
im_filt = axes[2].imshow(recon_filt, cmap='gray')
axes[2].set_title('3. С фильтром (четкость)')
axes[2].axis('off')

# 4. Создаем ползунок (Slider)
ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])  # [слева, снизу, ширина, высота]
ray_slider = Slider(
    ax=ax_slider,
    label='Количество лучей (углов) ',
    valmin=1,
    valmax=max_angles,
    valinit=init_rays,
    valstep=1,  # Шаг в 1 луч
)


# 5. Функция обновления графиков при движении ползунка
def update(val):
    num_rays = int(ray_slider.val)
    # Выбираем равномерно распределенные углы от 0 до 180 градусов
    idx = np.linspace(0, max_angles - 1, num_rays, dtype=int)

    sino_sub = sinogram_full[:, idx]
    theta_sub = theta_full[idx]

    # Обновляем синограмму
    im_sino.set_data(sino_sub)
    axes[0].set_title(f'1. Синограмма ({num_rays} проекций)')

    # Пересчитываем и обновляем картинку БЕЗ фильтра
    new_raw = iradon(sino_sub, theta=theta_sub, filter_name=None, circle=True)
    im_raw.set_data(new_raw)
    im_raw.set_clim(vmin=new_raw.min(), vmax=new_raw.max())  # Обновляем яркость

    # Пересчитываем и обновляем картинку С фильтром
    new_filt = iradon(sino_sub, theta=theta_sub, filter_name='ramp', circle=True)
    im_filt.set_data(new_filt)
    im_filt.set_clim(vmin=new_filt.min(), vmax=new_filt.max())

    fig.canvas.draw_idle()


# Привязываем функцию к ползунку
ray_slider.on_changed(update)

plt.show()
