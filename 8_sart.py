import matplotlib.pyplot as plt
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import rescale, radon, iradon_sart

# 1. Исходный фантом и малое число проекций (всего 30 углов вместо 180)
image = rescale(shepp_logan_phantom(), scale=0.4, mode='reflect', channel_axis=None)
theta = np.linspace(0., 180., 30, endpoint=False)
sinogram = radon(image, theta=theta, circle=True)

# 2. Первая итерация SART
reconstruction_1 = iradon_sart(sinogram, theta=theta)

# 3. Вторая итерация (передаём результат первой как начальное приближение)
reconstruction_2 = iradon_sart(sinogram, theta=theta, image=reconstruction_1)

# 4. Вывод результата (одинаковая яркость 0...1, чтобы картинки можно было сравнивать)
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
ax1.imshow(image, cmap='gray', vmin=0, vmax=1)
ax1.set_title("Оригинал")
ax1.axis('off')
ax2.imshow(reconstruction_1, cmap='gray', vmin=0, vmax=1)
ax2.set_title("SART: 1 итерация")
ax2.axis('off')
ax3.imshow(reconstruction_2, cmap='gray', vmin=0, vmax=1)
ax3.set_title("SART: 2 итерации")
ax3.axis('off')
plt.show()
