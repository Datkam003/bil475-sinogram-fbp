import numpy as np
import matplotlib.pyplot as plt
from skimage.data import camera

# ВАЖНО: здесь фильтр Рампа применяется к ИЗОБРАЖЕНИЮ целиком (2D) и только
# для наглядности: видно, что он усиливает высокие частоты (контуры).
# В настоящей томографии (FBP) фильтр применяется к каждой 1D проекции
# (столбцу синограммы), а не к готовой картинке.

# 1. Загружаем тестовое изображение
img = camera().astype(float)
rows, cols = img.shape

# 2. Переводим изображение в частотную область (2D Фурье)
f_transform = np.fft.fftshift(np.fft.fft2(img))

# 3. Строим 2D-фильтр Рампа (конус в частотной области)
fy = np.fft.fftshift(np.fft.fftfreq(rows))  # частоты по строкам
fx = np.fft.fftshift(np.fft.fftfreq(cols))  # частоты по столбцам
FX, FY = np.meshgrid(fx, fy)                # форма (rows, cols)
ramp_filter_2d = np.sqrt(FX**2 + FY**2)     # линейный рост от центра к краям

# 4. Применяем фильтр и возвращаем обратно в пространственную область
filtered_f = f_transform * ramp_filter_2d
img_filtered = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_f)))

# 5. Вывод результата
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
ax1.imshow(img, cmap='gray')
ax1.set_title("Исходное изображение")
ax1.axis('off')

ax2.imshow(img_filtered, cmap='gray')
ax2.set_title("После 2D-фильтра Рампа")
ax2.axis('off')
plt.show()
