# -*- coding: utf-8 -*-
"""
1. Прототип: объект -> синограмма -> реконструкция
   (без фильтра и с фильтром Рампа).
"""
import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import iradon, radon, rescale

# Встроенные тестовые изображения scikit-image (можно заменить camera() на любое):
#   from skimage.data import shepp_logan_phantom  # классический фантом головы
#   from skimage.data import coins                # монеты на тёмном фоне
#   from skimage.data import brain                # МРТ мозга: image = brain()[5]
from skimage.data import camera  # контрастное ч/б фото

image = camera()

'''
# Чтобы взять СВОЁ изображение: уберите кавычки вокруг этого блока
# и закомментируйте строку  image = camera()  выше.
from skimage.color import rgb2gray
from skimage.io import imread
from skimage.transform import resize

raw_image = imread('my_image.jpg')  # путь к вашему файлу
if raw_image.ndim == 3:
    if raw_image.shape[2] == 4:      # убираем альфа-канал (прозрачность)
        raw_image = raw_image[:, :, :3]
    gray_image = rgb2gray(raw_image)
else:
    gray_image = raw_image
# Делаем картинку квадратной (256x256) для корректного вращения
image = resize(gray_image, (256, 256), anti_aliasing=True)
'''

# 1. Уменьшаем изображение, чтобы код работал быстрее
image = rescale(image, scale=0.4, mode='reflect', channel_axis=None)

# Томограф «видит» только круг вписанный в квадрат (circle=True).
# Всё, что вне круга, обнуляем, иначе radon выдаёт предупреждение
# (углы фото обрезаются).
rows, cols = image.shape
yy, xx = np.ogrid[:rows, :cols]
radius = min(rows, cols) // 2
inside_circle = (yy - rows // 2) ** 2 + (xx - cols // 2) ** 2 <= radius ** 2
image = image * inside_circle

# 2. Углы сканирования: по одному на каждый пиксель размера (0°...180°)
theta = np.linspace(0.0, 180.0, max(image.shape), endpoint=False)

# 3. Прямое преобразование: имитируем томограф (получаем синограмму)
sinogram = radon(image, theta=theta, circle=True)

# 4. Обратное преобразование: восстанавливаем картинку из синограммы
# Фильтр 'ramp' убирает размытие и делает контуры чёткими
reconstructed_filtered = iradon(sinogram, theta=theta, filter_name='ramp', circle=True)

# Восстановление БЕЗ фильтра (для сравнения, чтобы показать размытие)
reconstructed_unfiltered = iradon(sinogram, theta=theta, filter_name=None, circle=True)

# 5. Выводим результат на экран
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].set_title('1. Исходный объект')
axes[0].imshow(image, cmap=plt.cm.Greys_r)
axes[0].axis('off')

axes[1].set_title('2. Синограмма (данные с датчиков)')
axes[1].imshow(sinogram, cmap=plt.cm.Greys_r, aspect='auto',
               extent=(0, 180, sinogram.shape[0], 0))
axes[1].set_xlabel('Угол сканирования (градусы)')
axes[1].set_ylabel('Позиция детектора')

axes[2].set_title('3. Без фильтра (размыто)')
axes[2].imshow(reconstructed_unfiltered, cmap=plt.cm.Greys_r)
axes[2].axis('off')

axes[3].set_title('4. С фильтром (чёткий результат)')
axes[3].imshow(reconstructed_filtered, cmap=plt.cm.Greys_r)
axes[3].axis('off')

plt.tight_layout()
plt.show()
