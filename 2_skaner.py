import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from skimage.data import shepp_logan_phantom
from skimage.transform import rescale, rotate, radon

# 1. Подготовка исходного изображения (фантом Шеппа-Логана)
image = shepp_logan_phantom()
image = rescale(image, scale=0.4, mode='reflect', channel_axis=None)

# Заранее вычисляем полную синограмму для фонового отображения
theta_all = np.linspace(0., 180., max(image.shape), endpoint=False)
sinogram_full = radon(image, theta=theta_all, circle=True)

# 2. Настройка окна графиков
fig, (ax_img, ax_proj, ax_sino) = plt.subplots(1, 3, figsize=(14, 5))
if fig.canvas.manager is not None:
    fig.canvas.manager.set_window_title("Сканер и синограмма")
suptitle = ("Лучи идут вертикально сверху вниз: "
            "чем плотнее (светлее) объект на пути луча, тем выше пик на графике")
fig.suptitle(suptitle, fontsize=10)
plt.subplots_adjust(top=0.82, bottom=0.25, wspace=0.35)

# Левый график: вращаемый объект
# (rotate с минусом: так объект поворачивается в ту же сторону, что и в radon,
#  и картинка слева точно соответствует графику проекции справа)
initial_angle = 0
ax_img.set_title("Объект в сканере")
img_display = ax_img.imshow(rotate(image, -initial_angle, resize=False),
                            cmap='gray', vmin=0, vmax=1)
ax_img.axis('off')

# Центральный график: текущий профиль сканирования (1D проекция)
proj_initial = radon(image, theta=[initial_angle], circle=True)[:, 0]
ax_proj.set_title("Сигнал датчиков (Проекция)")
line_proj, = ax_proj.plot(proj_initial, color='#d9534f', lw=2)
ax_proj.set_xlim(0, len(proj_initial))
ax_proj.set_ylim(0, sinogram_full.max() * 1.05)
ax_proj.set_xlabel("Позиция детектора (пиксели)")
ax_proj.set_ylabel("Интенсивность поглощения")
ax_proj.grid(True, alpha=0.3)

# Правый график: полная синограмма с индикатором текущего угла
ax_sino.set_title("Синограмма (Накопление)")
ax_sino.imshow(sinogram_full, cmap='gray', aspect='auto',
               extent=(0, 180, sinogram_full.shape[0], 0))
ax_sino.set_xlabel("Угол сканирования (град.)")
ax_sino.set_ylabel("Позиция детектора")
vline_sino = ax_sino.axvline(x=initial_angle, color='#d9534f', lw=2, linestyle='--')

# 3. Создание интерактивного ползунка
ax_slider = plt.axes([0.2, 0.08, 0.6, 0.04])
angle_slider = Slider(
    ax=ax_slider,
    label='Угол поворота (°)',
    valmin=0,
    valmax=180,
    valinit=initial_angle,
    valstep=1
)


# 4. Функция обновления при движении ползунка
def update(val):
    angle = angle_slider.val

    # Вращаем исходное изображение для визуализации
    img_display.set_data(rotate(image, -angle, resize=False))

    # Вычисляем проекцию Радона строго для выбранного угла
    current_projection = radon(image, theta=[angle], circle=True)[:, 0]
    line_proj.set_ydata(current_projection)

    # Сдвигаем красную линию на синограмме
    vline_sino.set_xdata([angle, angle])

    fig.canvas.draw_idle()


angle_slider.on_changed(update)
plt.show()
