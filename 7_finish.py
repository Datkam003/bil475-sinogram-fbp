import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from skimage.data import shepp_logan_phantom
from skimage.transform import rescale, rotate, radon, iradon

# 1. Подготовка исходного изображения (фантом Шеппа-Логана)
image = shepp_logan_phantom()
image = rescale(image, scale=0.35, mode='reflect', channel_axis=None)

# Предварительно вычисляем полную синограмму (шаг 1 градус, от 0 до 180)
theta_all = np.arange(0., 180., 1.)
sinogram_full = radon(image, theta=theta_all, circle=True)

# 2. Настройка окна графиков (2 ряда по 3 графика)
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
if fig.canvas.manager is not None:
    fig.canvas.manager.set_window_title("Сканер и синограмма")
fig.suptitle("Сканер и синограмма: накопление и реконструкция",
             fontsize=14, fontweight='bold')
plt.subplots_adjust(top=0.90, bottom=0.16, hspace=0.35, wspace=0.30)

# Распаковываем верхний (axes[0]) и нижний (axes[1]) ряды графиков
ax_img, ax_proj, ax_sino = axes[0]
ax_info, ax_rec_nofilt, ax_rec_ramp = axes[1]

# --- ВЕРХНИЙ РЯД: СКАНИРОВАНИЕ ---
initial_angle = 45

# 1. Объект в сканере
# (rotate с минусом: так объект поворачивается в ту же сторону, что и в radon,
#  и картинка точно соответствует графику проекции рядом)
ax_img.set_title("1. Объект в сканере")
img_display = ax_img.imshow(rotate(image, -initial_angle, resize=False),
                            cmap='gray', vmin=0, vmax=1)
ax_img.axis('off')

# 2. Текущий сигнал датчиков
ax_proj.set_title("2. Сигнал датчиков (1D проекция)")
line_proj, = ax_proj.plot(sinogram_full[:, initial_angle], color='#d9534f', lw=2)
ax_proj.set_xlim(0, sinogram_full.shape[0])
ax_proj.set_ylim(0, sinogram_full.max() * 1.05)
ax_proj.set_xlabel("Позиция детектора")
ax_proj.set_ylabel("Поглощение")
ax_proj.grid(True, alpha=0.3)

# 3. Накапливаемая синограмма
ax_sino.set_title("3. Накопленная синограмма")
sino_partial = np.zeros_like(sinogram_full)
sino_partial[:, :initial_angle + 1] = sinogram_full[:, :initial_angle + 1]
sino_display = ax_sino.imshow(sino_partial, cmap='gray', aspect='auto',
                              vmin=0, vmax=sinogram_full.max(),
                              extent=(0, 180, sinogram_full.shape[0], 0))
ax_sino.set_xlabel("Угол сканирования (°)")
ax_sino.set_ylabel("Позиция детектора")
vline_sino = ax_sino.axvline(x=initial_angle, color='#d9534f', lw=2, linestyle='--')


# --- НИЖНИЙ РЯД: РЕКОНСТРУКЦИЯ ---
def compute_reconstructions(max_angle):
    idx = int(max_angle) + 1
    sub_sino = sinogram_full[:, :idx]
    sub_theta = theta_all[:idx]
    rec_raw = iradon(sub_sino, theta=sub_theta, filter_name=None, circle=True)
    rec_ramp = iradon(sub_sino, theta=sub_theta, filter_name='ramp', circle=True)
    return rec_raw, rec_ramp


def make_status_text(angle):
    return (
        f"Собрано проекций: {angle + 1} из 180\n"
        f"Диапазон углов: 0° — {angle}°\n\n"
        "• Без фильтра: видны полосы\n"
        "  и сильный «туман» (1/r).\n"
        "• Фильтр Рампа: убирает фон\n"
        "  и делает границы чёткими.\n\n"
        "Двигайте ползунок до 179°,\n"
        "чтобы завершить скан."
    )


rec_raw_init, rec_ramp_init = compute_reconstructions(initial_angle)

# 4. Панель статуса / подсказки
ax_info.axis('off')
status_text = ax_info.text(
    0.05, 0.5,
    make_status_text(initial_angle),
    fontsize=11, va='center',
    bbox=dict(boxstyle='round,pad=0.8', facecolor='#f8f9fa', edgecolor='#cccccc')
)

# 5. Реконструкция БЕЗ фильтра
ax_rec_nofilt.set_title("4. Реконструкция БЕЗ фильтра")
rec_nofilt_display = ax_rec_nofilt.imshow(rec_raw_init, cmap='gray')
ax_rec_nofilt.axis('off')

# 6. Реконструкция С фильтром Рампа
ax_rec_ramp.set_title("5. Реконструкция + Фильтр Рампа")
rec_ramp_display = ax_rec_ramp.imshow(rec_ramp_init, cmap='gray', vmin=0, vmax=1)
ax_rec_ramp.axis('off')

# 3. Интерактивный ползунок
ax_slider = plt.axes([0.2, 0.05, 0.6, 0.035])
angle_slider = Slider(
    ax=ax_slider,
    label='Угол сканирования (°)',
    valmin=0,
    valmax=179,
    valinit=initial_angle,
    valstep=1
)


# 4. Обновление всех графиков при движении ползунка
def update(val):
    angle = int(angle_slider.val)

    # Обновляем поворот объекта и 1D проекцию
    img_display.set_data(rotate(image, -angle, resize=False))
    line_proj.set_ydata(sinogram_full[:, angle])

    # Обновляем накопленную синограмму
    sino_current = np.zeros_like(sinogram_full)
    sino_current[:, :angle + 1] = sinogram_full[:, :angle + 1]
    sino_display.set_data(sino_current)
    vline_sino.set_xdata([angle, angle])

    # Пересчитываем оба варианта реконструкции
    rec_raw, rec_ramp = compute_reconstructions(angle)

    rec_nofilt_display.set_data(rec_raw)
    rec_nofilt_display.set_clim(vmin=rec_raw.min(), vmax=rec_raw.max())

    rec_ramp_display.set_data(rec_ramp)

    # Обновляем текст статуса
    status_text.set_text(make_status_text(angle))

    fig.canvas.draw_idle()


angle_slider.on_changed(update)
plt.show()
