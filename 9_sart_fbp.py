import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from skimage.data import shepp_logan_phantom
from skimage.transform import rescale, radon, iradon, iradon_sart

# 1. Подготовка объекта и синограммы с МАЛЫМ числом проекций (всего 25 углов)
image = shepp_logan_phantom()
image = rescale(image, scale=0.35, mode='reflect', channel_axis=None)

num_angles = 25
theta = np.linspace(0., 180., num_angles, endpoint=False)
sinogram = radon(image, theta=theta, circle=True)

# 2. Реконструкция классическим методом FBP (фильтр Рампа) для сравнения
rec_fbp = iradon(sinogram, theta=theta, filter_name='ramp', circle=True)

# 3. Предварительно вычисляем первые 15 итераций ("эпох") SART для мгновенного отклика ползунка
max_iters = 15
sart_history = []
errors = []

current_rec = None
for i in range(max_iters):
    current_rec = iradon_sart(sinogram, theta=theta, image=current_rec)
    sart_history.append(current_rec.copy())
    # Считаем среднеквадратичную ошибку (Loss) относительно оригинала
    mse = np.mean((image - current_rec) ** 2)
    errors.append(mse)

# 4. Настройка окна графиков (2 ряда по 2 графика)
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
if fig.canvas.manager is not None:
    fig.canvas.manager.set_window_title("Обучение SART vs Фильтр Рампа")
fig.suptitle(f"Реконструкция по {num_angles} проекциям: SART против FBP", fontsize=14, fontweight='bold')
plt.subplots_adjust(top=0.90, bottom=0.15, hspace=0.32, wspace=0.25)

# Верхний левый: Оригинал
axes[0, 0].imshow(image, cmap='gray', vmin=0, vmax=1)
axes[0, 0].set_title("1. Оригинальный объект")
axes[0, 0].axis('off')

# Верхний правый: Классический фильтр Рампа (FBP)
fbp_mse = np.mean((image - rec_fbp) ** 2)
axes[0, 1].imshow(rec_fbp, cmap='gray', vmin=0, vmax=1)
axes[0, 1].set_title(f"2. Фильтр Рампа (FBP)\nСильные полосы (MSE = {fbp_mse:.4f})")
axes[0, 1].axis('off')

# Нижний левый: Итерационный SART (меняется ползунком)
init_iter = 1
sart_display = axes[1, 0].imshow(sart_history[init_iter - 1], cmap='gray', vmin=0, vmax=1)
sart_title = axes[1, 0].set_title(f"3. SART — Итерация {init_iter} (MSE = {errors[init_iter - 1]:.4f})")
axes[1, 0].axis('off')

# Нижний правый: Кривая обучения (падение ошибки MSE)
axes[1, 1].plot(range(1, max_iters + 1), errors, 'o-', color='#2b5c8f', lw=2, label='Ошибка SART (MSE)')
axes[1, 1].axhline(fbp_mse, color='#d9534f', linestyle='--', lw=1.5, label='Ошибка фильтра Рампа')
point_loss, = axes[1, 1].plot([init_iter], [errors[init_iter - 1]], 'ro', markersize=9)
axes[1, 1].set_title("4. Кривая обучения SART (Loss)")
axes[1, 1].set_xlabel("Номер итерации (эпохи)")
axes[1, 1].set_ylabel("Ошибка восстановления (MSE)")
axes[1, 1].set_xticks(range(1, max_iters + 1))
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].legend()

# 5. Интерактивный ползунок выбора итерации
ax_slider = plt.axes([0.2, 0.05, 0.6, 0.035])
iter_slider = Slider(
    ax=ax_slider,
    label='Итерация SART',
    valmin=1,
    valmax=max_iters,
    valinit=init_iter,
    valstep=1
)

def update(val):
    idx = int(iter_slider.val) - 1
    sart_display.set_data(sart_history[idx])
    sart_title.set_text(f"3. SART — Итерация {idx + 1} (MSE = {errors[idx]:.4f})")
    point_loss.set_data([idx + 1], [errors[idx]])
    fig.canvas.draw_idle()

iter_slider.on_changed(update)
plt.show()
