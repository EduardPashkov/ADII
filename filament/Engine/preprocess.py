"""Предобработка: Rolling Ball + Frangi + нормализация по перцентилю."""
import numpy as np
from skimage.restoration import rolling_ball
from skimage.filters import frangi, gaussian


def preprocess_frame(frame, params):
    img = frame.astype(np.float32, copy=True)
    if img.size == 0:
        return img

    # 1. Rolling Ball — вычитание фона.
    #    rolling_ball берёт минимум под шаром, поэтому на шумных данных
    #    оценка фона занижается. Лёгкое сглаживание перед оценкой фона
    #    стабилизирует результат; вычитаем фон из исходного (несглаженного)
    #    изображения, чтобы не размывать филаменты.
    if params.use_rolling_ball and params.rolling_radius > 0:
        bg_src = gaussian(img, sigma=1.0, preserve_range=True)
        bg = rolling_ball(bg_src, radius=int(params.rolling_radius))
        img = np.clip(img - bg, 0, None)

    # 2. Frangi.
    #    Главный источник усиления шума — Frangi на несглаженном шуме
    #    с sigma=1. Сглаживаем перед Frangi и стартуем сигмы с 1.5.
    if params.use_frangi:
        img = gaussian(img, sigma=1.0, preserve_range=True)
        max_s = max(3, int(params.frangi_max_sigma))
        sigmas = tuple(np.arange(1.5, max_s + 1.5, 1.0))
        img = frangi(img, sigmas=sigmas, black_ridges=False, mode='reflect')

    # 3. Нормализация.
    #    Frangi (в skimage >= 0.19) уже нормирует выход к max=1.
    #    Если p99 мал (сигнала нет, один шум) — деление на p99 растянуло бы
    #    шум до 1, и порог 50% поймал бы шум. Поэтому ограничиваем усиление:
    #    не более чем в 4 раза относительно максимума.
    if img.size == 0:
        return img
    pmax = float(img.max())
    if pmax <= 0:
        return np.zeros_like(img)

    p99 = float(np.percentile(img, 99))
    denom = max(p99, pmax / 4.0)
    if denom > 0:
        img = np.clip(img / denom, 0, 1)
    else:
        img = np.clip(img / pmax, 0, 1)

    return img