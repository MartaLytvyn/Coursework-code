import os
import cv2

# 1. Шлях до папки, де лежать 4 папки з оригінальними зображеннями речовин
INPUT_DIR = "dataset"

# 2. Шлях до папки, куди збережеться оброблений і нарізаний датасет
OUTPUT_DIR = "processed_dataset"

# Список ваших 4 класів / підпапок у папці dataset
CLASSES = ["acetone", "ammonia", "ethanol", "watervapor"]

# Цільовий розмір для нейромережі
TARGET_SIZE = (224, 224)

# Відсотки обрізки інтерфейсу осцилографа (0.0 .. 1.0)
CROP_TOP_RATIO = 0.041    # Відрізаємо верхню панель (SIGLENT / Stop / частота)
CROP_BOTTOM_RATIO = 0.88  # Відрізаємо нижній рядок CH1 та кнопки меню
CROP_LEFT_RATIO = 0.015   # Відрізаємо вузьку смужку зліва до межі сітки
CROP_RIGHT_RATIO = 0.89   # Відрізаємо праву панель налаштувань і каналів 1-4


def crop_ui_panels(img):
    """Обрізає службові панелі осцилографа, залишаючи область сітки з графіком."""
    height, width, _ = img.shape

    y_top = max(0, int(height * CROP_TOP_RATIO))
    y_bottom = min(height, int(height * CROP_BOTTOM_RATIO))
    x_left = max(0, int(width * CROP_LEFT_RATIO))
    x_right = min(width, int(width * CROP_RIGHT_RATIO))

    if y_bottom <= y_top or x_right <= x_left:
        raise ValueError("Некоректні коефіцієнти обрізки: область вийшла порожньою.")

    return img[y_top:y_bottom, x_left:x_right]


def process_images():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for class_name in CLASSES:
        class_input_path = os.path.join(INPUT_DIR, class_name)

        if not os.path.exists(class_input_path):
            print(f"Попередження: Папка '{class_input_path}' не знайдена. Пропускаємо.")
            continue

        class_output_path = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(class_output_path, exist_ok=True)

        images = sorted(os.listdir(class_input_path))
        print(f"Обробка класу '{class_name}': знайдено {len(images)} файлів.")

        count = 0
        for img_name in images:
            if img_name.startswith("."):
                continue

            img_path = os.path.join(class_input_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                print(f"Не вдалося прочитати файл: {img_path}")
                continue

            # 1. Обрізаємо рамки та бічні панелі, залишаючи чисту сітку
            clean_area = crop_ui_panels(img)

            # 2. Ділимо чисту область графіка по ширині на 3 частини
            _, clean_width, _ = clean_area.shape
            period_width = clean_width // 3

            base_name, ext = os.path.splitext(img_name)

            for i in range(3):
                x_start = i * period_width
                x_end = (i + 1) * period_width if i < 2 else clean_width

                period_crop = clean_area[:, x_start:x_end]
                resized_crop = cv2.resize(period_crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)

                output_filename = f"{base_name}_period_{i+1}{ext}"
                output_file_path = os.path.join(class_output_path, output_filename)

                cv2.imwrite(output_file_path, resized_crop)
                count += 1

        print(f"Клас '{class_name}': успішно створено {count} фрагментів у '{class_output_path}'.")

    print("\nУспіх! Усі 4 класи оброблено та нарізано.")


if __name__ == "__main__":
    process_images()