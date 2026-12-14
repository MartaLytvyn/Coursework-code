import os
os.environ['TK_SILENCE_DEPRECATION'] = '1'

import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from PIL import Image

MODEL_PATH = "oscilloscope_model.pth"
DATA_DIR = "processed_dataset"


def load_model_and_classes():
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Папка '{DATA_DIR}' не знайдена!")

    full_dataset = datasets.ImageFolder(DATA_DIR)
    class_names = full_dataset.classes

    if not class_names:
        raise ValueError(f"У папці '{DATA_DIR}' не знайдено підпапок класів!")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Файл моделі '{MODEL_PATH}' не знайдено!")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    return model, class_names, device


def main():
    try:
        model, class_names, device = load_model_and_classes()
    except Exception as e:
        print(f"Помилка ініціалізації: {e}")
        return

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print(f"Знайдені класи речовин: {class_names}")
    print(f"Пристрій обчислень: {device}")
    print("Перетягніть файл у термінал і натисніть ENTER!")

    while True:
        user_input = input("\nШлях до файлу (або 'exit' для виходу): ").strip()

        # Прибираємо лапки та пробіли після екранування, які додає термінал при drag-and-drop
        user_input = user_input.strip("'").strip('"')

        if user_input.lower() == 'exit':
            print("Вихід з програми.")
            break

        if not user_input:
            continue

        image_path = user_input

        # Якщо введено лише назву файлу — шукаємо в підпапках DATA_DIR
        if not os.path.exists(image_path):
            target_name = os.path.basename(user_input)
            found = False
            for root, _, files in os.walk(DATA_DIR):
                if target_name in files:
                    image_path = os.path.join(root, target_name)
                    found = True
                    break
            if not found:
                print(f"Помилка: файл '{user_input}' не знайдено.")
                continue

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Помилка відкриття картинки: {e}")
            continue

        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)

        predicted_class = class_names[predicted_idx.item()]
        confidence_score = confidence.item() * 100

        print(f"\nПеревірено файл: {image_path}")
        print(f"Передбачена речовина: {predicted_class.upper()}")
        print(f"Впевненість моделі: {confidence_score:.2f}%")
        print("Розподіл імовірностей по класах:")
        for cls_name, prob in zip(class_names, probabilities):
            print(f"  - {cls_name}: {prob.item() * 100:.2f}%")
        print("-" * 50)


if __name__ == "__main__":
    main()