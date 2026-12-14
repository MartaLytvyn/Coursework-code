import os
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Шлях до єдиної папки з обробленим датасетом (підпапки класів)
DATA_DIR = "processed_dataset"

# Ті самі параметри поділу, що і в скрипті навчання
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42

BATCH_SIZE = 16
MODEL_PATH = "oscilloscope_model.pth"


def evaluate_model():
    if not os.path.exists(DATA_DIR):
        print(f"Помилка: папку '{DATA_DIR}' не знайдено.")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"Помилка: файл моделі '{MODEL_PATH}' не знайдено! Спочатку запустіть навчання.")
        return

    # Трансформації зображень (такі ж, як при навчанні)
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Завантажуємо весь датасет і відтворюємо той самий випадковий поділ
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
    class_names = full_dataset.classes
    total_size = len(full_dataset)

    if total_size == 0:
        print(f"Помилка: у папці '{DATA_DIR}' немає зображень.")
        return

    train_size = int(total_size * TRAIN_SPLIT)
    test_size = total_size - train_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    _, test_dataset = random_split(full_dataset, [train_size, test_size], generator=generator)

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Класи речовин: {class_names}")
    print(f"Усього зображень: {total_size} | тестових зразків: {len(test_dataset)}")

    # Визначаємо пристрій (Apple Silicon MPS, CUDA або CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Створюємо архітектуру моделі та завантажуємо найкращі ваги
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    print("\nПроводимо тестування моделі на тестовій вибірці...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 1. Текстовий звіт (Precision, Recall, F1-score)
    print("\n" + "=" * 50)
    print(" ЗВІТ МЕТРИК КЛАСИФІКАЦІЇ (Classification Report)")
    print("=" * 50)
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)

    # 2. Побудова та збереження матриці помилок (Confusion Matrix)
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Матриця помилок (Confusion Matrix) класифікатора осцилограм', fontsize=12)
    plt.xlabel('Передбачений клас (Predicted)', fontsize=11)
    plt.ylabel('Справжній клас (True)', fontsize=11)
    plt.tight_layout()

    output_filename = "confusion_matrix.png"
    plt.savefig(output_filename, dpi=300)
    print(f"Матрицю помилок успішно збережено у файл '{output_filename}'!")

    plt.show()


if __name__ == '__main__':
    evaluate_model()