import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split

# Шлях до єдиної папки з датасетом, де всередині лежать підпапки класів (напр. dataset/acetone, dataset/ethanol...)
DATA_DIR = "processed_dataset"

# Частка даних, яка піде на навчання (решта — на тестування, наприклад 0.8 = 80% train / 20% test)
TRAIN_SPLIT = 0.8

# Фіксований seed для відтворюваності розбиття (щоб при потребі можна було повторити експеримент)
RANDOM_SEED = 42

# Налаштування параметрів навчання
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 0.001


def train_network():
    # Фіксуємо генератор випадкових чисел для стабільного поділу вибірки
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    # Трансформації зображень
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Завантажуємо весь датасет з однієї папки
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
    class_names = full_dataset.classes
    total_size = len(full_dataset)

    if total_size == 0:
        print(f"Помилка: у папці '{DATA_DIR}' не знайдено зображень.")
        return

    train_size = int(total_size * TRAIN_SPLIT)
    test_size = total_size - train_size

    # Автоматичний випадковий поділ на тренувальну та тестову вибірки
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Знайдено класи речовин: {class_names}")
    print(f"Усього зображень: {total_size} -> навчання: {len(train_dataset)}, тестування: {len(test_dataset)}")

    # Вибір архітектури (Transfer Learning: ResNet18)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))

    # Визначаємо пристрій (Apple Silicon MPS, CUDA або CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Використовується пристрій: Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Використовується пристрій: NVIDIA CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Використовується пристрій: CPU")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_test_acc = 0.0

    print("\nРозпочинаємо процес навчання нейромережі...")
    for epoch in range(NUM_EPOCHS):
        # --- Фаза тренування ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_train += labels.size(0)
            correct_train += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc_train = correct_train / total_train

        # --- Фаза тестування ---
        model.eval()
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total_test += labels.size(0)
                correct_test += predicted.eq(labels).sum().item()

        epoch_acc_test = correct_test / total_test

        print(f"Епоха [{epoch+1}/{NUM_EPOCHS}] — Loss: {epoch_loss:.4f} — Тренування Acc: {epoch_acc_train*100:.2f}% — Тест Acc: {epoch_acc_test*100:.2f}%")

        # Зберігаємо найкращу модель за точністю на тесті
        if epoch_acc_test > best_test_acc:
            best_test_acc = epoch_acc_test
            torch.save(model.state_dict(), "oscilloscope_model.pth")
            print(f"Збережено новий найкращий стан моделі (Тест Acc: {best_test_acc*100:.2f}%)")

    print(f"\nНавчання завершено! Найвища досягнута точність на тестовій вибірці: {best_test_acc*100:.2f}%")
    print("Фінальний файл 'oscilloscope_model.pth' оновлено найкращими вагами.")


if __name__ == '__main__':
    train_network()