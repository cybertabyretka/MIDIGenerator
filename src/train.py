import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pretty_midi
from tqdm import tqdm


class MidiDataset(Dataset):
    def __init__(self, directory, seq_length=100, time_step=0.125, max_files=None):
        """
        Args:
            directory (str): Путь к папке с MIDI файлами
            seq_length (int): Длина последовательности в шагах
            time_step (float): Длительность одного шага в секундах
            max_files (int): Максимальное количество файлов для загрузки
        """
        self.directory = directory
        self.seq_length = seq_length
        self.time_step = time_step
        self.file_paths = []
        self.sequences = []

        # Собираем все MIDI файлы в папке
        for file in os.listdir(directory):
            if file.endswith((".mid", ".midi")):
                self.file_paths.append(os.path.join(directory, file))

        # Ограничиваем количество файлов если нужно
        if max_files is not None:
            self.file_paths = self.file_paths[:max_files]

        # Преобразуем файлы в последовательности
        self._process_files()

    def _midi_to_pianoroll(self, file_path):
        """Конвертирует MIDI файл в пиано-ролл"""
        try:
            midi = pretty_midi.PrettyMIDI(file_path)
            # Создаем общий пиано-ролл для всех инструментов
            max_time = midi.get_end_time()
            num_steps = int(np.ceil(max_time / self.time_step))
            piano_roll = np.zeros((num_steps, 128), dtype=np.float32)

            for instrument in midi.instruments:
                for note in instrument.notes:
                    start_idx = int(note.start / self.time_step)
                    end_idx = int(note.end / self.time_step) + 1
                    if start_idx < num_steps:
                        end_idx = min(end_idx, num_steps)
                        piano_roll[start_idx:end_idx, note.pitch] = 1.0

            return piano_roll
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return np.zeros((0, 128), dtype=np.float32)

    def _process_files(self):
        """Обрабатывает все файлы и создает последовательности"""
        print(f"Processing {len(self.file_paths)} MIDI files...")
        for file_path in tqdm(self.file_paths):
            piano_roll = self._midi_to_pianoroll(file_path)

            # Разбиваем на последовательности фиксированной длины
            num_sequences = piano_roll.shape[0] // self.seq_length
            for i in range(num_sequences):
                start = i * self.seq_length
                end = start + self.seq_length
                seq = piano_roll[start:end]

                # Проверяем, что последовательность не пустая
                if np.any(seq):
                    self.sequences.append(seq)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]

        # Вход: все шаги кроме последнего
        # Цель: все шаги кроме первого (сдвиг на 1)
        inputs = sequence[:-1]  # [seq_length-1, 128]
        targets = sequence[1:]  # [seq_length-1, 128]

        return torch.tensor(inputs, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


import torch.nn as nn


class MidiLSTM(nn.Module):
    def __init__(self, input_size=128, hidden_size=512, num_layers=3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        # x shape: [batch_size, seq_len-1, input_size]
        out, _ = self.lstm(x)  # [batch_size, seq_len-1, hidden_size]
        out = self.fc(out)  # [batch_size, seq_len-1, input_size]
        return out


def train_model(model, train_dir, test_dir, seq_length=100, batch_size=64, num_epochs=50, lr=0.001):
    # Инициализация устройства
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Создание датасетов и загрузчиков
    train_dataset = MidiDataset(train_dir, seq_length=seq_length)
    test_dataset = MidiDataset(test_dir, seq_length=seq_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    # Оптимизатор и функция потерь
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()  # Для бинарной классификации каждой ноты

    # История обучения
    history = {'train_loss': [], 'test_loss': []}

    for epoch in range(num_epochs):
        # Фаза обучения
        model.train()
        train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]")

        for inputs, targets in progress_bar:
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            progress_bar.set_postfix(loss=loss.item())

        # Средняя потеря за эпоху
        train_loss /= len(train_dataset)
        history['train_loss'].append(train_loss)

        # Фаза валидации
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for inputs, targets in tqdm(test_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Test]"):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                test_loss += loss.item() * inputs.size(0)

        test_loss /= len(test_dataset)
        history['test_loss'].append(test_loss)

        # Вывод статистики
        print(f"Epoch {epoch + 1}/{num_epochs} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Test Loss: {test_loss:.6f}")

    return history


if __name__ == "__main__":
    SEQ_LENGTH = 100
    BATCH_SIZE = 64
    NUM_EPOCHS = 20
    HIDDEN_SIZE = 512
    NUM_LAYERS = 3

    TRAIN_DIR = "../data/train"
    TEST_DIR = "../data/test"

    model = MidiLSTM(
        input_size=128,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS
    )

    history = train_model(
        model=model,
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        seq_length=SEQ_LENGTH,
        batch_size=BATCH_SIZE,
        num_epochs=NUM_EPOCHS
    )

    torch.save(model.state_dict(), "midi_generator.pth")
