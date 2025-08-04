import torch
import numpy as np
from tqdm import tqdm
import pretty_midi


def generate_midi(
        model,
        input_midi_path,
        output_midi_path,
        num_iterations,
        seq_length=100,
        time_step=0.125,
        device=None,
        program=0,
        temperature=0.5,
        sample=True
):
    """
    Генерирует продолжение MIDI файла с использованием обученной модели

    Args:
        model (MidiLSTM): Обученная модель
        input_midi_path (str): Путь к входному MIDI файлу
        output_midi_path (str): Путь для сохранения результата
        num_iterations (int): Количество шагов генерации
        seq_length (int): Длина последовательности (как при обучении)
        time_step (float): Длительность шага в секундах
        device (torch.device): Устройство для вычислений
        program (int): MIDI program number (0 = фортепиано)
        temperature (float): Температура для сэмплинга (0-1)
        sample (bool): Использовать сэмплирование или порог
    """
    # Настройка устройства
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Функция конвертации MIDI в пианоролл
    def midi_to_pianoroll(file_path):
        try:
            midi = pretty_midi.PrettyMIDI(file_path)
            max_time = midi.get_end_time()
            num_steps = int(np.ceil(max_time / time_step))
            piano_roll = np.zeros((num_steps, 128), dtype=np.float32)

            for instrument in midi.instruments:
                for note in instrument.notes:
                    start_idx = int(note.start / time_step)
                    end_idx = int(note.end / time_step) + 1
                    if start_idx < num_steps:
                        end_idx = min(end_idx, num_steps)
                        piano_roll[start_idx:end_idx, note.pitch] = 1.0
            return piano_roll
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return np.zeros((0, 128), dtype=np.float32)

    # Загрузка и подготовка входных данных
    piano_roll = midi_to_pianoroll(input_midi_path)
    if piano_roll.shape[0] < seq_length - 1:
        # Дополнение нулями если слишком короткий
        pad = np.zeros((seq_length - 1 - piano_roll.shape[0], 128), dtype=np.float32)
        seed = np.concatenate([pad, piano_roll])
    else:
        # Берем последние seq_length-1 шагов
        seed = piano_roll[-(seq_length - 1):]

    # Конвертация в тензор
    seed_tensor = torch.tensor(seed, dtype=torch.float32).unsqueeze(0).to(device)

    # Инициализация скрытого состояния
    with torch.no_grad():
        _, (hidden, cell) = model.lstm(seed_tensor)

        # Начинаем с последнего шага seed
        current_input = seed_tensor[:, -1:, :]

        generated = []
        progress = tqdm(range(num_iterations), desc="Generating MIDI")
        for _ in progress:
            # Прямой проход
            output, (hidden, cell) = model.lstm(current_input, (hidden, cell))
            logits = model.fc(output)

            # Применяем температуру
            scaled_logits = logits / max(temperature, 1e-7)
            probs = torch.sigmoid(scaled_logits)

            # Генерация следующего шага
            if sample:
                next_step = torch.bernoulli(probs)
            else:
                next_step = (probs > 0.5).float()

            generated.append(next_step.squeeze(0).cpu().numpy())
            current_input = next_step

    # Объединение с оригиналом
    generated_roll = np.array(generated).reshape(-1, 128)
    full_roll = np.concatenate([piano_roll, generated_roll], axis=0)

    # Конвертация обратно в MIDI
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=program)

    # Поиск интервалов для каждой ноты
    for pitch in range(128):
        diff = np.diff(
            np.pad(full_roll[:, pitch], (1, 1), 'constant'),
            axis=0
        )
        note_ons = np.where(diff == 1)[0]
        note_offs = np.where(diff == -1)[0] - 1

        # Выравнивание количества начал и концов
        if len(note_ons) > len(note_offs):
            note_offs = np.append(note_offs, len(full_roll) - 1)

        for start, end in zip(note_ons, note_offs):
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100,
                    pitch=pitch,
                    start=start * time_step,
                    end=(end + 1) * time_step
                )
            )

    midi.instruments.append(instrument)
    midi.write(output_midi_path)
    print(f"Generated MIDI saved to {output_midi_path}")
    print(f"Original length: {len(piano_roll)} steps")
    print(f"Generated length: {num_iterations} steps")
    print(f"Total length: {len(full_roll)} steps")