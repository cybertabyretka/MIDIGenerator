import os
import random
import shutil
from pathlib import Path


def flatten_folders(source_dir, target_dir):
    source_path = Path(source_dir)
    target_path = Path(target_dir)

    target_path.mkdir(parents=True, exist_ok=True)

    file_counter = {}

    for root, _, files in os.walk(source_path):
        for file in files:
            src_file = Path(root) / file
            dst_file = target_path / file

            if dst_file.exists():
                name, ext = os.path.splitext(file)
                if name in file_counter:
                    file_counter[name] += 1
                else:
                    file_counter[name] = 1
                new_name = f"{name}_{file_counter[name]}{ext}"
                dst_file = target_path / new_name

            shutil.copy2(src_file, dst_file)


def split_to_train_test(source_dir, train_dir, test_dir, test_size=0.2, random_seed=None):
    source_path = Path(source_dir)
    train_path = Path(train_dir)
    test_path = Path(test_dir)

    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)

    all_files = [f for f in source_path.iterdir() if f.is_file()]

    if not all_files:
        print(f"В исходной директории '{source_dir}' нет файлов")
        return

    if random_seed is not None:
        random.seed(random_seed)

    random.shuffle(all_files)

    split_index = int(len(all_files) * (1 - test_size))

    train_files = all_files[:split_index]
    test_files = all_files[split_index:]

    for file in train_files:
        shutil.copy2(file, train_path / file.name)

    for file in test_files:
        shutil.copy2(file, test_path / file.name)

    print(f"Всего файлов: {len(all_files)}")
    print(f"Тренировочных: {len(train_files)} ({len(train_files) / len(all_files):.1%})")
    print(f"Тестовых: {len(test_files)} ({len(test_files) / len(all_files):.1%})")
    print(f"Файлы успешно разделены:\nTrain: {train_dir}\nTest: {test_dir}")
