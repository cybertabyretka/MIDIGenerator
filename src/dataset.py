import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pretty_midi
from tqdm import tqdm


class MidiDataset(Dataset):
    def __init__(self, directory, seq_length=100, time_step=0.125, max_files=None):
        self.directory = directory
        self.seq_length = seq_length
        self.time_step = time_step
        self.file_paths = []
        self.sequences = []

        for file in os.listdir(directory):
            if file.endswith((".mid", ".midi")):
                self.file_paths.append(os.path.join(directory, file))

        if max_files is not None:
            self.file_paths = self.file_paths[:max_files]

        self._process_files()

    def _midi_to_pianoroll(self, file_path):
        try:
            midi = pretty_midi.PrettyMIDI(file_path)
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
        print(f"Processing {len(self.file_paths)} MIDI files...")
        for file_path in tqdm(self.file_paths):
            piano_roll = self._midi_to_pianoroll(file_path)

            num_sequences = piano_roll.shape[0] // self.seq_length
            for i in range(num_sequences):
                start = i * self.seq_length
                end = start + self.seq_length
                seq = piano_roll[start:end]

                if np.any(seq):
                    self.sequences.append(seq)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]

        inputs = sequence[:-1]
        targets = sequence[1:]

        return torch.tensor(inputs, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)
