import pygame
import time
import pretty_midi
import numpy as np


def play_midi(midi_file_path):
    pygame.init()
    pygame.mixer.init()

    try:
        pygame.mixer.music.load(midi_file_path)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

    except Exception as e:
        print(f"Ошибка воспроизведения: {e}")
    finally:
        pygame.mixer.quit()


def midi_to_pianoroll(file_path, seq_length=100, time_step=0.125):
    midi = pretty_midi.PrettyMIDI(file_path)
    piano_roll = midi.get_piano_roll(fs=int((1 / time_step))).T
    piano_roll = (piano_roll > 0).astype(np.float32)

    sequences = []
    for i in range(0, piano_roll.shape[0] - seq_length, seq_length):
        seq = piano_roll[i:i + seq_length]
        sequences.append(seq)
    return sequences


def pianoroll_to_midi(pianoroll, output_path, time_step=0.125):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    pianoroll = pianoroll.T

    for pitch in range(128):
        changes = np.diff(pianoroll[pitch], prepend=0)
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        for start, end in zip(starts, ends):
            start_time = start * time_step
            end_time = end * time_step
            note = pretty_midi.Note(
                velocity=100,
                pitch=pitch,
                start=start_time,
                end=end_time
            )
            instrument.notes.append(note)

    midi.instruments.append(instrument)
    midi.write(output_path)
