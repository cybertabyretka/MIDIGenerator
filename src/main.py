import torch
from models.lstm import MidiLSTM
from generator import generate_midi
from utils.midi import play_midi


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MidiLSTM(input_size=128, hidden_size=512, num_layers=3)
    model.load_state_dict(torch.load("../data/models/midi_generator.pth", map_location=device))

    generate_midi(
        model=model,
        input_midi_path="../data/datasets/separated/test/1000_Oceans.mid",
        output_midi_path="../data/generated/generated3.mid",
        num_iterations=200,
        seq_length=100,
        temperature=0.7,
        sample=True
    )
