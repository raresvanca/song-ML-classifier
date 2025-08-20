import argparse
import os
import torch
import torchaudio
import torch.nn.functional as F
from model import GenreClassifier

# Set environment variable for ROCm compatibility
os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.2'

# Audio processing parameters (same as in process_data.py)
SAMPLE_RATE = 22050
CHUNK_DURATION = 30
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# Genre labels (same order as in data_loader.py)
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

def load_model(checkpoint_path, num_genres=10, device='cpu'):
    """Load the trained model from checkpoint."""
    model = GenreClassifier(num_genres=num_genres)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def process_audio_file(filepath, device='cpu'):
    """Process a WAV file into a mel spectrogram tensor (same as process_data.py)."""
    # Load audio file
    waveform, sr = torchaudio.load(filepath)

    # Resample if necessary
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

    # Take first 30 seconds
    chunk_size = SAMPLE_RATE * CHUNK_DURATION
    if waveform.shape[1] > chunk_size:
        waveform = waveform[:, :chunk_size]
    elif waveform.shape[1] < chunk_size:
        # Pad with zeros if shorter than 30 seconds
        padding = chunk_size - waveform.shape[1]
        waveform = F.pad(waveform, (0, padding))

    # Create mel spectrogram transform
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    # Convert to mel spectrogram
    mel_spec = mel_transform(waveform)

    # Convert to decibels
    mel_spec_db = torchaudio.functional.amplitude_to_DB(mel_spec, multiplier=10.0, amin=1e-10, db_multiplier=0)

    # Force mono (average channels if stereo)
    if mel_spec_db.size(0) != 1:
        mel_spec_db = mel_spec_db.mean(dim=0, keepdim=True)

    # Add batch dimension
    mel_spec_db = mel_spec_db.unsqueeze(0)  # Shape: [1, 1, n_mels, time_steps]

    return mel_spec_db.to(device)

def predict_genre(model, audio_tensor):
    """Make prediction and return top 2 results with probabilities."""
    with torch.no_grad():
        outputs = model(audio_tensor)
        probabilities = F.softmax(outputs, dim=1)

        # Get top 2 predictions
        top_probs, top_indices = torch.topk(probabilities, 2, dim=1)

        return top_probs[0], top_indices[0]

def main():
    parser = argparse.ArgumentParser(description='Classify music genre from WAV file')
    parser.add_argument('wav_file', type=str, help='Path to the WAV file to classify')
    parser.add_argument('--checkpoint', type=str, default='training/checkpoints/genre_classifier.pth',
                        help='Path to the trained model checkpoint')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                        help='Device to use for inference')

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.wav_file):
        print(f"Error: WAV file '{args.wav_file}' not found.")
        return

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file '{args.checkpoint}' not found.")
        return

    # Set device
    device = torch.device('cuda' if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    try:
        # Load model
        print("Loading trained model...")
        model = load_model(args.checkpoint, num_genres=len(GENRES), device=str(device))
        print("Model loaded successfully!")

        # Process audio file
        print(f"Processing audio file: {args.wav_file}")
        audio_tensor = process_audio_file(args.wav_file, str(device))
        print(f"Audio processed. Tensor shape: {audio_tensor.shape}")

        # Make prediction
        print("Making prediction...")
        top_probs, top_indices = predict_genre(model, audio_tensor)

        # Display results
        print("\n" + "="*50)
        print("GENRE CLASSIFICATION RESULTS")
        print("="*50)

        for i in range(2):
            genre = GENRES[top_indices[i]]
            probability = top_probs[i].item() * 100
            print(f"{i+1}. {genre.capitalize():12} - {probability:.2f}%")

        print("="*50)
        os._exit(0)

    except Exception as e:
        print(f"Error during processing: {e}")

if __name__ == "__main__":
    main()
