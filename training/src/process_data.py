# scripts/process_data.py
import os
import torchaudio
import torch
from pathlib import Path, PosixPath
import concurrent.futures

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

SAMPLE_RATE = 22050  # GTZAN standard
CHUNK_DURATION = 30  # seconds

# Mel spectrogram parameters
N_MELS = 128  # Number of Mel bands to generate.
N_FFT = 2048  # Size of the Fast Fourier Transform (FFT) window.
HOP_LENGTH = 512  # Number of samples between successive FFT windows.

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)

def process_file(filepath, genre):
    waveform, sr = torchaudio.load(filepath)

    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

    num_samples = waveform.shape[1]
    chunk_size = SAMPLE_RATE * CHUNK_DURATION
    base_name = os.path.splitext(os.path.basename(filepath))[0]

    # Create target dir
    out_dir = PROC_DIR / genre
    out_dir.mkdir(parents=True, exist_ok=True)

    # Split into 30s chunks
    for i, start in enumerate(range(0, num_samples, chunk_size)):
        end = start + chunk_size
        if end > num_samples:
            break  # ignore leftovers shorter than 30s
        chunk = waveform[:, start:end]

        # Convert to Mel spectrogram
        mel_spec = mel_transform(chunk)

        # Optionally: convert to decibels for better numerical range
        mel_spec_db = torchaudio.functional.amplitude_to_DB(mel_spec, multiplier=10.0, amin=1e-10, db_multiplier=0)


        out_path = os.path.join(out_dir, f"{base_name}_chunk{i}.pt")
        torch.save(mel_spec_db, out_path)

def main():
    files_to_process = []
    for genre_dir in RAW_DIR.iterdir():
        if genre_dir.is_dir():
            genre = genre_dir.name
            for file in genre_dir.glob("*.wav"):
                files_to_process.append((file, genre))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(process_file, file, genre) for file, genre in files_to_process]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Error processing file: {e}")


if __name__ == "__main__":
    main()
