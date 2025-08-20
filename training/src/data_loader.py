import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split

class GenresDataset(Dataset):
    data: list[tuple[str, int]]

    def __init__(self, processed_data_dir, transform=None):
        self.data = []
        self.processed_data_dir = processed_data_dir
        self.transform = transform
        self.genres = sorted([d for d in os.listdir(processed_data_dir) if os.path.isdir(os.path.join(processed_data_dir, d))])
        self.genre_to_label = {genre: i for i, genre in enumerate(self.genres)}

        for genre in self.genres:
            genre_dir = os.path.join(self.processed_data_dir, genre)
            for file_name in os.listdir(genre_dir):
                if file_name.endswith('.pt'):
                    file_path = os.path.join(genre_dir, file_name)
                    self.data.append((file_path, self.genre_to_label[genre]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        file_path, label = self.data[index]
        spectrogram: torch.Tensor = torch.load(file_path)

        # Force mono
        if spectrogram.size(0) != 1:
            # Average channels
            spectrogram = spectrogram.mean(dim=0, keepdim=True)


        if self.transform:
            spectrogram = self.transform(spectrogram)

        return spectrogram, label

def get_data_loaders(validation_split=0.2):
    dataset = GenresDataset('data/processed')

    # Split dataset into training and validation
    dataset_size = len(dataset)
    val_size = int(validation_split * dataset_size)
    train_size = dataset_size - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    return train_loader, val_loader

if __name__ == '__main__':
    train_loader, val_loader = get_data_loaders()

    print("Training data:")
    for spectrograms, labels in train_loader:
        print(spectrograms.shape, labels.shape)
        break

    print("\nValidation data:")
    for spectrograms, labels in val_loader:
        print(spectrograms.shape, labels.shape)
        break
