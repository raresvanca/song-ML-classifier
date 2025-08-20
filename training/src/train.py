import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from model import GenreClassifier
from data_loader import get_data_loaders

os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.2'

checkpoint_path = 'training/checkpoints/genre_classifier.pth'

def train(model: GenreClassifier, device: torch.device, train_loader, val_loader, epochs, optimizer, criterion):
    best_val_acc = 0.0
    patience = 10  # Early stopping patience
    patience_counter = 0
    
    # Add learning rate scheduler
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    if not os.path.exists('training/checkpoints'):
        os.makedirs('training/checkpoints')

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_running_loss = 0.0  # Renamed for clarity
        correct_train = 0
        total_train = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_loss = train_running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train

        # Validation phase
        model.eval()
        val_running_loss = 0.0  # Renamed for clarity
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_loss = val_running_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val

        print(f'Epoch {epoch+1}/{epochs} - '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%', flush=True)

        # Update learning rate scheduler
        scheduler.step(val_acc)

        # Save the best model and implement early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0  # Reset patience counter
            torch.save(model.state_dict(), checkpoint_path)
            print(f'New best model saved to {checkpoint_path} with accuracy {val_acc:.2f}%', flush=True)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping triggered after {epoch+1} epochs', flush=True)
                break


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = GenreClassifier(num_genres=10).to(device)

    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f'Loaded model from {checkpoint_path}')

    train_loader, val_loader = get_data_loaders()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train(model, device, train_loader, val_loader, epochs=100, optimizer=optimizer, criterion=criterion)
