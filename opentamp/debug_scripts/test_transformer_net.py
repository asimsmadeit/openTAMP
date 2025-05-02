import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import itertools
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Add the parent directory to the path to import the TransformerNet
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Define a simpler TransformerNet class
class SimpleTransformerNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_heads=4, num_layers=2):
        super(SimpleTransformerNet, self).__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x, is_sequential=True):
        # x shape: [batch_size, seq_len, input_dim]
        
        # Project input to hidden dimension
        x = self.input_projection(x)  # [batch_size, seq_len, hidden_dim]
        
        # Apply transformer encoder
        x = self.transformer_encoder(x)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last token's representation for classification
        x = x[:, -1, :]  # [batch_size, hidden_dim]
        
        # Project to output dimension
        x = self.output_projection(x)  # [batch_size, output_dim]
        
        return x
    
    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class

def generate_permutation_dataset(batch_size=64, val_split=0.2):
    """
    Generate a dataset of permutations of [1,2,3,4] and their completions.
    Input: First three elements of a permutation
    Output: The fourth element
    """
    # Generate all permutations of [1,2,3,4]
    permutations = list(itertools.permutations([1, 2, 3, 4]))
    
    # Convert to numpy arrays
    X = []  # First three elements
    y = []  # Fourth element
    
    for perm in permutations:
        X.append(perm[:3])
        y.append(perm[3] - 1)  # Subtract 1 to get 0-indexed classes (0,1,2,3)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    
    # Normalize inputs to range [0,1]
    X = (X - 1) / 3.0
    
    # Shuffle the data
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    # Split into train and validation sets
    val_size = int(val_split * len(X))
    X_train, X_val = X[val_size:], X[:val_size]
    y_train, y_val = y[val_size:], y[:val_size]
    
    # Convert to PyTorch tensors
    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train)
    X_val = torch.tensor(X_val)
    y_val = torch.tensor(y_val)
    
    # Create DataLoaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    return train_loader, val_loader

def train_model(model, train_loader, val_loader, epochs=100, lr=0.001, device='cpu'):
    """Train the TransformerNet model"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device).unsqueeze(-1), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += targets.size(0)
            correct_train += (predicted == targets).sum().item()
        
        train_loss = train_loss / len(train_loader)
        train_accuracy = 100 * correct_train / total_train
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device).unsqueeze(-1), targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += targets.size(0)
                correct_val += (predicted == targets).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * correct_val / total_val
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
    
    return train_losses, val_losses, train_accuracies, val_accuracies

def test_model_on_examples(model, device='cpu'):
    """Test the model on a few examples to verify it works"""
    model.eval()
    
    # Create a few test examples
    test_sequences = [
        [1, 2, 3],  # Expect 4
        [1, 3, 2],  # Expect 4
        [2, 1, 3],  # Expect 4
        [2, 3, 1],  # Expect 4
        [3, 1, 2],  # Expect 4
        [3, 2, 1],  # Expect 4
        [1, 2, 4],  # Expect 3
        [2, 3, 4],  # Expect 1
    ]
    
    # Normalize inputs
    test_sequences = torch.tensor([(np.array(seq) - 1) / 3.0 for seq in test_sequences], dtype=torch.float32)
    test_sequences = test_sequences.to(device).unsqueeze(-1)
    
    with torch.no_grad():
        outputs = model(test_sequences)
        _, predicted = torch.max(outputs.data, 1)
    
    # Convert back to 1-indexed
    predicted = predicted.cpu().numpy() + 1
    
    print("\nTest Examples:")
    for i, seq in enumerate(test_sequences):
        # Convert normalized values back to original
        original_seq = seq.cpu().numpy()[:, 0] * 3.0 + 1
        print(f"Sequence: {original_seq.astype(int)} → Predicted: {predicted[i]}")

def plot_results(train_losses, val_losses, train_accuracies, val_accuracies):
    """Plot the training and validation losses and accuracies"""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Training and Validation Accuracy')
    
    plt.tight_layout()
    plt.savefig('transformer_training_results.png')
    plt.show()

def main():
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Generate dataset
    train_loader, val_loader = generate_permutation_dataset(batch_size=64)
    
    # Create model
    # Input dimension is 1 (each element in the sequence is a single value)
    # Output dimension is 4 (four possible classes for the fourth number)
    model = SimpleTransformerNet(
        input_dim=1,
        output_dim=4,
        hidden_dim=64,
        num_heads=4,
        num_layers=2
    )
    
    # Train the model
    train_losses, val_losses, train_accuracies, val_accuracies = train_model(
        model, train_loader, val_loader, epochs=100, lr=0.001, device=device
    )
    
    # Test the model on examples
    test_model_on_examples(model, device)
    
    # Plot results
    plot_results(train_losses, val_losses, train_accuracies, val_accuracies)
    
    # Save the model
    torch.save(model.state_dict(), 'transformer_permutation_model.pt')
    print("Model saved to transformer_permutation_model.pt")

if __name__ == "__main__":
    main() 