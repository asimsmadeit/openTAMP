import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
import itertools
from tqdm import tqdm
import torch.nn.functional as F
import math

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Define a dataset class for permutations
class PermutationDataset(Dataset):
    def __init__(self, num_samples, seq_length=4, add_noise=True, noise_scale=0.1):
        self.seq_length = seq_length
        self.data = []
        
        # Generate all possible permutations of (1,2,3,4)
        base_seq = list(range(1, seq_length + 1))
        all_perms = list(itertools.permutations(base_seq))
        
        # Sample with replacement to get desired number of samples
        indices = np.random.choice(len(all_perms), size=num_samples)
        for idx in indices:
            perm = list(all_perms[idx])
            # For each permutation, create samples with different prefix lengths
            for prefix_len in range(1, seq_length):
                x = perm[:prefix_len]
                y = perm[prefix_len:]
                
                # Pad x to fixed length
                x_padded = x + [0] * (seq_length - len(x))
                # Pad y to fixed length
                y_padded = y + [0] * (seq_length - len(y))
                
                # Add i.i.d. uniform random noise if specified
                if add_noise:
                    # Create noise for x (but preserve zeros for padding)
                    x_noise_tensor = np.array(x_padded).astype(float)
                    for i in range(len(x)):  # Only add noise to non-padding elements
                        x_noise_tensor[i] += np.random.normal(0.25, noise_scale/4)  # Gaussian with 95% within [0, 0.5*noise_scale]
                    
                    # Create noise for y (but preserve zeros for padding)
                    y_noise_tensor = np.array(y_padded).astype(float)
                    for i in range(len(y)):  # Only add noise to non-padding elements
                        y_noise_tensor[i] += np.random.normal(0.25, noise_scale/4)  # Gaussian with 95% within [0, 0.5*noise_scale]
                    
                    self.data.append((x_noise_tensor, y_noise_tensor))
                else:
                    self.data.append((x_padded, y_padded))
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x, y = self.data[idx]
        # Convert to tensors
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        return x, y

# Multimodal Gaussian Mixture Model Loss
class GaussianMixtureLoss(nn.Module):
    def __init__(self, n_components=4, eps=1e-6):
        super(GaussianMixtureLoss, self).__init__()
        self.n_components = n_components
        self.eps = eps
        
    def forward(self, means, variances, weights, target, mask=None):
        # means: [batch_size, seq_len, n_components]
        # variances: [batch_size, seq_len, n_components]
        # weights: [batch_size, seq_len, n_components]
        # target: [batch_size, seq_len]
        
        # Ensure variances are positive
        variances = variances.clamp(min=self.eps)
        
        # Normalize mixture weights
        weights = F.softmax(weights, dim=-1)
        
        # Expand target for broadcasting
        target_expanded = target.unsqueeze(-1).expand_as(means)
        
        # Calculate log probability for each component
        log_prob = -0.5 * (torch.log(2 * math.pi * variances) + (target_expanded - means)**2 / variances)
        
        # Weight the log probabilities by mixture weights
        weighted_log_prob = log_prob + torch.log(weights + self.eps)
        
        # Use log-sum-exp trick for numerical stability
        max_weighted_log_prob = torch.max(weighted_log_prob, dim=-1, keepdim=True)[0]
        log_sum = max_weighted_log_prob + torch.log(
            torch.sum(torch.exp(weighted_log_prob - max_weighted_log_prob), dim=-1, keepdim=True) + self.eps
        )
        
        # Negative log likelihood
        nll = -log_sum.squeeze(-1)
        
        # Apply mask if provided (for padding)
        if mask is not None:
            nll = nll * mask
            return nll.sum() / mask.sum() if mask.sum() > 0 else nll.sum()
        
        return nll.mean()

# Transformer model for sequence prediction with Gaussian Mixture outputs
class PermutationTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward, n_components=4):
        super(PermutationTransformer, self).__init__()
        self.embedding = nn.Linear(1, d_model)  # Changed to Linear for continuous inputs
        self.pos_encoder = nn.Embedding(10, d_model)  # Position encoding
        self.n_components = n_components
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output three values per component: mean, log variance, and mixture weight
        self.fc_means = nn.Linear(d_model, n_components)
        self.fc_logvars = nn.Linear(d_model, n_components)
        self.fc_weights = nn.Linear(d_model, n_components)
        
        self.d_model = d_model
        
    def forward(self, x):
        # Reshape x for embedding
        x_reshaped = x.unsqueeze(-1)
        
        # Create position indices
        positions = torch.arange(0, x.size(1), device=x.device).unsqueeze(0).expand(x.size(0), -1)
        
        # Embed both tokens and positions
        x_embedded = self.embedding(x_reshaped)
        pos_embedded = self.pos_encoder(positions)
        
        # Combine embeddings
        x = x_embedded + pos_embedded
        
        # Pass through transformer
        x = self.transformer_encoder(x)
        
        # Project to means, log variances, and mixture weights
        means = self.fc_means(x)  # [batch_size, seq_len, n_components]
        logvars = self.fc_logvars(x)  # [batch_size, seq_len, n_components]
        weights = self.fc_weights(x)  # [batch_size, seq_len, n_components]
        
        # Convert log variances to variances
        vars = torch.exp(logvars)
        
        return means, vars, weights
    
    def predict_next(self, prefix):
        """Predict the next element given a prefix"""
        device = next(self.parameters()).device
        prefix_tensor = torch.tensor(prefix, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            means, vars, weights = self(prefix_tensor)
            
            # Get prediction for the last position
            next_means = means[0, -1].cpu().numpy()  # [n_components]
            next_vars = vars[0, -1].cpu().numpy()  # [n_components]
            next_weights = F.softmax(weights[0, -1], dim=-1).cpu().numpy()  # [n_components]
            
            # Sample component according to mixture weights
            component_idx = np.random.choice(self.n_components, p=next_weights)
            
            # Sample from the selected Gaussian component
            next_value = np.random.normal(next_means[component_idx], np.sqrt(next_vars[component_idx]))
            
            # Ensure the value is within valid range
            next_value = max(1, min(5, next_value))
        
        return next_value, next_means, next_vars, next_weights
    
    def generate_sequence(self, start=None, max_length=4):
        """Generate a complete sequence starting from an optional prefix"""
        if start is None:
            start = []
        
        sequence = list(start)
        component_info = []
        
        while len(sequence) < max_length:
            next_token, means, vars, weights = self.predict_next(sequence)
            sequence.append(next_token)
            component_info.append((means, vars, weights))
        
        return sequence, component_info

# Function to train the model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Training"):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            means, vars, weights = model(inputs)
            
            # Create mask for padding (0 values in targets)
            mask = (targets != 0).float()
            
            # Calculate loss
            loss = criterion(means, vars, weights, targets, mask)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
            # Calculate accuracy (using most likely component)
            weights_softmax = F.softmax(weights, dim=-1)
            most_likely_component = torch.argmax(weights_softmax, dim=-1)
            batch_size, seq_len = inputs.size()
            
            # Extract means for the most likely component
            idx = most_likely_component.unsqueeze(-1)
            predicted_means = torch.gather(means, 2, idx).squeeze(-1)
            
            # Round predictions to nearest integer
            predicted = torch.round(predicted_means)
            
            # Calculate accuracy
            correct = (torch.abs(predicted - targets) < 0.5) & (mask.bool())
            train_correct += correct.sum().item()
            train_total += mask.sum().item()
        
        train_loss = train_loss / len(train_loader.dataset)
        train_acc = train_correct / train_total if train_total > 0 else 0
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Validation"):
                inputs, targets = inputs.to(device), targets.to(device)
                
                means, vars, weights = model(inputs)
                
                # Create mask for padding (0 values in targets)
                mask = (targets != 0).float()
                
                # Calculate loss
                loss = criterion(means, vars, weights, targets, mask)
                val_loss += loss.item() * inputs.size(0)
                
                # Calculate accuracy (using most likely component)
                weights_softmax = F.softmax(weights, dim=-1)
                most_likely_component = torch.argmax(weights_softmax, dim=-1)
                batch_size, seq_len = inputs.size()
                
                # Extract means for the most likely component
                idx = most_likely_component.unsqueeze(-1)
                predicted_means = torch.gather(means, 2, idx).squeeze(-1)
                
                # Round predictions to nearest integer
                predicted = torch.round(predicted_means)
                
                # Calculate accuracy
                correct = (torch.abs(predicted - targets) < 0.5) & (mask.bool())
                val_correct += correct.sum().item()
                val_total += mask.sum().item()
        
        val_loss = val_loss / len(val_loader.dataset)
        val_acc = val_correct / val_total if val_total > 0 else 0
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    return train_losses, val_losses, train_accs, val_accs

# Function to visualize training results
def plot_training_results(train_losses, val_losses, train_accs, val_accs):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Training Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('permutation_training_results.png')
    plt.show()

# Function to evaluate the model and visualize confusion matrix
def evaluate_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    all_preds = []
    all_targets = []
    all_component_weights = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            means, vars, weights = model(inputs)
            
            # Get predictions for non-padding positions
            mask = (targets != 0).float()
            
            # Calculate most likely component
            weights_softmax = F.softmax(weights, dim=-1)
            most_likely_component = torch.argmax(weights_softmax, dim=-1)
            
            # Extract means for the most likely component
            idx = most_likely_component.unsqueeze(-1)
            predicted_means = torch.gather(means, 2, idx).squeeze(-1)
            
            # Round predictions to nearest integer
            predicted = torch.round(predicted_means)
            
            # Collect predictions, targets, and component weights for non-padding positions
            for i in range(targets.size(0)):
                for j in range(targets.size(1)):
                    if mask[i, j] > 0:
                        all_preds.append(predicted[i, j].cpu().item())
                        all_targets.append(targets[i, j].cpu().item())
                        all_component_weights.append(weights_softmax[i, j].cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_component_weights = np.array(all_component_weights)
    
    # Calculate accuracy
    accuracy = np.mean(np.abs(all_preds - all_targets) < 0.5)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # Create confusion matrix (rounding predictions and targets)
    cm = confusion_matrix(np.round(all_targets), np.round(all_preds))
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('permutation_confusion_matrix.png')
    plt.show()
    
    # Plot component weight distribution
    plt.figure(figsize=(10, 6))
    for i in range(model.n_components):
        plt.hist(all_component_weights[:, i], alpha=0.5, label=f'Component {i+1}')
    plt.xlabel('Component Weight')
    plt.ylabel('Frequency')
    plt.title('Distribution of Mixture Component Weights')
    plt.legend()
    plt.savefig('component_weights_distribution.png')
    plt.show()
    
    # Demonstrate model rollouts
    visualize_rollouts(model)
    
    return accuracy

# Function to visualize model rollouts
def visualize_rollouts(model):
    seq_length = 3
    base_seq = list(range(1, seq_length + 1))
    all_perms = list(itertools.permutations(base_seq))
    
    print("\n=== Model Rollout Examples ===")
    
    # Example 2: Complete sequences from different prefixes
    print("\nCompleting sequences from prefixes:")
    for prefix_len in range(1, seq_length):
        print(f"\nWith prefix length {prefix_len}:")
        # Sample 3 random permutations
        for _ in range(3):
            perm = list(all_perms[np.random.randint(0, len(all_perms))])
            prefix = perm[:prefix_len]
            true_suffix = perm[prefix_len:]
            
            # Add uniform random noise to prefix and true suffix
            noise_scale = 0.1
            noisy_prefix = [p + np.random.normal(0.25, noise_scale/4) for p in prefix]
            noisy_true_suffix = [s + np.random.normal(0.25, noise_scale/4) for s in true_suffix]
            prefix = noisy_prefix
            true_suffix = noisy_true_suffix
            
            predicted_sequence, component_info = model.generate_sequence(start=prefix, max_length=seq_length)
            predicted_suffix = predicted_sequence[prefix_len:]
            
            print(f"Prefix: {prefix}, True: {true_suffix}, Predicted: {predicted_suffix}")
            # Print component information
            for i, (means, vars, weights) in enumerate(component_info):
                print(f"  Step {i+1} components:")
                for j in range(model.n_components):
                    print(f"    Component {j+1}: Mean={means[j]:.2f}, Std={np.sqrt(vars[j]):.2f}, Weight={weights[j]:.2f}")
    
    # Example 3: Visualize step-by-step prediction with mixture components
   #  print("\nStep-by-step prediction with mixture components:")
    # # Choose a random permutation
    # perm = list(all_perms[np.random.randint(0, len(all_perms))])
    # print(f"True sequence: {perm}")
    
    # current = [pe,]
    
    # for i in range(1, seq_length):
        # next_token, means, vars, weights = model.predict_next(current)
        # current.append(next_token)
        
        # print(f"After step {i+1}:")
        # for j in range(model.n_components):
            # print(f"  Component {j+1}: Mean={means[j]:.2f}, Std={np.sqrt(vars[j]):.2f}, Weight={weights[j]:.2f}")
        # print(f"  Sampled value: {next_token}")
    
    # print(f"Final sequence: {current}")
    
    # Visualize mixture components for a specific prediction
    plt.figure(figsize=(12, 6))
    
    # Choose a random prefix
    prefix = list(all_perms[np.random.randint(0, len(all_perms))][:2])
    print(f"\nVisualizing mixture components for prefix: {prefix}")
    
    # Get prediction
    next_token, means, vars, weights = model.predict_next(prefix)
    
    # Plot the mixture components
    x = np.linspace(0.5, 4.5, 1000)
    y_total = np.zeros_like(x)
    
    for j in range(model.n_components):
        y_component = weights[j] * np.exp(-0.5 * ((x - means[j]) / np.sqrt(vars[j]))**2) / (np.sqrt(2 * np.pi * vars[j]))
        plt.plot(x, y_component, label=f'Component {j+1} (μ={means[j]:.2f}, σ={np.sqrt(vars[j]):.2f}, w={weights[j]:.2f})')
        y_total += y_component
    
    plt.plot(x, y_total, 'k--', linewidth=2, label='Mixture PDF')
    plt.axvline(x=next_token, color='r', linestyle='-', label=f'Sampled value: {next_token}')
    
    plt.xlabel('Value')
    plt.ylabel('Probability Density')
    plt.title(f'Gaussian Mixture Model for Predicting Next Value after {prefix}')
    plt.legend()
    plt.grid(True)
    plt.savefig('mixture_components_visualization.png')
    # plt.show()

# Main function to run the experiment
def main():
    # Hyperparameters
    batch_size = 32
    num_epochs = 5
    learning_rate = 0.0001
    n_components = 8  # Number of mixture components
    
    # Model parameters
    vocab_size = 4  # 0 (padding) + 1,2,3,4
    d_model = 256
    nhead = 8
    num_layers = 4
    dim_feedforward = 64
    
    # Create datasets
    train_dataset = PermutationDataset(num_samples=10000, add_noise=True, noise_scale=0.1, seq_length=3)
    val_dataset = PermutationDataset(num_samples=1000, add_noise=True, noise_scale=0.1, seq_length=3)
    test_dataset = PermutationDataset(num_samples=1000, add_noise=True, noise_scale=0.1, seq_length=3)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialize model, loss function, and optimizer
    model = PermutationTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        n_components=n_components
    )
    
    criterion = GaussianMixtureLoss(n_components=n_components)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.001)
    
    # Train the model
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, num_epochs
    )
    
    # Plot training results
    # plot_training_results(train_losses, val_losses, train_accs, val_accs)
    
    # Evaluate the model
    test_accuracy = evaluate_model(model, test_loader)
    
    # Save the model
    torch.save(model.state_dict(), 'permutation_transformer.pt')
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
