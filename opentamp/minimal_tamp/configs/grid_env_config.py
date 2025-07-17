from opentamp.envs.floorplan_env_oneroom import FloorplanEnvOneroom
from opentamp.minimal_tamp.env import NavEnv
from opentamp.minimal_tamp.custom_plan_logic import SimpleNavCustomPlanLogic
from opentamp.minimal_tamp.custom_rollout_logic import SimpleNavCustomRolloutLogicOneRoom
import torch.nn as nn
import torch
import math
import numpy as np
from collections import OrderedDict

class SimpleNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(SimpleNetCrossEntropy, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.lr = 1e-4
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)

    def predict_as_discrete(self, x):
        logits = self.forward(x)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    
    def loss_function(self, x, target):
        logits = self.forward(x)
        target = target.long()
        return nn.functional.cross_entropy(logits, target)
    
class SimpleNetMSE(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(SimpleNetMSE, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.lr = 1e-4

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)
    
    def predict_as_discrete(self, x):
        logits = self.forward(x)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    
    def loss_function(self, x, target):
        return nn.functional.mse_loss(self.forward(x), target)


class SimpleNetMSEMinLoss(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(SimpleNetMSEMinLoss, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.lr = 1e-4

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)
    
    def predict_as_discrete(self, x):
        logits = self.forward(x)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    
    def loss_function(self, x, target_list):
        predictions = self.forward(x)  # [batch_size, output_dim]
        
        # target_list should be [batch_size, num_targets, output_dim]
        if isinstance(target_list, list):
            target_tensor = torch.stack(target_list)
        else:
            target_tensor = target_list
        
        # Handle case where target_tensor is 2D [batch_size, output_dim]
        if len(target_tensor.shape) == 2:
            # Convert to 3D by adding a dimension: [batch_size, 1, output_dim]
            target_tensor = target_tensor.unsqueeze(1)
        
        batch_size, num_targets, output_dim = target_tensor.shape
        
        # Expand predictions to match target dimensions
        predictions_expanded = predictions.unsqueeze(1).expand(-1, num_targets, -1)  # [batch_size, num_targets, output_dim]
        
        # Compute MSE loss for each target option
        losses = torch.sum((predictions_expanded - target_tensor) ** 2, dim=2)  # [batch_size, num_targets]
        
        # Take minimum loss for each batch item
        min_losses, _ = torch.min(losses, dim=1)  # [batch_size]
        
        # Return mean of minimum losses across batch
        return torch.mean(min_losses)

class SimpleTransformerNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_heads=4, num_layers=2):
        super(SimpleTransformerNetCrossEntropy, self).__init__()
        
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
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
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

    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long()
        return nn.functional.cross_entropy(logits, target)


class SimpleTransformerNetMSE(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_heads=4, num_layers=2):
        super(SimpleTransformerNetMSE, self).__init__()
        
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
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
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

    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        return nn.functional.mse_loss(logits, target)
    

class MultimodalGaussianTransformerNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_heads=4, num_layers=4, num_modes=5, max_seq_len=100):
        super(MultimodalGaussianTransformerNet, self).__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Standard Transformer positional encoding
        self.register_buffer("positional_encoding", self._create_positional_encoding(max_seq_len, hidden_dim))
        
        # Layer normalization
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # Transformer encoder layers with causal mask
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.2,
            batch_first=True,
            norm_first=True  # Apply normalization before each sub-layer
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Create causal mask
        self.register_buffer("causal_mask", self._create_causal_mask(max_seq_len))
        
        # Output layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # For multimodal Gaussian output
        self.num_modes = num_modes
        self.output_dim = output_dim
        
        # Each mode has: mean (output_dim), log_variance (output_dim), and weight (1)
        # Total parameters per mode: 2*output_dim + 1
        self.mode_params = nn.Linear(hidden_dim, num_modes * (2 * output_dim + 1))
        
    def _create_positional_encoding(self, max_seq_len, d_model):
        # Create standard sinusoidal positional encoding
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_encoding = torch.zeros(max_seq_len, d_model)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)  # [1, max_seq_len, d_model]
    
    def _create_causal_mask(self, max_seq_len):
        # Create a causal mask (upper triangular with True values)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        return mask
    
    def forward(self, x, is_sequential=True, dict_output=False):
        # x shape: [batch_size, seq_len, input_dim]
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
            
        batch_size, seq_len, _ = x.shape
        
        # Project input to hidden dimension
        x = self.input_projection(x)  # [batch_size, seq_len, hidden_dim]
        
        # Add positional encoding
        x = x + self.positional_encoding[:, :seq_len, :]
        
        # Apply input layer normalization
        x = self.input_norm(x)
        
        # Apply transformer encoder with causal mask
        mask = self.causal_mask[:seq_len, :seq_len]
        x = self.transformer_encoder(x, mask=mask, is_causal=True)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last token's representation
        x = x[:, -1, :]  # [batch_size, hidden_dim]
        
        # Apply output layer normalization
        x = self.output_norm(x)
        
        # Project to multimodal Gaussian parameters
        mode_params = self.mode_params(x)  # [batch_size, num_modes * (2*output_dim + 1)]
        
        # Reshape to separate the modes and their parameters
        mode_params = mode_params.view(batch_size, self.num_modes, 2 * self.output_dim + 1)
        
        # Extract means, log variances, and weights
        means = mode_params[:, :, :self.output_dim]  # [batch_size, num_modes, output_dim]
        log_vars = mode_params[:, :, self.output_dim:2*self.output_dim]  # [batch_size, num_modes, output_dim]
        weights_logits = mode_params[:, :, -1]  # [batch_size, num_modes]
        
        # Apply softmax to get normalized weights
        weights = torch.softmax(weights_logits, dim=1)  # [batch_size, num_modes]
        
        if dict_output:
            return {
                'means': means,
                'log_vars': log_vars,
                'weights': weights
            }
        else:
            mode_idx = torch.multinomial(weights, 1).squeeze(1)  # [batch_size]
            batch_indices = torch.arange(batch_size, device=x.device)
            selected_means = means[batch_indices, mode_idx]  # [batch_size, output_dim]
            selected_vars = torch.exp(log_vars[batch_indices, mode_idx])  # [batch_size, output_dim]
            
            epsilon = torch.randn_like(selected_means)  # Standard normal noise
            samples = selected_means + torch.sqrt(selected_vars) * epsilon  # [batch_size, output_dim]
            return samples
    
    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        
        # get the mode with the highest weight for each sample
        best_mode_idx = torch.argmax(output['weights'], dim=1)  # [batch_size]
        
        # extract the means of the best modes
        batch_indices = torch.arange(x.shape[0], device=x.device)
        best_means = output['means'][batch_indices, best_mode_idx]  # [batch_size, output_dim]
        
        # for classification tasks, get the class with highest probability
        if best_means.shape[1] > 1:  # if output_dim > 1, treat as classification
            _, predicted_class = torch.max(best_means, dim=1)
            return predicted_class
        else:  # for regression, return the mean value
            return best_means.squeeze(-1)
    
    def loss_function(self, x, target, is_sequential=True):
        """
        compute negative log-likelihood loss for multimodal gaussian distribution
        
        args:
            x: input tensor
            target: target tensor of shape [batch_size, output_dim]
            is_sequential: whether input is sequential
            
        returns:
            negative log-likelihood loss
        """
        output = self.forward(x, is_sequential, dict_output=True)
        means = output['means']  # [batch_size, num_modes, output_dim]
        log_vars = output['log_vars']  # [batch_size, num_modes, output_dim]
        weights = output['weights']  # [batch_size, num_modes]
        
        batch_size = x.shape[0]
        
        # expand target to compare with each mode
        target = target.unsqueeze(1).expand(-1, self.num_modes, -1)  # [batch_size, num_modes, output_dim]
        
        # compute negative log-likelihood for each mode
        vars = torch.exp(log_vars)
        exponent = -0.5 * torch.sum((target - means)**2 / vars, dim=2)  # [batch_size, num_modes]
        normalizer = -0.5 * torch.sum(log_vars, dim=2)  # [batch_size, num_modes]
        log_probs = exponent + normalizer - 0.5 * self.output_dim * torch.log(torch.tensor(2 * np.pi))
        
        # weight the log probabilities by the mode weights
        weighted_log_probs = torch.log(weights) + log_probs  # [batch_size, num_modes]
        
        # use log-sum-exp trick for numerical stability
        max_log_probs = torch.max(weighted_log_probs, dim=1, keepdim=True)[0]
        log_sum = max_log_probs + torch.log(torch.sum(
            torch.exp(weighted_log_probs - max_log_probs), dim=1, keepdim=True))
        
        # negative log-likelihood
        nll = -torch.mean(log_sum)
        
        return nll


class MultimodalGaussianNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_modes=5):
        super(MultimodalGaussianNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        
        # for multimodal gaussian output
        self.num_modes = num_modes
        self.output_dim = output_dim
        
        # each mode has: mean (output_dim), log_variance (output_dim), and weight (1)
        # total parameters per mode: 2*output_dim + 1
        self.mode_params = nn.Linear(hidden_dim, num_modes * (2 * output_dim + 1))
        
    def forward(self, x, dict_output=False):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        
        # Project to multimodal Gaussian parameters
        mode_params = self.mode_params(x)  # [batch_size, num_modes * (2*output_dim + 1)]
        
        batch_size = x.shape[0]
        
        # Reshape to separate the modes and their parameters
        mode_params = mode_params.view(batch_size, self.num_modes, 2 * self.output_dim + 1)
        
        # Extract means, log variances, and weights
        means = mode_params[:, :, :self.output_dim]  # [batch_size, num_modes, output_dim]
        log_vars = mode_params[:, :, self.output_dim:2*self.output_dim]  # [batch_size, num_modes, output_dim]
        weights_logits = mode_params[:, :, -1]  # [batch_size, num_modes]
        
        # Apply softmax to get normalized weights
        weights = torch.softmax(weights_logits, dim=1)  # [batch_size, num_modes]
        
        if dict_output:
            return {
                'means': means,
                'log_vars': log_vars,
                'weights': weights
            }
        else:
            mode_idx = torch.multinomial(weights, 1).squeeze(1)  # [batch_size]
            batch_indices = torch.arange(x.shape[0], device=x.device)
            selected_means = means[batch_indices, mode_idx]  # [batch_size, output_dim]
            selected_vars = torch.exp(log_vars[batch_indices, mode_idx])  # [batch_size, output_dim]
            
            epsilon = torch.randn_like(selected_means)  # Standard normal noise
            samples = selected_means + torch.sqrt(selected_vars) * epsilon  # [batch_size, output_dim]
            return samples
    
    def predict_as_discrete(self, x):
        output = self.forward(x, dict_output=True)
        
        # Get the mode with the highest weight for each sample
        best_mode_idx = torch.argmax(output['weights'], dim=1)  # [batch_size]
        
        # Extract the means of the best modes
        batch_indices = torch.arange(x.shape[0], device=x.device)
        best_means = output['means'][batch_indices, best_mode_idx]  # [batch_size, output_dim]
        
        # For classification tasks, get the class with highest probability
        if best_means.shape[1] > 1:  # If output_dim > 1, treat as classification
            _, predicted_class = torch.max(best_means, dim=1)
            return predicted_class
        else:  # For regression, return the mean value
            return best_means.squeeze(-1)
    
    def loss_function(self, x, target):
        """
        Compute negative log-likelihood loss for multimodal Gaussian distribution
        
        Args:
            x: Input tensor
            target: Target tensor of shape [batch_size, output_dim]
            
        Returns:
            Negative log-likelihood loss
        """
        output = self.forward(x, dict_output=True)
        means = output['means']  # [batch_size, num_modes, output_dim]
        log_vars = output['log_vars']  # [batch_size, num_modes, output_dim]
        weights = output['weights']  # [batch_size, num_modes]
        
        batch_size = x.shape[0]
        
        # Expand target to compare with each mode
        target = target.unsqueeze(1).expand(-1, self.num_modes, -1)  # [batch_size, num_modes, output_dim]
        
        # Compute negative log-likelihood for each mode
        vars = torch.exp(log_vars)
        exponent = -0.5 * torch.sum((target - means)**2 / vars, dim=2)  # [batch_size, num_modes]
        normalizer = -0.5 * torch.sum(log_vars, dim=2)  # [batch_size, num_modes]
        log_probs = exponent + normalizer - 0.5 * self.output_dim * torch.log(torch.tensor(2 * np.pi))
        
        # Weight the log probabilities by the mode weights
        weighted_log_probs = torch.log(weights) + log_probs  # [batch_size, num_modes]
        
        # Use log-sum-exp trick for numerical stability
        max_log_probs = torch.max(weighted_log_probs, dim=1, keepdim=True)[0]
        log_sum = max_log_probs + torch.log(torch.sum(
            torch.exp(weighted_log_probs - max_log_probs), dim=1, keepdim=True))
        
        # Negative log-likelihood
        nll = -torch.mean(log_sum)
        
        return nll


class MultimodalGaussianSequentialNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_modes=5):
        super(MultimodalGaussianSequentialNet, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_modes = num_modes
        self.output_dim = output_dim
        self.max_seq_len = 5  # Maximum sequence length to handle
        
        # Feedforward layers for processing sequential input
        self.fc1 = nn.Linear(input_dim * self.max_seq_len, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        
        # For multimodal Gaussian output
        # Each mode has: mean (output_dim), log_variance (output_dim), and weight (1)
        # Total parameters per mode: 2*output_dim + 1
        self.mode_params = nn.Linear(hidden_dim, num_modes * (2 * output_dim + 1))
        
    def forward(self, x, is_sequential=True, dict_output=False):
        # Handle sequential input
        if is_sequential and len(x.shape) > 2:
            # For sequential data, flatten the sequence dimension
            batch_size, seq_len, feat_dim = x.shape
            
            # Pad or truncate sequence to max_seq_len
            if seq_len < self.max_seq_len:
                # Pad with zeros
                padding = torch.zeros((batch_size, self.max_seq_len - seq_len, feat_dim), device=x.device)
                x = torch.cat([x, padding], dim=1)
            elif seq_len > self.max_seq_len:
                # Truncate to max_seq_len (take the most recent observations)
                x = x[:, -self.max_seq_len:, :]
            
            # Flatten the sequence dimension
            x = x.reshape(batch_size, -1)  # Shape: [batch_size, max_seq_len * feat_dim]
        elif not is_sequential and len(x.shape) == 2:
            # Single observation, repeat it to fill the sequence
            batch_size, feat_dim = x.shape
            x = x.unsqueeze(1).repeat(1, self.max_seq_len, 1)
            x = x.reshape(batch_size, -1)  # Shape: [batch_size, max_seq_len * feat_dim]
        
        # Apply feedforward layers
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        
        # Project to multimodal Gaussian parameters
        mode_params = self.mode_params(x)  # [batch_size, num_modes * (2*output_dim + 1)]
        
        batch_size = x.shape[0]
        
        # Reshape to separate the modes and their parameters
        mode_params = mode_params.view(batch_size, self.num_modes, 2 * self.output_dim + 1)
        
        # Extract means, log variances, and weights
        means = mode_params[:, :, :self.output_dim]  # [batch_size, num_modes, output_dim]
        log_vars = mode_params[:, :, self.output_dim:2*self.output_dim]  # [batch_size, num_modes, output_dim]
        weights_logits = mode_params[:, :, -1]  # [batch_size, num_modes]
        
        # Apply softmax to get normalized weights
        weights = torch.softmax(weights_logits, dim=1)  # [batch_size, num_modes]
        
        if dict_output:
            return {
                'means': means,
                'log_vars': log_vars,
                'weights': weights
            }
        else:
            mode_idx = torch.multinomial(weights, 1).squeeze(1)  # [batch_size]
            batch_indices = torch.arange(x.shape[0], device=x.device)
            selected_means = means[batch_indices, mode_idx]  # [batch_size, output_dim]
            selected_vars = torch.exp(log_vars[batch_indices, mode_idx])  # [batch_size, output_dim]
            
            epsilon = torch.randn_like(selected_means)  # Standard normal noise
            samples = selected_means + torch.sqrt(selected_vars) * epsilon  # [batch_size, output_dim]
            return samples
    
    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential, dict_output=True)
        
        # Get the mode with the highest weight for each sample
        best_mode_idx = torch.argmax(output['weights'], dim=1)  # [batch_size]
        
        # Extract the means of the best modes
        batch_indices = torch.arange(x.shape[0], device=x.device)
        best_means = output['means'][batch_indices, best_mode_idx]  # [batch_size, output_dim]
        
        # For classification tasks, get the class with highest probability
        if best_means.shape[1] > 1:  # If output_dim > 1, treat as classification
            _, predicted_class = torch.max(best_means, dim=1)
            return predicted_class
        else:  # For regression, return the mean value
            return best_means.squeeze(-1)
    
    def loss_function(self, x, target, is_sequential=True):
        """
        Compute negative log-likelihood loss for multimodal Gaussian distribution
        
        Args:
            x: Input tensor
            target: Target tensor of shape [batch_size, output_dim]
            is_sequential: Whether input is sequential
            
        Returns:
            Negative log-likelihood loss
        """
        output = self.forward(x, is_sequential, dict_output=True)
        means = output['means']  # [batch_size, num_modes, output_dim]
        log_vars = output['log_vars']  # [batch_size, num_modes, output_dim]
        weights = output['weights']  # [batch_size, num_modes]
        
        batch_size = x.shape[0]
        
        # Expand target to compare with each mode
        target = target.unsqueeze(1).expand(-1, self.num_modes, -1)  # [batch_size, num_modes, output_dim]
        
        # Compute negative log-likelihood for each mode
        vars = torch.exp(log_vars)
        exponent = -0.5 * torch.sum((target - means)**2 / vars, dim=2)  # [batch_size, num_modes]
        normalizer = -0.5 * torch.sum(log_vars, dim=2)  # [batch_size, num_modes]
        log_probs = exponent + normalizer - 0.5 * self.output_dim * torch.log(torch.tensor(2 * np.pi))
        
        # Weight the log probabilities by the mode weights
        weighted_log_probs = torch.log(weights) + log_probs  # [batch_size, num_modes]
        
        # Use log-sum-exp trick for numerical stability
        max_log_probs = torch.max(weighted_log_probs, dim=1, keepdim=True)[0]
        log_sum = max_log_probs + torch.log(torch.sum(
            torch.exp(weighted_log_probs - max_log_probs), dim=1, keepdim=True))
        
        # Negative log-likelihood
        nll = -torch.mean(log_sum)
        
        return nll


class SimpleSequentialNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, max_seq_len=5):
        super(SimpleSequentialNetCrossEntropy, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
        # Feedforward layers for processing sequential input
        self.fc1 = nn.Linear(input_dim * max_seq_len, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x, is_sequential=True):
        # Handle sequential input
        if is_sequential and len(x.shape) > 2:
            # For sequential data, process the sequence
            batch_size, seq_len, feat_dim = x.shape
            
            # Pad or truncate sequence to max_seq_len
            if seq_len < self.max_seq_len:
                # Pad with zeros
                padding = torch.zeros((batch_size, self.max_seq_len - seq_len, feat_dim), device=x.device)
                x = torch.cat([x, padding], dim=1)
            elif seq_len > self.max_seq_len:
                # Truncate to max_seq_len (take the most recent observations)
                x = x[:, -self.max_seq_len:, :]
            
            # Flatten the sequence dimension
            x = x.reshape(batch_size, -1)  # Shape: [batch_size, max_seq_len * feat_dim]
        elif not is_sequential and len(x.shape) == 2:
            # Single observation, repeat it to fill the sequence
            batch_size, feat_dim = x.shape
            x = x.unsqueeze(1).repeat(1, self.max_seq_len, 1)
            x = x.reshape(batch_size, -1)  # Shape: [batch_size, max_seq_len * feat_dim]
        
        # Apply feedforward layers
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        
        return x
    
    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long()
        return nn.functional.cross_entropy(logits, target)


class MultimodalGaussianLSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=2, num_modes=5, max_seq_len=5):
        super(MultimodalGaussianLSTMNet, self).__init__()
        
        # LSTM for sequence processing
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # For multimodal Gaussian output
        self.num_modes = num_modes
        self.output_dim = output_dim
        
        # Each mode has: mean (output_dim), log_variance (output_dim), and weight (1)
        # Total parameters per mode: 2*output_dim + 1
        self.mode_params = nn.Linear(hidden_dim, num_modes * (2 * output_dim + 1))
    
    def forward(self, x, is_sequential=True, dict_output=False):
        # Handle input shape
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add sequence dimension
            
        batch_size, seq_len, _ = x.shape
        
        # Apply LSTM
        lstm_out, _ = self.lstm(x)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last output
        x = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Apply layer normalization
        x = self.output_norm(x)
        
        # Project to multimodal Gaussian parameters
        mode_params = self.mode_params(x)  # [batch_size, num_modes * (2*output_dim + 1)]
        
        # Reshape to separate the modes and their parameters
        mode_params = mode_params.view(batch_size, self.num_modes, 2 * self.output_dim + 1)
        
        # Extract means, log variances, and weights
        means = mode_params[:, :, :self.output_dim]  # [batch_size, num_modes, output_dim]
        log_vars = mode_params[:, :, self.output_dim:2*self.output_dim]  # [batch_size, num_modes, output_dim]
        weights_logits = mode_params[:, :, -1]  # [batch_size, num_modes]
        
        # Apply softmax to get normalized weights
        weights = torch.softmax(weights_logits, dim=1)  # [batch_size, num_modes]
        
        if dict_output:
            return {
                'means': means,
                'log_vars': log_vars,
                'weights': weights
            }
        else:
            mode_idx = torch.multinomial(weights, 1).squeeze(1)  # [batch_size]
            batch_indices = torch.arange(batch_size, device=x.device)
            selected_means = means[batch_indices, mode_idx]  # [batch_size, output_dim]
            selected_vars = torch.exp(log_vars[batch_indices, mode_idx])  # [batch_size, output_dim]
            
            epsilon = torch.randn_like(selected_means)  # Standard normal noise
            samples = selected_means + torch.sqrt(selected_vars) * epsilon  # [batch_size, output_dim]
            return samples
    
    def predict_as_discrete(self, x, is_sequential=True):
        """
        Make a discrete prediction by selecting the mode with highest weight.
        
        Args:
            x: Input tensor
            is_sequential: Whether input is sequential
            
        Returns:
            Discrete prediction
        """
        output = self.forward(x, is_sequential, dict_output=True)
        weights = output['weights']  # [batch_size, num_modes]
        
        # Select the mode with highest weight
        _, mode_idx = torch.max(weights, dim=1)  # [batch_size]
        
        return mode_idx
    
    def loss_function(self, x, target, is_sequential=True):
        """
        Compute negative log-likelihood loss for multimodal Gaussian.
        
        Args:
            x: Input tensor
            target: Target tensor
            is_sequential: Whether input is sequential
            
        Returns:
            Negative log-likelihood loss
        """
        output = self.forward(x, is_sequential, dict_output=True)
        means = output['means']  # [batch_size, num_modes, output_dim]
        log_vars = output['log_vars']  # [batch_size, num_modes, output_dim]
        weights = output['weights']  # [batch_size, num_modes]
        
        batch_size = x.shape[0]
        
        # Expand target to compare with each mode
        target = target.unsqueeze(1).expand(-1, self.num_modes, -1)  # [batch_size, num_modes, output_dim]
        
        # Compute negative log-likelihood for each mode
        vars = torch.exp(log_vars)
        exponent = -0.5 * torch.sum((target - means)**2 / vars, dim=2)  # [batch_size, num_modes]
        normalizer = -0.5 * torch.sum(log_vars, dim=2)  # [batch_size, num_modes]
        log_probs = exponent + normalizer - 0.5 * self.output_dim * torch.log(torch.tensor(2 * np.pi))
        
        # Weight the log probabilities by the mode weights
        weighted_log_probs = torch.log(weights) + log_probs  # [batch_size, num_modes]
        
        # Use log-sum-exp trick for numerical stability
        max_log_probs = torch.max(weighted_log_probs, dim=1, keepdim=True)[0]
        log_sum = max_log_probs + torch.log(torch.sum(
            torch.exp(weighted_log_probs - max_log_probs), dim=1, keepdim=True))
        
        # Negative log-likelihood
        nll = -torch.mean(log_sum)
        
        return nll


class CrossEntropyLSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=1, max_seq_len=20):
        super(CrossEntropyLSTMNet, self).__init__()
        
        # LSTM for sequence processing
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        
        # Layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # Dropout layer
        self.dropout = nn.Dropout(0.3)
        
        # 4-layer output projection network
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # For handling non-sequential inputs
        self.max_seq_len = max_seq_len

        self.lr = 5e-5
        
    def forward(self, x, is_sequential=True):
        # Store original input for skip connection
        original_input = x
        
        # Apply LSTM
        packed_output, (h_n, c_n) = self.lstm(x)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last output
        x = h_n[-1]  # [batch_size, hidden_dim]
        
        # Apply layer normalization
        x = self.output_norm(x)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Get the last input as skip connection
        if hasattr(original_input, 'data') and hasattr(original_input, 'batch_sizes'):
            # Handle packed sequence - unpack to get last timestep
            from torch.nn.utils.rnn import pad_packed_sequence
            unpacked_output, lengths = pad_packed_sequence(original_input, batch_first=True)
            # Get last timestep for each sequence
            batch_size = unpacked_output.shape[0]
            last_inputs = unpacked_output[torch.arange(batch_size), lengths - 1]
        else:
            # Handle regular tensor - take last timestep
            if len(original_input.shape) == 3:
                last_inputs = original_input[:, -1, :]  # [batch_size, input_dim]
            else:
                last_inputs = original_input[-1, :]  # Single timestep, not batched
        
        # Concatenate LSTM output with last input (skip connection)
        x = torch.cat([x, last_inputs], dim=-1)  # [batch_size, hidden_dim + input_dim]
        
        # Project to output dimension through 4-layer network
        x = self.output_projection(x)  # [batch_size, output_dim]
        
        return x
    
    def predict_as_discrete(self, x, is_sequential=True):
        """
        Make a discrete prediction by selecting the class with highest logit.
        
        Args:
            x: Input tensor
            is_sequential: Whether input is sequential
            
        Returns:
            Discrete prediction
        """
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True):
        """
        Compute cross-entropy loss for classification.
        
        Args:
            x: Input tensor
            target: Target tensor (class indices)
            is_sequential: Whether input is sequential
            
        Returns:
            Cross-entropy loss
        """
        logits = self.forward(x, is_sequential)
        target = target.long()
        return nn.functional.cross_entropy(logits, target)

class MSELSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=1, max_seq_len=20):
        super(MSELSTMNet, self).__init__()
        
        # LSTM for sequence processing
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
        # For handling non-sequential inputs
        self.max_seq_len = max_seq_len

        self.lr = 1e-4
        
    def forward(self, x, is_sequential=True):
        # Handle input shape
        if len(x.shape) == 2 and not is_sequential:
            batch_size, feat_dim = x.shape
            x = x.unsqueeze(1).repeat(1, self.max_seq_len, 1)  # Repeat the same input
        elif len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add sequence dimension
            
        # Apply LSTM
        lstm_out, _ = self.lstm(x)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last output
        x = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Apply layer normalization
        x = self.output_norm(x)
        
        # Project to output dimension
        x = self.output_projection(x)  # [batch_size, output_dim]
        
        return x
    
    def predict_as_discrete(self, x, is_sequential=True):
        """
        Make a discrete prediction by selecting the class with highest value.
        
        Args:
            x: Input tensor
            is_sequential: Whether input is sequential
            
        Returns:
            Discrete prediction
        """
        outputs = self.forward(x, is_sequential)
        _, predicted_class = torch.max(outputs, dim=1)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True):
        """
        Compute MSE loss for regression.
        
        Args:
            x: Input tensor
            target: Target tensor (continuous values)
            is_sequential: Whether input is sequential
            
        Returns:
            MSE loss
        """
        outputs = self.forward(x, is_sequential)
        return nn.functional.mse_loss(outputs, target)


class MSELSTMNetMinLoss(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=1, max_seq_len=20):
        super(MSELSTMNetMinLoss, self).__init__()
        
        # LSTM for sequence processing
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        
        # Layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # Dropout layer
        self.dropout = nn.Dropout(0.3)
        
        # 4-layer output projection network
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # For handling non-sequential inputs
        self.max_seq_len = max_seq_len

        self.lr = 5e-5
        
    def forward(self, x, is_sequential=True):
        # Store original input for skip connection
        original_input = x
        
        # Apply LSTM
        packed_output, (h_n, c_n) = self.lstm(x)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last output
        x = h_n[-1]  # [batch_size, hidden_dim]
        
        # Apply layer normalization
        x = self.output_norm(x)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Get the last input as skip connection
        if hasattr(original_input, 'data') and hasattr(original_input, 'batch_sizes'):
            # Handle packed sequence - unpack to get last timestep
            from torch.nn.utils.rnn import pad_packed_sequence
            unpacked_output, lengths = pad_packed_sequence(original_input, batch_first=True)
            # Get last timestep for each sequence
            batch_size = unpacked_output.shape[0]
            last_inputs = unpacked_output[torch.arange(batch_size), lengths - 1]
        else:
            # Handle regular tensor - take last timestep
            if len(original_input.shape) == 3:
                last_inputs = original_input[:, -1, :]  # [batch_size, input_dim]
            else:
                last_inputs = original_input[-1, :]  # Single timestep, not batched
        
        # Concatenate LSTM output with last input (skip connection)
        x = torch.cat([x, last_inputs], dim=-1)  # [batch_size, hidden_dim + input_dim]
        
        # Project to output dimension through 4-layer network
        x = self.output_projection(x)  # [batch_size, output_dim]
        
        return x
    
    def predict_as_discrete(self, x, is_sequential=True):
        """
        Make a discrete prediction by selecting the class with highest value.
        
        Args:
            x: Input tensor
            is_sequential: Whether input is sequential
            
        Returns:
            Discrete prediction
        """
        outputs = self.forward(x, is_sequential)
        _, predicted_class = torch.max(outputs, dim=1)
        return predicted_class
    
    def loss_function(self, x, target_list, is_sequential=True):
        """
        Compute minimal MSE loss for regression, expecting a list of targets.
        
        Args:
            x: Input tensor
            target_list: List of target tensors (continuous values) or single tensor
            is_sequential: Whether input is sequential
            
        Returns:
            Minimal MSE loss
        """
        outputs = self.forward(x, is_sequential)
        if isinstance(target_list, list):
            target_tensor = torch.stack(target_list)
        else:
            target_tensor = target_list
        
        # Handle case where target_tensor is 2D [batch_size, output_dim]
        if len(target_tensor.shape) == 2:
            # Convert to 3D by adding a dimension: [batch_size, 1, output_dim]
            target_tensor = target_tensor.unsqueeze(1)
        
        batch_size, num_targets, output_dim = target_tensor.shape
        
        # Expand predictions to match target dimensions
        predictions_expanded = outputs.unsqueeze(1).expand(-1, num_targets, -1)  # [batch_size, num_targets, output_dim]
        
        # Compute MSE loss for each target option
        losses = torch.sum((predictions_expanded - target_tensor) ** 2, dim=2)  # [batch_size, num_targets]
        
        # Take minimum loss for each batch item
        min_losses, _ = torch.min(losses, dim=1)  # [batch_size]
        
        # Return mean of minimum losses across batch
        return torch.mean(min_losses)


def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    belief_dict = OrderedDict()
    belief_dict["rob"] = np.random.uniform(low=[0.0, 0.0], high=[8.0, 8.0], size=(5000, 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return NavEnv(x0=env.get_state(), belief_dict=belief_dict, trajectory=None, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)


config = {
    'trial_name': 'sample_grid_belief_lowlr_60mintrue',
    'domain_file': 'minimal_tamp/sample_belief_domain/sample_belief_meta.json',
    'acts_file': 'minimal_tamp/sample_belief_domain/sample_belief_acts.json',
    'problem_file': 'minimal_tamp/sample_belief_domain/sample_belief_prob.json',
    'sim_cls': FloorplanEnvOneroom,
    'pln_ctx_method': get_plan_ctx,
    'custom_plan_logic_cls': SimpleNavCustomPlanLogic,
    'custom_rollout_logic_cls': SimpleNavCustomRolloutLogicOneRoom,
    'model_dict': {
        'hl': CrossEntropyLSTMNet(10, 2),
        'hl_param_navigate_to_vantage_and_observe': MSELSTMNetMinLoss(10, 2),
        'hl_param_navigate_to_target': MSELSTMNetMinLoss(10, 2),
        'navigate_to_vantage_and_observe': SimpleNetMSE(12, 2),
        'navigate_to_target': SimpleNetMSE(12, 2)
    },
    # Experiment control parameters
    'num_plan_servers': 8,
    'num_rollout_servers': 8,
    'time_before_train': 20 * 60,      # seconds
    'time_before_rollout': 40 * 60,    # seconds
    'total_run_time': 60 * 60,         # seconds
    'recur_hl': True,
    'use_cuda_if_avail': True,        # Whether to use CUDA if available
    # Training parameters
    'batch_size': 32,                 # Batch size for training
    'learning_rate': 0.00001, 
    'separate_hl_param': True
}

def get_config():
    return config