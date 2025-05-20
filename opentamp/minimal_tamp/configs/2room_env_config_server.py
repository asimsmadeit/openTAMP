from opentamp.envs.floorplan_env_threeroom import FloorplanEnvThreeroom
from opentamp.minimal_tamp.env import NavEnvTworoom
from opentamp.minimal_tamp.custom_plan_logic import SimpleNavCustomPlanLogicTwoRoom
from opentamp.minimal_tamp.custom_rollout_logic import SimpleNavCustomRolloutLogic
import torch.nn as nn
import torch
import math
import numpy as np

MAX_SEQ_LEN = 20

class SimpleNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(SimpleNetCrossEntropy, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        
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
    def __init__(self, input_dim, output_dim, hidden_dim=128, lr=1e-4):
        super(SimpleNetMSE, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.lr = lr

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

class SimpleTransformerNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_heads=4, num_layers=2, max_seq_len=5):
        super(SimpleTransformerNetCrossEntropy, self).__init__()
        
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
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
            norm_first=True  # Apply normalization before each sub-layer
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Create causal mask
        self.register_buffer("causal_mask", self._create_causal_mask(max_seq_len))
        
        # Output layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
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
        
    def forward(self, x, is_sequential=True):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        # x shape: [batch_size, seq_len, input_dim]
        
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
        
        # Take the last token's representation for classification
        x = x[:, -1, :]  # [batch_size, hidden_dim]
        
        # Apply output layer normalization
        x = self.output_norm(x)
        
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
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_heads=4, num_layers=4, max_seq_len=5):
        super(SimpleTransformerNetMSE, self).__init__()
        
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
            dropout=0.1,
            batch_first=True,
            norm_first=True  # Apply normalization before each sub-layer
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Create causal mask
        self.register_buffer("causal_mask", self._create_causal_mask(max_seq_len))
        
        # Output layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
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
        
    def forward(self, x, is_sequential=True):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        # x shape: [batch_size, seq_len, input_dim]
        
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
        
        # Take the last token's representation for classification
        x = x[:, -1, :]  # [batch_size, hidden_dim]
        
        # Apply output layer normalization
        x = self.output_norm(x)
        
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
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_heads=4, num_layers=2, num_modes=5, max_seq_len=5):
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
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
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
        output = self.forward(x, is_sequential, dict_output=True)
        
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
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_modes=2, lr=1e-5):
        super(MultimodalGaussianSequentialNet, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_modes = num_modes
        self.output_dim = output_dim
        self.max_seq_len = MAX_SEQ_LEN  # Maximum sequence length to handle
        self.lr = lr
        # Feedforward layers for processing sequential input
        self.fc1 = nn.Linear(input_dim * self.max_seq_len, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        
        # For multimodal Gaussian output
        # Each mode has: mean (output_dim), log_variance (output_dim), and weight (1)
        # Total parameters per mode: 2*output_dim + 1
        self.mode_params = nn.Linear(hidden_dim, num_modes * (2 * output_dim + 1))
        
    def forward(self, x, is_sequential=True, dict_output=False):
        # handle sequential input
        if is_sequential and len(x.shape) > 2:
            # for sequential data, flatten the sequence dimension
            batch_size, seq_len, feat_dim = x.shape
            
            # pad or truncate sequence to max_seq_len
            if seq_len < self.max_seq_len:
                # pad with zeros
                padding = torch.zeros((batch_size, self.max_seq_len - seq_len, feat_dim), device=x.device)
                x = torch.cat([x, padding], dim=1)
            elif seq_len > self.max_seq_len:
                # truncate to max_seq_len (take the most recent observations)
                x = x[:, -self.max_seq_len:, :]
            
            # flatten the sequence dimension
            x = x.reshape(batch_size, -1)  # shape: [batch_size, max_seq_len * feat_dim]
        elif not is_sequential and len(x.shape) == 2:
            # single observation, repeat it to fill the sequence
            batch_size, feat_dim = x.shape
            x = x.unsqueeze(1).repeat(1, self.max_seq_len, 1)
            x = x.reshape(batch_size, -1)  # shape: [batch_size, max_seq_len * feat_dim]
        
        # apply feedforward layers
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        
        # project to multimodal gaussian parameters
        mode_params = self.mode_params(x)  # [batch_size, num_modes * (2*output_dim + 1)]
        
        batch_size = x.shape[0]
        
        # reshape to separate the modes and their parameters
        mode_params = mode_params.view(batch_size, self.num_modes, 2 * self.output_dim + 1)
        
        # extract means, log variances, and weights
        means = mode_params[:, :, :self.output_dim]  # [batch_size, num_modes, output_dim]
        log_vars = mode_params[:, :, self.output_dim:2*self.output_dim]  # [batch_size, num_modes, output_dim]
        weights_logits = mode_params[:, :, -1]  # [batch_size, num_modes]
        
        # apply softmax to get normalized weights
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
            
            epsilon = torch.randn_like(selected_means)  # standard normal noise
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
    def __init__(self, input_dim, output_dim, hidden_dim=128, max_seq_len=MAX_SEQ_LEN, lr=1e-5):
        super(SimpleSequentialNetCrossEntropy, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.lr = lr
        
        # 4-layer feedforward network with 128 hidden units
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
        
        # Apply 4 feedforward layers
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


class SimpleSequentialNetMSE(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, max_seq_len=MAX_SEQ_LEN, lr=1e-4):
        super(SimpleSequentialNetMSE, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.lr = lr
        
        # 4-layer feedforward network with 128 hidden units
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
        
        # Apply 4 feedforward layers
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        
        return x
    
    def predict_as_continuous(self, x, is_sequential=True):
        return self.forward(x, is_sequential)
    
    def loss_function(self, x, target, is_sequential=True):
        predictions = self.forward(x, is_sequential)
        return nn.functional.mse_loss(predictions, target)

class CrossEntropyLSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_layers=1, max_seq_len=5, lr=1e-4):
        super(CrossEntropyLSTMNet, self).__init__()
        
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
        
        # Output layer for classification
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.lr = lr

    def forward(self, x, is_sequential=True):
        # Handle input shape
        if not is_sequential or len(x.shape) == 2:
            # Single observation, add sequence dimension
            x = x.unsqueeze(1)  # [batch_size, 1, feat_dim]
            
        batch_size, seq_len, _ = x.shape
        
        # Pad or truncate sequence to max_seq_len if needed
        if seq_len < self.max_seq_len:
            # Pad with zeros
            padding = torch.zeros((batch_size, self.max_seq_len - seq_len, self.input_dim), device=x.device)
            x = torch.cat([x, padding], dim=1)
        elif seq_len > self.max_seq_len:
            # Truncate to max_seq_len (take the most recent observations)
            x = x[:, -self.max_seq_len:, :]
        
        # Apply LSTM
        lstm_out, _ = self.lstm(x)  # [batch_size, seq_len, hidden_dim]
        
        # Take the last output
        x = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Apply layer normalization
        x = self.output_norm(x)
        
        # Project to output classes
        logits = self.output_layer(x)  # [batch_size, output_dim]
        
        return logits
    
    def predict_as_discrete(self, x, is_sequential=True):
        """
        Make a discrete prediction by selecting the class with highest probability.
        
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


class MultimodalGaussianLSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_layers=1, num_modes=5, max_seq_len=5, lr=1e-4):
        super(MultimodalGaussianLSTMNet, self).__init__()
        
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
        
        # For multimodal Gaussian output
        self.num_modes = num_modes
        self.output_dim = output_dim
        self.lr = lr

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
        
        # Clamp log_vars to prevent extremely small variances
        log_vars = torch.clamp(log_vars, min=-20.0, max=20.0)
        
        # Compute negative log-likelihood for each mode
        vars = torch.exp(log_vars)
        # Add small epsilon to variance for numerical stability
        vars = vars + 1e-8
        
        # Compute squared mahalanobis distance (target - mean)^2 / var
        squared_mahalanobis = (target - means)**2 / vars
        # Clip extremely large values to prevent overflow
        squared_mahalanobis = torch.clamp(squared_mahalanobis, max=50.0)
        exponent = -0.5 * torch.sum(squared_mahalanobis, dim=2)  # [batch_size, num_modes]
        
        normalizer = -0.5 * torch.sum(log_vars, dim=2)  # [batch_size, num_modes]
        log_probs = exponent + normalizer - 0.5 * self.output_dim * torch.log(torch.tensor(2 * np.pi, device=x.device))
        
        # Add small epsilon to weights to avoid log(0)
        weights = weights + 1e-10
        weights = weights / weights.sum(dim=1, keepdim=True)  # Renormalize
        
        # Weight the log probabilities by the mode weights
        weighted_log_probs = torch.log(weights) + log_probs  # [batch_size, num_modes]
        
        # Use log-sum-exp trick for numerical stability
        max_log_probs = torch.max(weighted_log_probs, dim=1, keepdim=True)[0]
        log_sum = max_log_probs + torch.log(torch.sum(
            torch.exp(torch.clamp(weighted_log_probs - max_log_probs, min=-50.0)), 
            dim=1, keepdim=True))
        
        # Check for NaN values and replace with a large but finite loss
        if torch.isnan(log_sum).any():
            print("Warning: NaN detected in loss calculation")
            log_sum = torch.where(torch.isnan(log_sum), torch.tensor(-100.0, device=x.device), log_sum)
        
        # Negative log-likelihood
        nll = -torch.mean(log_sum)
        
        return nll


config = {
    'trial_name': '2room_env_trial_inroomobs_20seq_2mode_longrun_240',
    'domain_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_meta.json',
    'acts_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_acts.json',
    'problem_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_prob.json',
    'sim_cls': FloorplanEnvThreeroom,
    'pln_ctx_cls': NavEnvTworoom,
    'custom_plan_logic_cls': SimpleNavCustomPlanLogicTwoRoom,
    'custom_rollout_logic_cls': SimpleNavCustomRolloutLogic,
    'model_dict': {
        'hl': SimpleSequentialNetCrossEntropy(6, 4),
        'hl_param_navigate_to_vantage_and_observe': MultimodalGaussianSequentialNet(6, 2),
        'hl_param_navigate_to_target': MultimodalGaussianSequentialNet(6, 2),
        'hl_param_navigate_to_other_room': MultimodalGaussianSequentialNet(6, 2),
        'navigate_to_vantage_and_observe': SimpleNetMSE(8, 2),
        'navigate_to_target': SimpleNetMSE(8, 2),
        'navigate_to_other_room': SimpleNetMSE(8, 2),
    },
    # Experiment control parameters
    'num_plan_servers': 8,
    'num_rollout_servers': 8,
    'time_before_train': 120 * 60,      # seconds
    'time_before_rollout': 210 * 60,    # seconds
    'total_run_time': 240 * 60,         # seconds
    'recur_hl': True,
    'use_cuda_if_avail': True,
    # Training parameters
    'batch_size': 64,                 # Batch size for training
    'learning_rate': 1e-4,            # Learning rate for all models -- deprecated, uses self.lr for models instead
    'separate_hl_param': True
}

def get_config():
    return config
