import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence
import math
import numpy as np
from opentamp.minimal_tamp.custom_rollout_logic import HL_PARAM_CHANGE_THRESH

# Helper: infer effective sequence lengths for time-normalized losses
def _infer_sequence_lengths(x: torch.Tensor) -> torch.Tensor:
    try:
        # PackedSequence case
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            _, lengths = pad_packed_sequence(x, batch_first=True)
            return lengths
        # Batched sequences [B, T, D]
        if hasattr(x, 'shape') and len(x.shape) == 3:
            b, t = x.shape[0], x.shape[1]
            device = x.device if isinstance(x, torch.Tensor) else None
            return torch.full((b,), int(t), dtype=torch.long, device=device)
        # Single example or non-sequential input
        device = x.device if isinstance(x, torch.Tensor) else None
        return torch.ones((1,), dtype=torch.long, device=device)
    except Exception:
        # Fallback: treat as length 1
        return torch.ones((1,), dtype=torch.long)

class CrossEntropyLSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=1, max_seq_len=20):
        super(CrossEntropyLSTMNet, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.max_seq_len = max_seq_len
        self.lr = 5e-5
        self.use_class_weights = False
        self.class_weights = None  # torch.Tensor of shape [output_dim]
    def forward(self, x, is_sequential=True):
        original_input = x
        packed_output, (h_n, c_n) = self.lstm(x)
        x = h_n[-1]
        x = self.output_norm(x)
        x = self.dropout(x)
        if hasattr(original_input, 'data') and hasattr(original_input, 'batch_sizes'):
            unpacked_output, lengths = pad_packed_sequence(original_input, batch_first=True)
            batch_size = unpacked_output.shape[0]
            last_inputs = unpacked_output[torch.arange(batch_size), lengths - 1]
        else:
            if len(original_input.shape) == 3:
                last_inputs = original_input[:, -1, :]
            else:
                last_inputs = original_input[-1, :]
        x = torch.cat([x, last_inputs], dim=-1)
        x = self.output_projection(x)
        return x
    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long().reshape(-1)
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        losses = F.cross_entropy(logits, target, weight=weight, reduction='none')
        lengths = _infer_sequence_lengths(x).to(logits.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=logits.device)
        normalized = losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()

class MSELSTMNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=1, max_seq_len=20):
        super(MSELSTMNet, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.max_seq_len = max_seq_len
        self.lr = 1e-4
    def forward(self, x, is_sequential=True):
        if len(x.shape) == 2 and not is_sequential:
            batch_size, feat_dim = x.shape
            x = x.unsqueeze(1).repeat(1, self.max_seq_len, 1)
        elif len(x.shape) == 2:
            x = x.unsqueeze(1)
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]
        x = self.output_norm(x)
        x = self.output_projection(x)
        return x
    def predict_as_discrete(self, x, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        _, predicted_class = torch.max(outputs, dim=1)
        return predicted_class
    def loss_function(self, x, target, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        losses = F.mse_loss(outputs, target, reduction='none')
        losses = losses.view(losses.shape[0], -1).mean(dim=1)
        lengths = _infer_sequence_lengths(x).to(outputs.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=outputs.device)
        normalized = losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()

class MSELSTMNetMinLoss(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=1, max_seq_len=20):
        super(MSELSTMNetMinLoss, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.max_seq_len = max_seq_len
        self.lr = 5e-5
    def forward(self, x, is_sequential=True):
        original_input = x
        packed_output, (h_n, c_n) = self.lstm(x)
        x = h_n[-1]
        x = self.output_norm(x)
        x = self.dropout(x)
        if hasattr(original_input, 'data') and hasattr(original_input, 'batch_sizes'):
            unpacked_output, lengths = pad_packed_sequence(original_input, batch_first=True)
            batch_size = unpacked_output.shape[0]
            last_inputs = unpacked_output[torch.arange(batch_size), lengths - 1]
        else:
            if len(original_input.shape) == 3:
                last_inputs = original_input[:, -1, :]
            else:
                last_inputs = original_input[-1, :]
        x = torch.cat([x, last_inputs], dim=-1)
        x = self.output_projection(x)
        return x
    def predict_as_discrete(self, x, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        _, predicted_class = torch.max(outputs, dim=1)
        return predicted_class
    def loss_function(self, x, target_list, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        if isinstance(target_list, list):
            target_tensor = torch.stack(target_list)
        else:
            target_tensor = target_list
        if len(target_tensor.shape) == 2:
            target_tensor = target_tensor.unsqueeze(1)
        batch_size, num_targets, output_dim = target_tensor.shape
        predictions_expanded = outputs.unsqueeze(1).expand(-1, num_targets, -1)
        losses = torch.sum((predictions_expanded - target_tensor) ** 2, dim=2)
        min_losses, _ = torch.min(losses, dim=1)
        lengths = _infer_sequence_lengths(x).to(outputs.device).float()
        if lengths.numel() != min_losses.shape[0]:
            lengths = torch.ones_like(min_losses, dtype=torch.float32, device=outputs.device)
        normalized = min_losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()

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

class SimpleNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(SimpleNetCrossEntropy, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.lr = 1e-4
        self.use_class_weights = False
        self.class_weights = None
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
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        return nn.functional.cross_entropy(logits, target, weight=weight)

class SimpleNetMSEMinLoss(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(SimpleNetMSEMinLoss, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.lr = 1e-3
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
        predictions = self.forward(x)
        if isinstance(target_list, list):
            target_tensor = torch.stack(target_list)
        else:
            target_tensor = target_list
        if len(target_tensor.shape) == 2:
            target_tensor = target_tensor.unsqueeze(1)
        batch_size, num_targets, output_dim = target_tensor.shape
        predictions_expanded = predictions.unsqueeze(1).expand(-1, num_targets, -1)
        losses = torch.sum((predictions_expanded - target_tensor) ** 2, dim=2)
        min_losses, _ = torch.min(losses, dim=1)
        return torch.mean(min_losses) 

class SimpleTransformerNetCrossEntropy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_heads=4, num_layers=1):
        super(SimpleTransformerNetCrossEntropy, self).__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.use_class_weights = False
        self.class_weights = None
    def forward(self, x, is_sequential=True):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.input_projection(x)
        x = self.transformer_encoder(x)
        x = x[:, -1, :]
        x = self.output_projection(x)
        return x
    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long()
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        return nn.functional.cross_entropy(logits, target, weight=weight)

class SimpleTransformerNetMSE(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64, num_heads=4, num_layers=1):
        super(SimpleTransformerNetMSE, self).__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
    def forward(self, x, is_sequential=True):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.input_projection(x)
        x = self.transformer_encoder(x)
        x = x[:, -1, :]
        x = self.output_projection(x)
        return x
    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=1)
        return predicted_class
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        return nn.functional.mse_loss(logits, target)

# Multimodal Gaussian Transformer Net
class MultimodalGaussianTransformerNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_heads=4, num_layers=4, num_modes=5, max_seq_len=100):
        super(MultimodalGaussianTransformerNet, self).__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.register_buffer("positional_encoding", self._create_positional_encoding(max_seq_len, hidden_dim))
        self.input_norm = nn.LayerNorm(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.2,
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.register_buffer("causal_mask", self._create_causal_mask(max_seq_len))
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.num_modes = num_modes
        self.output_dim = output_dim
        self.mode_params = nn.Linear(hidden_dim, num_modes * (2 * output_dim + 1))
    def _create_positional_encoding(self, max_seq_len, d_model):
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_encoding = torch.zeros(max_seq_len, d_model)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)
    def _create_causal_mask(self, max_seq_len):
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        return mask
    def forward(self, x, is_sequential=True, dict_output=False):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        batch_size, seq_len, _ = x.shape
        x = self.input_projection(x)
        x = x + self.positional_encoding[:, :seq_len, :]
        x = self.input_norm(x)
        mask = self.causal_mask[:seq_len, :seq_len]
        x = self.transformer_encoder(x, mask=mask, is_causal=True)
        x = x[:, -1, :]
        x = self.output_norm(x)
        mode_params = self.mode_params(x)
        mode_params = mode_params.view(batch_size, self.num_modes, 2 * self.output_dim + 1)
        means = mode_params[:, :, :self.output_dim]
        log_vars = mode_params[:, :, self.output_dim:2*self.output_dim]
        weights_logits = mode_params[:, :, -1]
        weights = torch.softmax(weights_logits, dim=1)
        if dict_output:
            return {'means': means, 'log_vars': log_vars, 'weights': weights}
        else:
            mode_idx = torch.multinomial(weights, 1).squeeze(1)
            batch_indices = torch.arange(batch_size, device=x.device)
            selected_means = means[batch_indices, mode_idx]
            selected_vars = torch.exp(log_vars[batch_indices, mode_idx])
            epsilon = torch.randn_like(selected_means)
            samples = selected_means + torch.sqrt(selected_vars) * epsilon
            return samples
    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential, dict_output=True)
        best_mode_idx = torch.argmax(output['weights'], dim=1)
        batch_indices = torch.arange(x.shape[0], device=x.device)
        best_means = output['means'][batch_indices, best_mode_idx]
        if best_means.shape[1] > 1:
            _, predicted_class = torch.max(best_means, dim=1)
            return predicted_class
        else:
            return best_means.squeeze(-1)
    def loss_function(self, x, target, is_sequential=True):
        output = self.forward(x, is_sequential, dict_output=True)
        means = output['means']
        log_vars = output['log_vars']
        weights = output['weights']
        batch_size = x.shape[0]
        target = target.unsqueeze(1).expand(-1, self.num_modes, -1)
        vars = torch.exp(log_vars)
        exponent = -0.5 * torch.sum((target - means)**2 / vars, dim=2)
        normalizer = -0.5 * torch.sum(log_vars, dim=2)
        log_probs = exponent + normalizer - 0.5 * self.output_dim * torch.log(torch.tensor(2 * np.pi))
        weighted_log_probs = torch.log(weights) + log_probs
        max_log_probs = torch.max(weighted_log_probs, dim=1, keepdim=True)[0]
        log_sum = max_log_probs + torch.log(torch.sum(
            torch.exp(weighted_log_probs - max_log_probs), dim=1, keepdim=True))
        nll = -torch.mean(log_sum)
        return nll

class ImageVecLSTMNetCrossEntropy(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, lstm_hidden_dim=128, num_layers=1, max_seq_len=20):
        super().__init__()
        self.img_shape = img_shape  # (C, H, W)
        self.vec_dim = vec_dim
        # Simpler CNN with 3 layers
        self.cnn_conv = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Dropout(p=0.3)
        )
        with torch.no_grad():
            test_output = self.cnn_conv(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2]))
            linear_dim = test_output.shape[1]
        self.cnn_linear = nn.Sequential(
            nn.Linear(linear_dim, cnn_latent_dim),
            nn.ReLU(),
        )
        self.lstm_input_dim = cnn_latent_dim + vec_dim
        self.lstm = nn.LSTM(self.lstm_input_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        self.lstm_input_norm = nn.LayerNorm(self.lstm_input_dim)
        self.output_norm = nn.LayerNorm(lstm_hidden_dim + cnn_latent_dim + vec_dim)
        # Apply dropout to LSTM input for regularization
        self.output_projection = nn.Linear(lstm_hidden_dim + cnn_latent_dim + vec_dim, output_dim)
        self.lr = 1e-3
        self.use_class_weights = False
        self.class_weights = None
        
        # Apply optimal weight initialization
        self.apply(self.init_weights)

    def init_weights(self, module):
        """Initialize weights with optimal schemes including forget gate bias trick"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_hh' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        # x: [batch, seq, img_dim + vec_dim] or [seq, img_dim + vec_dim] or packed
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        
        # Handle non-batched input (add batch dimension)
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)  # [1, seq, img_dim + vec_dim]
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
            
        batch, seq, total_dim = x_unpacked.shape
        img_dim = np.prod(self.img_shape)
        img_flat = x_unpacked[..., :img_dim]  # [batch, seq, img_dim]
        vec = x_unpacked[..., -self.vec_dim:]       # [batch, seq, vec_dim]
        
        # CNN on images
        imgs = img_flat.reshape(-1, *self.img_shape)  # [batch*seq, C, H, W]
        img_feats = self.cnn_conv(imgs)  # [batch*seq, 128, H', W']

        # Apply layer normalization
        img_latents = self.cnn_linear(img_feats)  # [batch*seq, cnn_latent_dim]
        img_latents = img_latents.view(batch, seq, -1)
        
        # Concat with vector features
        lstm_input = torch.cat([img_latents, vec], dim=-1) # [batch, seq, lstm_input_dim]
        lstm_input = self.lstm_input_norm(lstm_input)
        
        if packed:
            # Repack
            lstm_input_packed = pack_padded_sequence(lstm_input, lengths, batch_first=True, enforce_sorted=False)
            lstm_out, (h_n, c_n) = self.lstm(lstm_input_packed)
            x_out = h_n[-1]
        else:
            lstm_out, (h_n, c_n) = self.lstm(lstm_input)
            x_out = h_n[-1]
        
        
        # Skip connection: add last valid image latents and vector input
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        last_img_latents = img_latents[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_vec = vec[batch_indices, last_valid_indices, :]  # [batch, vec_dim]
        x_out_with_skip = torch.cat([x_out, last_img_latents, last_vec], dim=-1)
        x_out_with_skip = self.output_norm(x_out_with_skip)
        logits = self.output_projection(x_out_with_skip)
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            logits = logits.squeeze(0)
            
        return logits

    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=-1)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long()
        target = target.reshape(-1)
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        losses = F.cross_entropy(logits, target, weight=weight, reduction='none')
        lengths = _infer_sequence_lengths(x).to(logits.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=logits.device)
        normalized = losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()

class ImagePairVecFusionTransformerNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, num_heads=4, num_layers=2, max_seq_len=150, dropout=0.1):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.d_model = cnn_latent_dim
        self.max_seq_len = max_seq_len

        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8,8)),
            nn.Flatten(),
        )

        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8,8)),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn_conv1(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear1 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim),
            nn.SiLU(),
        )
        self.cnn_linear2 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim),
            nn.SiLU(),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(cnn_latent_dim * 2 + vec_dim, cnn_latent_dim),
            nn.SiLU(),
        )

        self.register_buffer("positional_encoding", self._create_positional_encoding(max_seq_len, self.d_model))
        self.input_norm = nn.LayerNorm(self.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_head = nn.Sequential(
            nn.Linear(self.d_model + cnn_latent_dim, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def _create_positional_encoding(self, max_seq_len, d_model):
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_encoding = torch.zeros(max_seq_len, d_model)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])

        batch, seq, _ = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        img_feats1 = self.cnn_conv1(imgs1)
        img_feats2 = self.cnn_conv2(imgs2)
        img_latents1 = self.cnn_linear1(img_feats1).view(batch, seq, -1)
        img_latents2 = self.cnn_linear2(img_feats2).view(batch, seq, -1)

        fusion_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)

        key_padding_mask = torch.zeros(batch, seq, dtype=torch.bool, device=x_unpacked.device)
        for i in range(batch):
            valid = int(lengths[i].item())
            if valid < seq:
                key_padding_mask[i, valid:] = True

        pe = self.positional_encoding[:, :seq, :].to(fused_features.device)
        tf_in = self.input_norm(fused_features + pe)
        enc_out = self.transformer(tf_in, src_key_padding_mask=key_padding_mask)

        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        enc_last = enc_out[batch_indices, last_valid_indices, :]
        last_fused = fused_features[batch_indices, last_valid_indices, :]
        x_out_with_skip = torch.cat([enc_last, last_fused], dim=-1)
        output = self.output_head(x_out_with_skip)
        if added_batch_dim:
            output = output.squeeze(0)
        return output

    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target, is_sequential=True):
        output = self.forward(x, is_sequential)
        return nn.functional.mse_loss(output, target)

class ImagePairVecFusionTransformerNetCrossEntropy(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, num_heads=4, num_layers=2, max_seq_len=150, dropout=0.1):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.d_model = cnn_latent_dim
        self.max_seq_len = max_seq_len

        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8,8)),
            nn.Flatten(),
        )

        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8,8)),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn_conv1(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear1 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim),
            nn.SiLU(),
        )
        self.cnn_linear2 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim),
            nn.SiLU(),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(cnn_latent_dim * 2 + vec_dim, cnn_latent_dim),
            nn.SiLU(),
        )

        self.register_buffer("positional_encoding", self._create_positional_encoding(max_seq_len, self.d_model))
        self.input_norm = nn.LayerNorm(self.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_head = nn.Sequential(
            nn.Linear(self.d_model + cnn_latent_dim, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, output_dim)
        )
        self.lr = 1e-3
        self.apply(self.init_weights)
        self.use_class_weights = False
        self.class_weights = None

    def _create_positional_encoding(self, max_seq_len, d_model):
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_encoding = torch.zeros(max_seq_len, d_model)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])

        batch, seq, _ = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        img_feats1 = self.cnn_conv1(imgs1)
        img_feats2 = self.cnn_conv2(imgs2)
        img_latents1 = self.cnn_linear1(img_feats1).view(batch, seq, -1)
        img_latents2 = self.cnn_linear2(img_feats2).view(batch, seq, -1)

        fusion_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)

        key_padding_mask = torch.zeros(batch, seq, dtype=torch.bool, device=x_unpacked.device)
        for i in range(batch):
            valid = int(lengths[i].item())
            if valid < seq:
                key_padding_mask[i, valid:] = True

        pe = self.positional_encoding[:, :seq, :].to(fused_features.device)
        tf_in = self.input_norm(fused_features + pe)
        enc_out = self.transformer(tf_in, src_key_padding_mask=key_padding_mask)

        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        enc_last = enc_out[batch_indices, last_valid_indices, :]
        last_fused = fused_features[batch_indices, last_valid_indices, :]
        x_out_with_skip = torch.cat([enc_last, last_fused], dim=-1)
        logits = self.output_head(x_out_with_skip)
        if added_batch_dim:
            logits = logits.squeeze(0)
        return logits

    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=-1)
        return predicted_class

    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long()
        target = target.reshape(-1)
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        losses = F.cross_entropy(logits, target, weight=weight, reduction='none')
        lengths = _infer_sequence_lengths(x).to(logits.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=logits.device)
        normalized = losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()

class ImageVecMaxPoolNetCrossEntropy(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=64, hidden_dim=64, num_layers=1, max_seq_len=20):
        super().__init__()
        self.img_shape = img_shape  # (C, H, W)
        self.vec_dim = vec_dim
        
        # Simpler CNN with 3 layers
        self.cnn = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(),
        )

        # Add layer norm for max pooled features
        self.max_pool_norm = nn.LayerNorm(cnn_latent_dim)
        
        # Vector feature normalization
        self.vec_norm = nn.LayerNorm(vec_dim)
        
        # Wider MLP with moderate dropout for regularization
        mlp_input_dim = 2 * cnn_latent_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim * 3),  # 256 -> 384
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),                          # Moderate dropout
            nn.Linear(hidden_dim * 3, hidden_dim * 2), # 384 -> 256
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),                          # Moderate dropout
            nn.Linear(hidden_dim * 2, hidden_dim),     # 256 -> 128
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),                           # Light dropout before output
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = 1e-3  # Higher learning rate for faster learning
        self.use_class_weights = False
        self.class_weights = None
        
        # Apply optimal weight initialization
        self.apply(self.init_weights)

    def init_weights(self, module):
        """Initialize weights with optimal schemes"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        # x: [batch, seq, img_dim + vec_dim] or [seq, img_dim + vec_dim] or packed
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        
        # Handle non-batched input (add batch dimension)
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)  # [1, seq, img_dim + vec_dim]
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
            
        batch, seq, total_dim = x_unpacked.shape
        img_dim = np.prod(self.img_shape)
        img_flat = x_unpacked[..., :img_dim]  # [batch, seq, img_dim]
        vec = x_unpacked[..., -self.vec_dim:]       # [batch, seq, vec_dim]
        
        # CNN on images
        imgs = img_flat.reshape(-1, *self.img_shape)  # [batch*seq, C, H, W]
        img_feats = self.cnn(imgs)  # [batch*seq, 128, H', W']

        # Apply layer normalization
        img_latents = self.cnn_linear(img_feats)  # [batch*seq, cnn_latent_dim]
        img_latents = img_latents.view(batch, seq, -1)
        
        # Create mask for valid timesteps (excluding padding)
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        mask = torch.zeros(batch, seq, device=x_unpacked.device, dtype=torch.bool)
        for i in range(batch):
            mask[i, :lengths[i]] = True
        
        # Apply mask to image latents before max pooling
        masked_img_latents = img_latents.clone()
        masked_img_latents[~mask] = float('-inf')  # Set padded positions to -inf for max pooling
        
        # Max pool across valid timesteps for image features only
        max_pooled_img_features, _ = torch.max(masked_img_latents, dim=1)  # [batch, cnn_latent_dim]
        
        # Apply layer norm to max pooled features
        max_pooled_img_features = self.max_pool_norm(max_pooled_img_features)
        
        # Get last valid features for skip connection
        last_valid_indices = lengths - 1
        last_img_latents = img_latents[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_vec = vec[batch_indices, last_valid_indices, :]  # [batch, vec_dim]
        
        # Normalize vector features
        last_vec = self.vec_norm(last_vec)
        
        # Concatenate max pooled image features with last valid features
        mlp_input = torch.cat([max_pooled_img_features, last_img_latents], dim=-1)
        
        logits = self.mlp(mlp_input)
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            logits = logits.squeeze(0)
            
        return logits
    
    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=-1)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        return nn.functional.cross_entropy(logits, target, weight=weight)

class ImageVecLSTMNetMinLoss(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, lstm_hidden_dim=128, num_layers=1, max_seq_len=20):
        super().__init__()
        self.img_shape = img_shape  # (C, H, W)
        self.vec_dim = vec_dim
		# Simpler CNN with 3 layers
        self.cnn_conv = nn.Sequential(
			nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
			nn.ReLU(inplace=True),
		)
        # Add 2D dropout before pooling
        self.dropout2d = nn.Dropout2d(p=0.1)
        self.flatten = nn.Flatten()
        with torch.no_grad():
            n_flat = self.cnn_conv(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear = nn.Sequential(
			nn.Linear(n_flat, cnn_latent_dim),
			nn.ReLU(),
		)
        self.lstm_input_dim = cnn_latent_dim + vec_dim
        self.lstm = nn.LSTM(self.lstm_input_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        self.lstm_input_norm = nn.LayerNorm(self.lstm_input_dim)
        self.output_norm = nn.LayerNorm(lstm_hidden_dim + cnn_latent_dim * 2 + vec_dim)
        # Apply dropout to LSTM input for better regularization
        self.input_dropout = nn.Dropout(0.3)
        self.output_projection = nn.Linear(lstm_hidden_dim + cnn_latent_dim * 2 + vec_dim, output_dim)
        self.lr = 1e-3
		
		# Apply optimal weight initialization
        self.apply(self.init_weights)

    def init_weights(self, module):
        """Initialize weights with optimal schemes including forget gate bias trick"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_hh' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        # x: [batch, seq, img_dim + vec_dim] or [seq, img_dim + vec_dim] or packed
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        
        # Handle non-batched input (add batch dimension)
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)  # [1, seq, img_dim + vec_dim]
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
            
        batch, seq, total_dim = x_unpacked.shape
        img_dim = np.prod(self.img_shape)
        img_flat = x_unpacked[..., :img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        imgs = img_flat.reshape(-1, *self.img_shape)
        img_feats = self.dropout2d(self.cnn_conv(imgs))
        img_feats = self.flatten(img_feats)
        img_latents = self.cnn_linear(img_feats)
        img_latents = img_latents.view(batch, seq, -1)
        lstm_input = torch.cat([img_latents, vec], dim=-1)
        lstm_input = self.lstm_input_norm(lstm_input)
        lstm_input = self.input_dropout(lstm_input)

        if packed:
            lstm_input_packed = pack_padded_sequence(lstm_input, lengths, batch_first=True, enforce_sorted=False)
            lstm_out, (h_n, c_n) = self.lstm(lstm_input_packed)
            x_out = h_n[-1]
        else:
            lstm_out, (h_n, c_n) = self.lstm(lstm_input)
            x_out = h_n[-1]
        
        # Skip connection: add last valid image latents and vector input
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        last_img_latents = img_latents[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_vec = vec[batch_indices, last_valid_indices, :]  # [batch, vec_dim]
        x_out_with_skip = torch.cat([x_out, last_img_latents, last_vec], dim=-1)
        x_out_with_skip = self.output_norm(x_out_with_skip)
        
        output = self.output_projection(x_out_with_skip)
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            output = output.squeeze(0)
            
        return output
    
    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target_list, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        if isinstance(target_list, list):
            target_tensor = torch.stack(target_list)
        else:
            target_tensor = target_list
        if len(target_tensor.shape) == 2:
            target_tensor = target_tensor.unsqueeze(1)
        batch_size, num_targets, output_dim = target_tensor.shape
        predictions_expanded = outputs.unsqueeze(1).expand(-1, num_targets, -1)
        losses = torch.sum((predictions_expanded - target_tensor) ** 2, dim=2)
        min_losses, _ = torch.min(losses, dim=1)
        return torch.mean(min_losses)


class ImageVecLSTMNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, lstm_hidden_dim=256, num_layers=1, max_seq_len=20):
        super().__init__()
        self.img_shape = img_shape  # (C, H, W)
        self.vec_dim = vec_dim
		# Simpler CNN with 3 layers
        self.cnn_conv = nn.Sequential(
			nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True),
			nn.Flatten(),
            nn.Dropout(p=0.3)
		)
        with torch.no_grad():
            n_flat = self.cnn_conv(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(),
		)
        self.lstm_input_dim = cnn_latent_dim + vec_dim
        self.lstm = nn.LSTM(self.lstm_input_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        self.lstm_input_norm = nn.LayerNorm(self.lstm_input_dim)
        self.output_norm = nn.LayerNorm(lstm_hidden_dim + cnn_latent_dim + vec_dim)
		# Apply dropout to LSTM input for better regularization
        self.output_projection = nn.Linear(lstm_hidden_dim + cnn_latent_dim + vec_dim, output_dim)
        self.lr = 1e-3
        
        # Apply optimal weight initialization
        self.apply(self.init_weights)

    def init_weights(self, module):
        """Initialize weights with optimal schemes including forget gate bias trick"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    # Set forget gate bias to 1
                    hidden_size = param.size(0) // 4
                    param.data[hidden_size:2*hidden_size].fill_(1.0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        # x: [batch, seq, img_dim + vec_dim] or [seq, img_dim + vec_dim] or packed
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        
        # Handle non-batched input (add batch dimension)
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)  # [1, seq, img_dim + vec_dim]
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
            
        batch, seq, total_dim = x_unpacked.shape
        img_dim = np.prod(self.img_shape)
        img_flat = x_unpacked[..., :img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        imgs = img_flat.reshape(-1, *self.img_shape)
        img_feats = self.cnn_conv(imgs)
        img_latents = self.cnn_linear(img_feats)
        img_latents = img_latents.view(batch, seq, -1)
        lstm_input = torch.cat([img_latents, vec], dim=-1)
        lstm_input = self.lstm_input_norm(lstm_input)

        if packed:
            lstm_input_packed = pack_padded_sequence(lstm_input, lengths, batch_first=True, enforce_sorted=False)
            lstm_out, (h_n, c_n) = self.lstm(lstm_input_packed)
            x_out = h_n[-1]
        else:
            lstm_out, (h_n, c_n) = self.lstm(lstm_input)
            x_out = h_n[-1]
        
        # Skip connection: add last valid image latents and vector input
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        last_img_latents = img_latents[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_vec = vec[batch_indices, last_valid_indices, :]  # [batch, vec_dim]
        x_out_with_skip = torch.cat([x_out, last_img_latents, last_vec], dim=-1)
        x_out_with_skip = self.output_norm(x_out_with_skip)
        
        output = self.output_projection(x_out_with_skip)
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            output = output.squeeze(0)
            
        return output
    
    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        losses = F.mse_loss(outputs, target, reduction='none')
        losses = losses.view(losses.shape[0], -1).mean(dim=1)
        lengths = _infer_sequence_lengths(x).to(outputs.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=outputs.device)
        normalized = losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()

class ImageVecMaxPoolNetMinLoss(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=64, hidden_dim=64, num_layers=1, max_seq_len=20):
        super().__init__()
        self.img_shape = img_shape  # (C, H, W)
        self.vec_dim = vec_dim
        
        # Simpler CNN with 3 layers
        self.cnn = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(),
        )

        # Add layer norm for max pooled features
        self.max_pool_norm = nn.LayerNorm(cnn_latent_dim)
        
        # Vector feature normalization
        self.vec_norm = nn.LayerNorm(vec_dim)
        
        # Wider MLP with moderate dropout for regularization
        mlp_input_dim = 2 * cnn_latent_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim * 3),  # 256 -> 384
            nn.ReLU(),
            nn.Dropout(0.15),                          # Moderate dropout
            nn.Linear(hidden_dim * 3, hidden_dim * 2), # 384 -> 256
            nn.ReLU(),
            nn.Dropout(0.15),                          # Moderate dropout
            nn.Linear(hidden_dim * 2, hidden_dim),     # 256 -> 128
            nn.ReLU(),
            nn.Dropout(0.1),                           # Light dropout before output
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = 1e-3  # Higher learning rate for faster learning
        
        # Apply optimal weight initialization
        self.apply(self.init_weights)

    def init_weights(self, module):
        """Initialize weights with optimal schemes"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        # x: [batch, seq, img_dim + vec_dim] or [seq, img_dim + vec_dim] or packed
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        
        # Handle non-batched input (add batch dimension)
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)  # [1, seq, img_dim + vec_dim]
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
            
        batch, seq, total_dim = x_unpacked.shape
        img_dim = np.prod(self.img_shape)
        img_flat = x_unpacked[..., :img_dim]
        vec = x_unpacked[..., img_dim:]
        
        # CNN on images
        imgs = img_flat.reshape(-1, *self.img_shape)
        img_feats = self.cnn(imgs)
        img_latents = self.cnn_linear(img_feats)  # [batch*seq, cnn_latent_dim]
        img_latents = img_latents.view(batch, seq, -1)
        
        # Create mask for valid timesteps (excluding padding)
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        mask = torch.zeros(batch, seq, device=x_unpacked.device, dtype=torch.bool)
        for i in range(batch):
            mask[i, :lengths[i]] = True
        
        # Apply mask to image latents before max pooling
        masked_img_latents = img_latents.clone()
        masked_img_latents[~mask] = float('-inf')  # Set padded positions to -inf for max pooling
        
        # Max pool across valid timesteps for image features only
        max_pooled_img_features, _ = torch.max(masked_img_latents, dim=1)  # [batch, cnn_latent_dim]
        
        # Apply layer norm to max pooled features
        max_pooled_img_features = self.max_pool_norm(max_pooled_img_features)
        
        # Get last valid features for skip connection
        last_valid_indices = lengths - 1
        last_img_latents = img_latents[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_vec = vec[batch_indices, last_valid_indices, :]  # [batch, vec_dim]
        
        # Normalize vector features
        last_vec = self.vec_norm(last_vec)
        
        # Concatenate max pooled image features with last valid features
        mlp_input = torch.cat([max_pooled_img_features, last_img_latents], dim=-1)
        
        output = self.mlp(mlp_input)
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            output = output.squeeze(0)
            
        return output

    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target_list, is_sequential=True):
        outputs = self.forward(x, is_sequential)
        if isinstance(target_list, list):
            target_tensor = torch.stack(target_list)
        else:
            target_tensor = target_list
        if len(target_tensor.shape) == 2:
            target_tensor = target_tensor.unsqueeze(1)
        batch_size, num_targets, output_dim = target_tensor.shape
        predictions_expanded = outputs.unsqueeze(1).expand(-1, num_targets, -1)
        losses = torch.sum((predictions_expanded - target_tensor) ** 2, dim=2)
        min_losses, _ = torch.min(losses, dim=1)
        return torch.mean(min_losses)

class ImageVecMLPNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=64, hidden_dim=64):
        super().__init__()
        self.img_shape = img_shape  # (C, H, W)
        self.vec_dim = vec_dim
        
        # Simpler CNN with 3 layers
        self.cnn_conv = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 32, kernel_size=3, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn_conv(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(),
        )

        # Vector feature normalization
        self.vec_norm = nn.LayerNorm(self.vec_dim)
        
        # Wider MLP with moderate dropout for regularization
        self.mlp = nn.Sequential(
            nn.Linear(cnn_latent_dim + self.vec_dim, hidden_dim * 3),  # 128+vec_dim -> 384
            nn.ReLU(),
            nn.Dropout(0.15),                          # Moderate dropout
            nn.Linear(hidden_dim * 3, hidden_dim * 2), # 384 -> 256
            nn.ReLU(),
            nn.Dropout(0.15),                          # Moderate dropout
            nn.Linear(hidden_dim * 2, hidden_dim),     # 256 -> 128
            nn.ReLU(),
            nn.Dropout(0.1),                           # Light dropout before output
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = 3e-4  # Higher learning rate for faster learning
        self.output_norm = nn.LayerNorm(cnn_latent_dim + vec_dim)
        
        # Apply optimal weight initialization
        self.apply(self.init_weights)
    
    def init_weights(self, module):
        """Initialize weights with optimal schemes"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        # x: [batch, img_dim + vec_dim]
        img_dim = np.prod(self.img_shape)
        img_flat = x[..., :img_dim]  # [batch, img_dim]
        vec = x[..., -self.vec_dim:]  # [batch, vec_dim] - use vec_dim instead of hardcoded 2
        imgs = img_flat.reshape(-1, *self.img_shape)  # [batch, C, H, W]
        img_feats = self.cnn_conv(imgs)
        img_latents = self.cnn_linear(img_feats)  # [batch, cnn_latent_dim]
        
        # Normalize vector features
        vec = self.vec_norm(vec)
        
        mlp_input = torch.cat([img_latents, vec], dim=-1)  # [batch, cnn_latent_dim + vec_dim]
        mlp_input = self.output_norm(mlp_input)
        output = self.mlp(mlp_input)
        return output
    
    def predict_as_discrete(self, x):
        output = self.forward(x)
        _, predicted_class = torch.max(output, dim=1)
        return predicted_class

    def loss_function(self, x, target):
        output = self.forward(x)
        return nn.functional.mse_loss(output, target)

class ImagePairVecLSTMNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, lstm_hidden_dim=128, num_layers=1, max_seq_len=20, cnn_channel_dropout_p: float = 0.0, lstm_tl_dropout_p: float = 0.0):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        # Two independent CNN pipelines (copy of ImageVecLSTMNetMSE CNN)
        self.cnn_dropout2d1 = BatchSharedChannelDropout2d(0.0)
        self.cnn_dropout2d2 = BatchSharedChannelDropout2d(0.0)
        self.output_dim = output_dim
        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn_conv1(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear1 = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(inplace=True),
        )
        self.cnn_linear2 = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(inplace=True),
        )
       #  self.fusion_linear = nn.Sequential(
            # nn.Linear(cnn_latent_dim * 2 + vec_dim, lstm_hidden_dim)
        # )
        self.lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        # self.fusion_norm = nn.LayerNorm(cnn_latent_dim * 2 + vec_dim)
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)
        # self.output_norm = nn.LayerNorm(lstm_hidden_dim * 2)
        self.output_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + 2 * cnn_latent_dim + vec_dim, lstm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_hh' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
        batch, seq, total_dim = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        img_feats1 = self.cnn_conv1(imgs1)
        img_feats2 = self.cnn_conv2(imgs2)
        img_latents1 = self.cnn_linear1(img_feats1)
        img_latents2 = self.cnn_linear2(img_feats2)
        img_latents1 = img_latents1.view(batch, seq, -1)
        img_latents2 = img_latents2.view(batch, seq, -1)
        fusion_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        # fusion_input = self.fusion_norm(fusion_input)
        fusion_output = fusion_input
        lstm_input = self.lstm_input_dropout(fusion_output)
        if packed:
            lstm_input_packed = pack_padded_sequence(lstm_input, lengths, batch_first=True, enforce_sorted=False)
            lstm_out, (h_n, c_n) = self.lstm(lstm_input_packed)
            x_out = h_n[-1]
        else:
            lstm_out, (h_n, c_n) = self.lstm(lstm_input)
            x_out = h_n[-1]
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        last_img_latents1 = img_latents1[batch_indices, last_valid_indices, :]
        last_img_latents2 = img_latents2[batch_indices, last_valid_indices, :]
        last_vec = vec[batch_indices, last_valid_indices, :]
        fusion_input_last = torch.cat([last_img_latents1, last_img_latents2, last_vec], dim=-1)
        # fusion_input_last = self.fusion_norm(fusion_input_last)
        fusion_output_last = fusion_input_last
        x_out_with_skip = torch.cat([x_out, fusion_output_last], dim=-1)
        # x_out_with_skip = self.output_norm(x_out_with_skip)
        output = self.output_head(x_out_with_skip)
        if added_batch_dim:
            output = output.squeeze(0)
        return output

    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target):
        output = self.forward(x)
        return nn.functional.mse_loss(output, target)

class ImagePairVecMLPNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, hidden_dim=128):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        # Two independent CNN pipelines (copy of ImageVecMLPNetMSE CNN)
        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn_conv1(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2])).shape[1]
        self.cnn_linear1 = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(inplace=True),
        )
        self.cnn_linear2 = nn.Sequential(
            nn.Linear(n_flat, cnn_latent_dim),
            nn.ReLU(inplace=True),
        )
        # self.output_norm = nn.LayerNorm(cnn_latent_dim * 2 + vec_dim)
        self.mlp = nn.Sequential(
            nn.Linear(cnn_latent_dim * 2 + self.vec_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x[..., :img_dim]
        img2_flat = x[..., img_dim:2*img_dim]
        vec = x[..., -self.vec_dim:]
        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        img_feats1 = self.cnn_conv1(imgs1)
        img_feats2 = self.cnn_conv2(imgs2)
        img_latents1 = self.cnn_linear1(img_feats1)
        img_latents2 = self.cnn_linear2(img_feats2)
        mlp_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        # mlp_input = self.output_norm(mlp_input)
        output = self.mlp(mlp_input)
        return output

    def predict_as_discrete(self, x):
        output = self.forward(x)
        _, predicted_class = torch.max(output, dim=1)
        return predicted_class

    def loss_function(self, x, target):
        output = self.forward(x)
        return nn.functional.mse_loss(output, target)

class ImagePairVecLSTMNetCrossEntropy(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, lstm_hidden_dim=128, num_layers=1, max_seq_len=20, cnn_channel_dropout_p: float = 0.0, lstm_tl_dropout_p: float = 0.0):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        # Two independent CNN pipelines (copy of ImageVecLSTMNetCrossEntropy CNN)
        self.cnn_dropout2d1 = BatchSharedChannelDropout2d(0.0)
        self.cnn_dropout2d2 = BatchSharedChannelDropout2d(0.0)
        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            test_output = self.cnn_conv1(torch.zeros(1, img_shape[0], img_shape[1], img_shape[2]))
            linear_dim = test_output.shape[1]
        self.cnn_linear1 = nn.Sequential(
            nn.Linear(linear_dim, cnn_latent_dim),
            nn.ReLU(inplace=True),
        )
        self.cnn_linear2 = nn.Sequential(
            nn.Linear(linear_dim, cnn_latent_dim),
            nn.ReLU(inplace=True),
        )
        # self.fusion_linear = nn.Sequential(
            # nn.Linear(cnn_latent_dim * 2 + vec_dim, lstm_hidden_dim)
        # )
        self.lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        # self.fusion_norm = nn.LayerNorm(cnn_latent_dim * 2 + vec_dim)
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)
        self.output_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + 2 * cnn_latent_dim + vec_dim, lstm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        # self.output_norm = nn.LayerNorm(lstm_hidden_dim * 2)
        self.lr = 1e-3
        self.apply(self.init_weights)
        self.use_class_weights = False
        self.class_weights = None

    def init_weights(self, module):
        """Initialize weights with optimal schemes including forget gate bias trick"""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    # Set forget gate bias to 1
                    hidden_size = param.size(0) // 4
                    param.data[hidden_size:2*hidden_size].fill_(1.0)
        
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, is_sequential=True):
        # x: [batch, seq, 2*img_dim + vec_dim] or [seq, 2*img_dim + vec_dim] or packed
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        
        # Handle non-batched input (add batch dimension)
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)  # [1, seq, 2*img_dim + vec_dim]
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
        
        batch, seq, total_dim = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        
        # CNN on images (two independent pipelines)
        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        img_feats1 = self.cnn_conv1(imgs1)
        img_feats2 = self.cnn_conv2(imgs2)
        img_latents1 = self.cnn_linear1(img_feats1)
        img_latents2 = self.cnn_linear2(img_feats2)
        img_latents1 = img_latents1.view(batch, seq, -1)
        img_latents2 = img_latents2.view(batch, seq, -1)
        fusion_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        # fusion_input = self.fusion_norm(fusion_input)
        fusion_output = fusion_input
        lstm_input = self.lstm_input_dropout(fusion_output)
        
        if packed:
            # Repack
            lstm_input_packed = pack_padded_sequence(lstm_input, lengths, batch_first=True, enforce_sorted=False)
            lstm_out, (h_n, c_n) = self.lstm(lstm_input_packed)
            x_out = h_n[-1]
        else:
            lstm_out, (h_n, c_n) = self.lstm(lstm_input)
            x_out = h_n[-1]
        
        # Skip connection: add last valid image latents (both) and vector input
        batch_indices = torch.arange(batch, device=x_unpacked.device)
        last_valid_indices = lengths - 1
        last_img_latents1 = img_latents1[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_img_latents2 = img_latents2[batch_indices, last_valid_indices, :]  # [batch, cnn_latent_dim]
        last_vec = vec[batch_indices, last_valid_indices, :]  # [batch, vec_dim]
        fusion_input_last = torch.cat([last_img_latents1, last_img_latents2, last_vec], dim=-1)
        # fusion_input_last = self.fusion_norm(fusion_input_last)
        fusion_output_last = fusion_input_last
        x_out_with_skip = torch.cat([x_out, fusion_output_last], dim=-1)
        # x_out_with_skip = self.output_norm(x_out_with_skip)
        logits = self.output_head(x_out_with_skip)
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            logits = logits.squeeze(0)
        
        return logits

    def predict_as_discrete(self, x, is_sequential=True):
        logits = self.forward(x, is_sequential)
        _, predicted_class = torch.max(logits, dim=-1)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True):
        logits = self.forward(x, is_sequential)
        target = target.long()
        target = target.reshape(-1)
        weight = None
        if self.use_class_weights and self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
        losses = F.cross_entropy(logits, target, weight=weight, reduction='none')
        lengths = _infer_sequence_lengths(x).to(logits.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=logits.device)
        normalized = losses / torch.clamp(lengths, min=1.0)
        return normalized.mean()


class PairCNNBackboneDualPool(nn.Module):
    """CNN backbone for image pairs. Optionally uses SpatialSoftmax for position inductive bias."""
    SPATIAL_POOL_H = 16
    SPATIAL_POOL_W = 16
    CONV_CHANNELS = 96

    def __init__(self, img_shape, cnn_latent_dim, use_spatial_softmax=False):
        super().__init__()
        self.img_shape = img_shape
        self.use_spatial_softmax = use_spatial_softmax
        # Two conv stacks (separate weights for each image), no pooling here
        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(img_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((self.SPATIAL_POOL_H, self.SPATIAL_POOL_W))
        pooled_features = self.CONV_CHANNELS * self.SPATIAL_POOL_H * self.SPATIAL_POOL_W
        if use_spatial_softmax:
            self.spatial_softmax1 = SpatialSoftmax(self.SPATIAL_POOL_H, self.SPATIAL_POOL_W)
            self.spatial_softmax2 = SpatialSoftmax(self.SPATIAL_POOL_H, self.SPATIAL_POOL_W)
            self.spatial_dim = self.CONV_CHANNELS * 2
            pooled_features = pooled_features + self.spatial_dim
        # Mean-pool (+ optional spatial) project to full latent dim
        self.cnn_avg_linear1 = nn.Sequential(
            nn.LayerNorm(pooled_features, elementwise_affine=True),
            nn.Linear(pooled_features, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim),
            nn.SiLU(),
        )
        self.cnn_avg_linear2 = nn.Sequential(
            nn.LayerNorm(pooled_features, elementwise_affine=True),
            nn.Linear(pooled_features, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim),
            nn.SiLU(),
        )

    def forward(self, imgs1, imgs2):
        # imgs1/imgs2: [N, C, H, W]
        f1 = self.cnn_conv1(imgs1)
        f2 = self.cnn_conv2(imgs2)
        # mean pool to fixed spatial size
        p1 = self.adaptive_avg_pool(f1)
        p2 = self.adaptive_avg_pool(f2)
        avg1 = p1.flatten(1)
        avg2 = p2.flatten(1)
        if self.use_spatial_softmax:
            sp1 = self.spatial_softmax1(p1)
            sp2 = self.spatial_softmax2(p2)
            avg1 = torch.cat([avg1, sp1], dim=1)
            avg2 = torch.cat([avg2, sp2], dim=1)
        lat1 = self.cnn_avg_linear1(avg1)
        lat2 = self.cnn_avg_linear2(avg2)
        return lat1, lat2


class ImagePairVecFusionLSTMNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, lstm_hidden_dim=512, num_layers=1, max_seq_len=20, lstm_tl_dropout_p: float = 0.0, vec_dropout_p: float = 0.0, action_count=None, param_count=None, task_change_dim: int = 1, use_spatial_softmax: bool = False):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p
        self.action_count = action_count if action_count is not None else vec_dim
        self.param_count = param_count if param_count is not None else 0
        self.task_change_dim = int(task_change_dim)
        if not 0 <= self.task_change_dim <= self.vec_dim:
            raise ValueError(f"task_change_dim={task_change_dim} must be in [0, vec_dim={vec_dim}]")

        # Shared backbone (avg pool + optional SpatialSoftmax for position inductive bias)
        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim, use_spatial_softmax=use_spatial_softmax)

        # # Small fusion MLP to combine both CNN features and vector (simplified)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True)
        )

        self.low_lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        # High-level input now includes fused features, vec, and current low hidden
        self.high_lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim + lstm_hidden_dim, lstm_hidden_dim, num_layers=1, batch_first=True)
        # Layer norms for hidden states
        self.low_hidden_norm = nn.LayerNorm(lstm_hidden_dim)
        self.high_hidden_norm = nn.LayerNorm(lstm_hidden_dim)
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)

        self.output_head = nn.Sequential(
            nn.Linear(2 * lstm_hidden_dim + 2 * cnn_latent_dim + vec_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_ih' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _apply_vec_dropout(self, vec):
        # Time-locked dropout: drop entire vector across all timesteps with prob p, per batch element
        if not self.training or self.vec_dropout_p == 0.0:
            return vec
        if vec.dim() == 3:
            # [B, T, V] → mask [B, 1, 1]
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        elif vec.dim() == 2:
            # [B, V] → mask [B, 1]
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        else:
            return vec

    def _init_hidden(self, batch, device, hidden_cell_tuple, dtype=None):
        # Match hidden-state dtype to inputs to avoid mixed precision index_put errors
        dtype = dtype or self.low_lstm.weight_hh_l0.dtype
        if hidden_cell_tuple is None:
            low_h = [torch.zeros(self.low_lstm.num_layers, self.low_lstm.hidden_size, device=device, dtype=dtype) for _ in range(batch)]
            low_c = [torch.zeros_like(low_h[i]) for i in range(batch)]
            high_h = [torch.zeros(self.high_lstm.num_layers, self.high_lstm.hidden_size, device=device, dtype=dtype) for _ in range(batch)]
            high_c = [torch.zeros_like(high_h[i]) for i in range(batch)]
        else:
            low_h, low_c, high_h, high_c = hidden_cell_tuple
            low_h = [low_h[:, b,:].to(device=device, dtype=dtype) for b in range(batch)]
            low_c = [low_c[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
            high_h = [high_h[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
            high_c = [high_c[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
        return low_h, low_c, high_h, high_c

    def _pass_hidden_up(self, low_h, low_c, high_h, high_c, hl_input):
        # Layer-normalize low hidden before passing up; hl_input should be fused+vec
        low_norm = self.low_hidden_norm(low_h[-1])
        hl_in = torch.cat([low_norm, hl_input], dim=-1).unsqueeze(0).unsqueeze(1)
        hh_in = high_h.unsqueeze(1)
        hc_in = high_c.unsqueeze(1)
        _, (hh_out, hc_out) = self.high_lstm(hl_in, (hh_in, hc_in))
        high_h = hh_out.squeeze(1)
        high_c = hc_out.squeeze(1)
        low_h = torch.zeros_like(low_h)
        low_c = torch.zeros_like(low_c)
        return low_h, low_c, high_h, high_c

    def _prepare_hl_input(self, obs_tensor):
        # obs_tensor: [batch, total_dim] or [total_dim]; returns fused+vec [batch, 2*cnn_latent_dim+vec_dim]
        if obs_tensor is None:
            return None
        if obs_tensor.dim() == 1:
            obs = obs_tensor.unsqueeze(0)
        else:
            obs = obs_tensor
        img_dim = int(np.prod(self.img_shape))
        img1_flat = obs[..., :img_dim]
        img2_flat = obs[..., img_dim:2*img_dim]
        vec = obs[..., -self.vec_dim:]
        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        lat1, lat2 = self.backbone(imgs1, imgs2)
        lat1 = lat1.view(obs.shape[0], -1)
        lat2 = lat2.view(obs.shape[0], -1)
        fused = self.fusion_mlp(torch.cat([lat1, lat2], dim=-1))
        return torch.cat([fused, vec], dim=-1)

    def _low_segment_end(self, vec, task_ids, b, t, length):
        """Next timestep index that starts a new HL segment (exclusive end of current low-LSTM run)."""
        L = int(length)
        next_t = L
        tcd = self.task_change_dim
        for future_t in range(t + 1, L):
            if tcd > 0:
                if vec[b, future_t, -tcd:].max() > 0.5:
                    next_t = future_t
                    break
            elif task_ids[b, future_t] != task_ids[b, future_t - 1]:
                next_t = future_t
                break
        return next_t

    def _apply_hl_segment_start(self, vec, task_ids, b, t, fused_features, low_h, low_c, high_h, high_c):
        """At the start of a low-LSTM segment (t = segment start index). Default: HL boundary uses high_lstm + low flush."""
        if t <= 0:
            return
        hl_inp = torch.cat([fused_features[b, t - 1, :], vec[b, t - 1, :]], dim=-1)
        low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_hidden_up(
            low_h[b], low_c[b], high_h[b], high_c[b], hl_inp
        )

    def _run_low_segment_forward(self, b, t, next_t, fused_features, vec, outputs, low_h, low_c, high_h, high_c):
        """One HL segment [t, next_t): run low LSTM and write outputs."""
        ll_in = torch.cat([fused_features[b, t:next_t, :], vec[b, t:next_t, :]], dim=-1)
        ll_out, (low_h[b], low_c[b]) = self.low_lstm(ll_in, (low_h[b], low_c[b]))
        ll_norm = self.low_hidden_norm(ll_out)
        high_top = self.high_hidden_norm(high_h[b][-1])
        high_rep = high_top.unsqueeze(0).repeat(ll_out.shape[0], 1)
        drop_in = torch.cat([ll_norm, high_rep, fused_features[b, t:next_t, :]], dim=-1)
        head_in = torch.cat([drop_in, vec[b, t:next_t, :]], dim=-1)
        outputs[b, t:next_t, :] = self.output_head(head_in)

    def forward(
        self,
        x,
        is_sequential=True,
        hidden_cell_tuple=None,
        return_tuple=False,
        sequence_predict=False,
        should_pass_hidden_up=None,
        advance_high_obs_only=None,
        **kwargs,
    ):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]], device=x_unpacked.device)
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0], device=x_unpacked.device)
        lengths = lengths.to(x_unpacked.device)

        batch, seq, total_dim = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        lat1, lat2 = self.backbone(imgs1, imgs2)
        img_latents1 = lat1.view(batch, seq, -1)
        img_latents2 = lat2.view(batch, seq, -1)
        

        fusion_input = torch.cat([img_latents1, img_latents2], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        # Build LSTM input from concatenated fused features and vec
        lstm_input = self.lstm_input_dropout(torch.cat([fused_features, vec], dim=-1))

        low_h, low_c, high_h, high_c = self._init_hidden(batch, x_unpacked.device, hidden_cell_tuple, dtype=x_unpacked.dtype)

        # Rollout: HL task boundary — high_lstm with low hidden + obs; flushes low (matches in-sequence t>0 path).
        hl_inp_full = None
        if isinstance(should_pass_hidden_up, bool):
            if should_pass_hidden_up:
                hl_inp_full = self._prepare_hl_input(x_unpacked[:, 0, :])
        elif should_pass_hidden_up is not None and torch.is_tensor(should_pass_hidden_up):
            hl_inp_full = self._prepare_hl_input(should_pass_hidden_up)

        if hl_inp_full is not None:
            if hl_inp_full.dim() == 1:
                hl_inp_full = hl_inp_full.unsqueeze(0).expand(batch, -1)
            for b in range(batch):
                low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_hidden_up(
                    low_h[b], low_c[b], high_h[b], high_c[b], hl_inp_full[b]
                )

        # Rollout: FixedReset fixed-clock — high_lstm_obs on fused+vec only (no low hidden); does not flush low.
        if advance_high_obs_only is not None:
            if not hasattr(self, "_pass_observation_up_no_low_flush"):
                raise TypeError(
                    "advance_high_obs_only is only supported on ImagePairVecFusionLSTMNetFixedReset* models"
                )
            hl_obs = self._prepare_hl_input(advance_high_obs_only)
            if hl_obs.dim() == 1:
                hl_obs = hl_obs.unsqueeze(0).expand(batch, -1)
            for b in range(batch):
                low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_observation_up_no_low_flush(
                    low_h[b], low_c[b], high_h[b], high_c[b], hl_obs[b]
                )

        task_slice = vec[..., : self.action_count]
        task_ids = task_slice.argmax(dim=-1)

        outputs = torch.zeros(batch, int(lengths.max().item()), self.output_dim, device=x_unpacked.device, dtype=x_unpacked.dtype)
        
        for b in range(batch):
            active = True
            t = 0
            while active:
                active = t  < lengths[b]
                if not active:
                    break
                
                self._apply_hl_segment_start(vec, task_ids, b, t, fused_features, low_h, low_c, high_h, high_c)

                next_t = self._low_segment_end(vec, task_ids, b, t, lengths[b])

                self._run_low_segment_forward(b, t, next_t, fused_features, vec, outputs, low_h, low_c, high_h, high_c)

                t = next_t

        low_h = torch.stack(low_h, dim=1)
        low_c = torch.stack(low_c, dim=1)
        high_h = torch.stack(high_h, dim=1)
        high_c = torch.stack(high_c, dim=1)

        h_n, c_n = low_h, low_c

        if sequence_predict:
            out_seq = outputs
            if added_batch_dim:
                out_seq = out_seq.squeeze(0)
            if return_tuple:
                return out_seq, (h_n, c_n, high_h, high_c)
            return out_seq
        else:
            output = outputs[:, -1, :]
            if added_batch_dim:
                output = output.squeeze(0)
            if return_tuple:
                return output, (h_n, c_n, high_h, high_c)
            return output

    def predict_as_discrete(
        self,
        x,
        is_sequential=True,
        hidden_cell_tuple=None,
        return_tuple=False,
        should_pass_hidden_up=None,
        advance_high_obs_only=None,
    ):
        if return_tuple:
            output, hidden = self.forward(
                x,
                is_sequential=is_sequential,
                hidden_cell_tuple=hidden_cell_tuple,
                return_tuple=True,
                should_pass_hidden_up=should_pass_hidden_up,
                advance_high_obs_only=advance_high_obs_only,
            )
            _, predicted_class = torch.max(output, dim=-1)
            return predicted_class, hidden
        output = self.forward(
            x,
            is_sequential=is_sequential,
            hidden_cell_tuple=hidden_cell_tuple,
            should_pass_hidden_up=should_pass_hidden_up,
            advance_high_obs_only=advance_high_obs_only,
        )
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target, is_sequential=True, timesteps=None, sequence_predict=False):
        # Backward compatibility: some callers may pass timesteps as the 3rd positional arg
        if not isinstance(is_sequential, bool) and timesteps is None:
            timesteps = is_sequential
            is_sequential = True

        if sequence_predict:
            preds = self.forward(x, is_sequential=is_sequential, sequence_predict=True)  # [B, T, D]
            device = preds.device
            lengths = _infer_sequence_lengths(x).to(device).long()

            # hl_param: no is_change upweighting (hl CrossEntropy nets keep it)
            if timesteps is not None:
                # Count total timesteps and sum all losses
                total_timesteps = 0
                total_loss = 0.0
                B, T, D = preds.shape
                for b in range(B):
                    if isinstance(timesteps, torch.Tensor):
                        ts_b = timesteps[b]
                        if ts_b.ndim == 0:
                            ts_list = [int(ts_b.item())]
                        else:
                            ts_list = ts_b.flatten().tolist()
                    else:
                        ts_list = list(timesteps[b]) if isinstance(timesteps[b], (list, tuple)) else [int(timesteps[b])]
                    max_valid = int(lengths[b].item())
                    ts_list = [int(t) for t in ts_list if 0 <= int(t) < max_valid]
                    if len(ts_list) == 0:
                        continue
                    p_b = preds[b, ts_list, :]
                    t_b = target[b, ts_list, ...]
                    l_b = F.mse_loss(p_b, t_b, reduction='none')  # [len(ts_list), D]
                    l_b = l_b.view(l_b.shape[0], -1).mean(dim=1)  # [len(ts_list)]
                    total_loss += l_b.sum()
                    total_timesteps += len(ts_list)
                if total_timesteps == 0:
                    return torch.tensor(0.0, device=device)
                return total_loss / total_timesteps
            else:
                # Count total valid timesteps across all sequences and sum all losses
                B, T, D = preds.shape
                l = F.mse_loss(preds, target, reduction='none')  # [B, T, D]
                l = l.view(B, T, -1).mean(dim=2)  # [B, T]
                mask = torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # [B, T]
                total_loss = (l * mask.float()).sum()
                total_timesteps = mask.sum()
                return total_loss / torch.clamp(total_timesteps.float(), min=1.0)

        # Original single-step objective
        # output = self.forward(x, is_sequential)
        # losses = F.mse_loss(output, target, reduction='none')
        # losses = losses.view(losses.shape[0], -1).mean(dim=1)
        # lengths = _infer_sequence_lengths(x).to(output.device).float()
        # if lengths.numel() != losses.shape[0]:
        #     lengths = torch.ones_like(losses, dtype=torch.float32, device=output.device)
        # normalized = losses
        return torch.tensor(0.0, device=x.device)


class ImagePairVecFusionMLPNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, hidden_dim=256, vec_dropout_p: float = 0.0, use_spatial_softmax: bool = False):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p

        # Shared backbone (avg pool + optional SpatialSoftmax for position inductive bias)
        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim, use_spatial_softmax=use_spatial_softmax)

        # # Small fusion MLP to combine both CNN features and vector (simplified)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True),
        )

        # Final MLP on fused features
        self.mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim + vec_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _apply_vec_dropout(self, vec):
        # Drop entire vector per sample with prob p; supports [B, V] or [B, T, V]
        if not self.training or self.vec_dropout_p == 0.0:
            return vec
        if vec.dim() == 2:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        elif vec.dim() == 3:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        else:
            return vec

    def forward(self, x):
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x[..., :img_dim]
        img2_flat = x[..., img_dim:2*img_dim]
        vec = x[..., -self.vec_dim:]
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        img_latents1, img_latents2 = self.backbone(imgs1, imgs2)

        fusion_input = torch.cat([img_latents1, img_latents2], dim=-1)
        fused = self.fusion_mlp(fusion_input)
        fused_with_vec = torch.cat([fused, vec], dim=-1)
        output = self.mlp(fused_with_vec)
        return output

    def predict_as_discrete(self, x):
        output = self.forward(x)
        _, predicted_class = torch.max(output, dim=1)
        return predicted_class

    def loss_function(self, x, target):
        output = self.forward(x)
        return nn.functional.mse_loss(output, target)


class ImagePairVecFusionLSTMNetCrossEntropy(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, lstm_hidden_dim=512, num_layers=1, max_seq_len=20, lstm_tl_dropout_p=0.0, vec_dropout_p=0.0, action_count=None, param_count=None, task_change_dim: int = 1, use_spatial_softmax: bool = False):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p
        self.use_class_weights = False
        self.class_weights = None
        self.action_count = action_count if action_count is not None else vec_dim
        self.param_count = param_count if param_count is not None else 0
        self.task_change_dim = int(task_change_dim)
        if not 0 <= self.task_change_dim <= self.vec_dim:
            raise ValueError(f"task_change_dim={task_change_dim} must be in [0, vec_dim={vec_dim}]")

        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim, use_spatial_softmax=use_spatial_softmax)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True)
        )

        self.low_lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        # High-level input includes provided fused+vec and current low hidden
        self.high_lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim + lstm_hidden_dim, lstm_hidden_dim, num_layers=1, batch_first=True)
        # Layer norms for hidden states
        self.low_hidden_norm = nn.LayerNorm(lstm_hidden_dim)
        self.high_hidden_norm = nn.LayerNorm(lstm_hidden_dim)
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)

        self.output_head = nn.Sequential(
            nn.Linear(2 * lstm_hidden_dim + 2 * cnn_latent_dim + vec_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_ih' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _apply_vec_dropout(self, vec):
        """Apply dropout to the entire vec input with probability vec_dropout_p"""
        if not self.training or self.vec_dropout_p == 0.0:
            return vec
        # Time-locked mask per batch element, applied to all timesteps and features
        if vec.dim() == 3:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        elif vec.dim() == 2:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        else:
            return vec

    def _init_hidden(self, batch, device, hidden_cell_tuple, dtype=None):
        # Match hidden-state dtype to inputs to avoid mixed precision index_put errors
        dtype = dtype or self.low_lstm.weight_hh_l0.dtype
        if hidden_cell_tuple is None:
            low_h = [torch.zeros(self.low_lstm.num_layers, self.low_lstm.hidden_size, device=device, dtype=dtype) for _ in range(batch)]
            low_c = [torch.zeros_like(low_h[i]) for i in range(batch)]
            high_h = [torch.zeros(self.high_lstm.num_layers, self.high_lstm.hidden_size, device=device, dtype=dtype) for _ in range(batch)]
            high_c = [torch.zeros_like(high_h[i]) for i in range(batch)]
        else:
            low_h, low_c, high_h, high_c = hidden_cell_tuple
            low_h = [low_h[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
            low_c = [low_c[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
            high_h = [high_h[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
            high_c = [high_c[:, b, :].to(device=device, dtype=dtype) for b in range(batch)]
        return low_h, low_c, high_h, high_c

    def _pass_hidden_up(self, low_h, low_c, high_h, high_c, hl_input):
        # hl_input: concatenation of fused features + vec from previous step
        low_norm = self.low_hidden_norm(low_h[-1])
        hl_in = torch.cat([low_norm, hl_input], dim=-1).unsqueeze(0).unsqueeze(1)  # [1,1,H+F+V]
        hh_in = high_h.unsqueeze(1)
        hc_in = high_c.unsqueeze(1)
        _, (hh_out, hc_out) = self.high_lstm(hl_in, (hh_in, hc_in))
        high_h = hh_out.squeeze(1)
        high_c = hc_out.squeeze(1)
        low_h = torch.zeros_like(low_h)
        low_c = torch.zeros_like(low_c)
        return low_h, low_c, high_h, high_c

    def _prepare_hl_input(self, obs_tensor):
        # obs_tensor: [batch, total_dim] or [total_dim]; returns fused+vec [batch, 2*cnn_latent_dim+vec_dim]
        if obs_tensor is None:
            return None
        if obs_tensor.dim() == 1:
            obs = obs_tensor.unsqueeze(0)
        else:
            obs = obs_tensor
        img_dim = int(np.prod(self.img_shape))
        img1_flat = obs[..., :img_dim]
        img2_flat = obs[..., img_dim:2*img_dim]
        vec = obs[..., -self.vec_dim:]
        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        lat1, lat2 = self.backbone(imgs1, imgs2)
        lat1 = lat1.view(obs.shape[0], -1)
        lat2 = lat2.view(obs.shape[0], -1)
        fused = self.fusion_mlp(torch.cat([lat1, lat2], dim=-1))
        return torch.cat([fused, vec], dim=-1)

    def _low_segment_end(self, vec, task_ids, b, t, length):
        """Next timestep index that starts a new HL segment (exclusive end of current low-LSTM run)."""
        L = int(length)
        next_t = L
        tcd = self.task_change_dim
        for future_t in range(t + 1, L):
            if tcd > 0:
                if vec[b, future_t, -tcd:].max() > 0.5:
                    next_t = future_t
                    break
            elif task_ids[b, future_t] != task_ids[b, future_t - 1]:
                next_t = future_t
                break
        return next_t

    def _apply_hl_segment_start(self, vec, task_ids, b, t, fused_features, low_h, low_c, high_h, high_c):
        """At the start of a low-LSTM segment (t = segment start index). Default: HL boundary uses high_lstm + low flush."""
        if t <= 0:
            return
        hl_inp = torch.cat([fused_features[b, t - 1], vec[b, t - 1]], dim=-1)
        low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_hidden_up(
            low_h[b], low_c[b], high_h[b], high_c[b], hl_inp
        )

    def _run_low_segment_forward(self, b, t, next_t, fused_features, vec, outputs, low_h, low_c, high_h, high_c):
        """One HL segment [t, next_t): run low LSTM and write outputs."""
        ll_in = torch.cat([fused_features[b, t:next_t, :], vec[b, t:next_t, :]], dim=-1)
        ll_out, (low_h[b], low_c[b]) = self.low_lstm(ll_in, (low_h[b], low_c[b]))
        ll_norm = self.low_hidden_norm(ll_out)
        high_top = self.high_hidden_norm(high_h[b][-1])
        high_rep = high_top.unsqueeze(0).repeat(ll_out.shape[0], 1)
        drop_in = torch.cat([ll_norm, high_rep, fused_features[b, t:next_t, :]], dim=-1)
        head_in = torch.cat([drop_in, vec[b, t:next_t, :]], dim=-1)
        outputs[b, t:next_t, :] = self.output_head(head_in)

    def forward(
        self,
        x,
        is_sequential=True,
        hidden_cell_tuple=None,
        return_tuple=False,
        sequence_predict=False,
        return_last_attention=False,
        should_pass_hidden_up=None,
        advance_high_obs_only=None,
        **kwargs,
    ):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]])
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0])
        lengths = lengths.to(x_unpacked.device)

        batch, seq, total_dim = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]

        # Apply vec dropout
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        
        lat1, lat2 = self.backbone(imgs1, imgs2)  # [batch*seq, F], [batch*seq, F]
        img_latents1 = lat1.view(batch, seq, -1)
        img_latents2 = lat2.view(batch, seq, -1)
        fusion_input = torch.cat([img_latents1, img_latents2], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        lstm_input = self.lstm_input_dropout(torch.cat([fused_features, vec], dim=-1))

        low_h, low_c, high_h, high_c = self._init_hidden(batch, x_unpacked.device, hidden_cell_tuple, dtype=x_unpacked.dtype)

        # Rollout: HL task boundary — high_lstm with low hidden + obs; flushes low.
        hl_inp_full = None
        if isinstance(should_pass_hidden_up, bool):
            if should_pass_hidden_up:
                hl_inp_full = self._prepare_hl_input(x_unpacked[:, 0, :])
        elif should_pass_hidden_up is not None and torch.is_tensor(should_pass_hidden_up):
            hl_inp_full = self._prepare_hl_input(should_pass_hidden_up)

        if hl_inp_full is not None:
            if hl_inp_full.dim() == 1:
                hl_inp_full = hl_inp_full.unsqueeze(0).expand(batch, -1)
            for b in range(batch):
                low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_hidden_up(
                    low_h[b], low_c[b], high_h[b], high_c[b], hl_inp_full[b]
                )

        # Rollout: FixedReset fixed-clock — high_lstm_obs on fused+vec only (no low hidden); does not flush low.
        if advance_high_obs_only is not None:
            if not hasattr(self, "_pass_observation_up_no_low_flush"):
                raise TypeError(
                    "advance_high_obs_only is only supported on ImagePairVecFusionLSTMNetFixedReset* models"
                )
            hl_obs = self._prepare_hl_input(advance_high_obs_only)
            if hl_obs.dim() == 1:
                hl_obs = hl_obs.unsqueeze(0).expand(batch, -1)
            for b in range(batch):
                low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_observation_up_no_low_flush(
                    low_h[b], low_c[b], high_h[b], high_c[b], hl_obs[b]
                )

        task_slice = vec[..., : self.action_count]
        task_ids = task_slice.argmax(dim=-1)

        outputs = torch.zeros(batch, int(lengths.max().item()), self.output_dim, device=x_unpacked.device, dtype=x_unpacked.dtype)
        for b in range(batch):
            t = 0
            active = True
            while active:
                active = t < lengths[b]
                if not active:
                    break
                self._apply_hl_segment_start(vec, task_ids, b, t, fused_features, low_h, low_c, high_h, high_c)

                next_t = self._low_segment_end(vec, task_ids, b, t, lengths[b])

                self._run_low_segment_forward(b, t, next_t, fused_features, vec, outputs, low_h, low_c, high_h, high_c)

                t = next_t

        low_h = torch.stack(low_h, dim=1)
        low_c = torch.stack(low_c, dim=1)
        high_h = torch.stack(high_h, dim=1)
        high_c = torch.stack(high_c, dim=1)

        h_n, c_n = low_h, low_c

        if sequence_predict:
            logits_seq = outputs
            if added_batch_dim:
                logits_seq = logits_seq.squeeze(0)
            if return_tuple:
                return logits_seq, (h_n, c_n, high_h, high_c)
            return logits_seq
        else:
            logits = outputs[0, -1, :]
            if added_batch_dim:
                logits = logits.squeeze(0)
            if return_last_attention:
                return logits, None
            if return_tuple:
                return logits, (h_n, c_n, high_h, high_c)
            return logits

    def predict_as_discrete(
        self,
        x,
        is_sequential=True,
        hidden_cell_tuple=None,
        return_tuple=False,
        should_pass_hidden_up=None,
        advance_high_obs_only=None,
    ):
        if return_tuple:
            logits, (h_n, c_n, high_h, high_c) = self.forward(
                x,
                is_sequential,
                hidden_cell_tuple=hidden_cell_tuple,
                return_tuple=True,
                should_pass_hidden_up=should_pass_hidden_up,
                advance_high_obs_only=advance_high_obs_only,
            )
        else:
            logits = self.forward(
                x,
                is_sequential,
                hidden_cell_tuple=hidden_cell_tuple,
                return_tuple=False,
                should_pass_hidden_up=should_pass_hidden_up,
                advance_high_obs_only=advance_high_obs_only,
            )
            h_n = c_n = high_h = high_c = None

        if hasattr(self, 'vararg_config') and self.vararg_config is not None:
            predicted_classes = []
            start_idx = 0
            for num_classes in self.vararg_config:
                end_idx = start_idx + num_classes
                logits_slice = logits[..., start_idx:end_idx]
                _, predicted_class = torch.max(logits_slice, dim=-1)
                predicted_classes.append(predicted_class)
                start_idx = end_idx
            predicted_class = predicted_classes
        else:
            _, predicted_class = torch.max(logits, dim=-1)

        if return_tuple:
            return predicted_class, (h_n, c_n, high_h, high_c)
        return predicted_class
    
    def loss_function(self, x, target, is_sequential=True, timesteps=None, sequence_predict=False):
        if not isinstance(is_sequential, bool) and timesteps is None:
            timesteps = is_sequential
            is_sequential = True

        logits = self.forward(x, is_sequential, sequence_predict=True)  # [B, T, C]
        device = logits.device

        if sequence_predict:
            class_labels = target[..., 0].long() if target.dim() >= 2 else target.long()
            # With vararg [3, 5, 2] or [3, 8, 2], task_change is encoded in the last digit
            if hasattr(self, 'vararg_config') and self.vararg_config is not None and len(self.vararg_config) == 3:
                is_task_change = (class_labels % 10).float()
            else:
                is_task_change = target[..., 1].float() if target.dim() == 3 else None
            lengths = _infer_sequence_lengths(x).to(device).long()
            weight = self.class_weights.to(device) if (self.use_class_weights and self.class_weights is not None) else None

            def _vararg_ce(log_b, tgt_b):
                if not hasattr(self, 'vararg_config') or self.vararg_config is None:
                    return F.cross_entropy(log_b, tgt_b, weight=weight, reduction='none')
                l_b = torch.zeros(tgt_b.shape[0], device=log_b.device, dtype=log_b.dtype)
                start_idx = 0
                for i, output_dim in enumerate(self.vararg_config):
                    end_idx = start_idx + output_dim
                    log_slice = log_b[:, start_idx:end_idx]
                    tgt_digit = (tgt_b // (10 ** (len(self.vararg_config) - 1 - i))) % 10
                    if i == 0:
                        l_b += F.cross_entropy(log_slice, tgt_digit, weight=weight, reduction='none')
                    else:
                        l_b += F.cross_entropy(log_slice, tgt_digit, reduction='none')
                    start_idx = end_idx
                return l_b

            if timesteps is not None:
                all_losses = []
                total_timesteps = 0
                B, T, C = logits.shape
                for b in range(B):
                    ts_list = timesteps[b] if isinstance(timesteps, (list, tuple)) else timesteps[b].tolist()
                    ts_list = [int(t) for t in ts_list if 0 <= int(t) < int(lengths[b].item())]
                    if len(ts_list) == 0:
                        continue
                    log_b = logits[b, ts_list, :]
                    tgt_b = class_labels[b, ts_list]
                    task_change_b = is_task_change[b, ts_list]
                    l_b = _vararg_ce(log_b, tgt_b)
                    l_b = l_b + 9 * l_b * task_change_b
                    all_losses.append(l_b)
                    total_timesteps += len(ts_list)
                if total_timesteps == 0:
                    return torch.tensor(0.0, device=device)
                loss = torch.cat(all_losses).sum() / total_timesteps
            else:
                B, T, C = logits.shape
                log_flat = logits.reshape(B * T, C)
                tgt = class_labels.reshape(B * T)
                ce = _vararg_ce(log_flat, tgt).reshape(B, T)
                mask = (torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)).float()
                loss = (ce * mask).sum() / mask.sum().clamp(min=1)
            return loss

        # Single-step CE on last valid timestep
        # weight = self.class_weights.to(device) if (self.use_class_weights and self.class_weights is not None) else None
        # lengths = _infer_sequence_lengths(x).to(device).long()
        # batch_indices = torch.arange(logits.shape[0], device=device)
        # last_indices = (lengths - 1).clamp(min=0)
        # last_logits = logits[batch_indices, last_indices, :]
        # labels = target[..., 0].long() if target.dim() > 1 else target.long()
        # if hasattr(self, 'vararg_config') and self.vararg_config is not None:
        #     l_b = torch.zeros(labels.shape[0], device=device, dtype=last_logits.dtype)
        #     start_idx = 0
        #     for i, output_dim in enumerate(self.vararg_config):
        #         end_idx = start_idx + output_dim
        #         log_slice = last_logits[:, start_idx:end_idx]
        #         tgt_digit = (labels // (10 ** (len(self.vararg_config) - 1 - i))) % 10
        #         if i == 0:
        #             l_b += F.cross_entropy(log_slice, tgt_digit, weight=weight, reduction='none')
        #         else:
        #             l_b += F.cross_entropy(log_slice, tgt_digit, reduction='none')
        #         start_idx = end_idx
        #     return l_b.mean()
        return torch.tensor(0.0, device=x.device) ## TODO debug validation loss!
        
        # class_labels = class_labels.reshape(-1)
        # upweight_mask = upweight_mask.reshape(-1)
        
        # weight = None
        # if self.use_class_weights and self.class_weights is not None:
        #     weight = self.class_weights.to(logits.device)
        # losses = F.cross_entropy(logits, class_labels, weight=weight, reduction='none')
        
        # # Apply upweight mask: multiply by 10 where mask is True
        # upweight_multiplier = torch.where(upweight_mask, 10.0, 1.0)
        # losses = losses * upweight_multiplier
        
        # lengths = _infer_sequence_lengths(x).to(logits.device).float()
        # if lengths.numel() != losses.shape[0]:
        #     lengths = torch.ones_like(losses, dtype=torch.float32, device=logits.device)
        # normalized = losses
        # return normalized.mean()


class ImagePairVecFusionLSTMNetFixedResetMSE(ImagePairVecFusionLSTMNetMSE):
    """Hierarchical net with a fixed clock over **absolute sequence indices** (entire trajectory).

    ``_low_segment_end`` caps each low-LSTM run to ``low_reset_interval`` steps and the next HL
    task boundary (whichever comes first). At each new segment start ``t > 0``: if the HL task
    changed vs ``t-1``, use ``high_lstm`` via ``_pass_hidden_up`` (low flush); otherwise advance
    high with ``high_lstm_obs`` on fused+vec only (no low flush).

    Set ``low_reset_interval <= 0`` to disable the fixed stride (identical segmenting to parent).
    """

    def __init__(
        self,
        img_shape,
        vec_dim,
        output_dim,
        cnn_latent_dim=256,
        lstm_hidden_dim=512,
        num_layers=1,
        max_seq_len=20,
        lstm_tl_dropout_p: float = 0.0,
        vec_dropout_p: float = 0.0,
        action_count=None,
        param_count=None,
        task_change_dim: int = 1,
        use_spatial_softmax: bool = False,
        low_reset_interval: int = 10,
    ):
        super().__init__(
            img_shape,
            vec_dim,
            output_dim,
            cnn_latent_dim=cnn_latent_dim,
            lstm_hidden_dim=lstm_hidden_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            lstm_tl_dropout_p=lstm_tl_dropout_p,
            vec_dropout_p=vec_dropout_p,
            action_count=action_count,
            param_count=param_count,
            task_change_dim=task_change_dim,
            use_spatial_softmax=use_spatial_softmax,
        )
        self.low_reset_interval = int(low_reset_interval)
        # Same hidden size as high_lstm; input = fused+vec only (no low-hidden slot).
        obs_hl_in_dim = self.high_lstm.input_size - self.low_lstm.hidden_size
        self.high_lstm_obs = nn.LSTM(
            obs_hl_in_dim,
            self.high_lstm.hidden_size,
            num_layers=self.high_lstm.num_layers,
            batch_first=True,
        )
        self.init_weights(self.high_lstm_obs)

    def _task_change_at_t(self, vec, task_ids, b, t):
        """True iff timestep t is the start of a new HL task vs t-1 (same logic as task scan)."""
        if t <= 0:
            return False
        tcd = self.task_change_dim
        if tcd > 0:
            return bool((vec[b, t, -tcd:].max() > 0.5).item())
        return bool(task_ids[b, t] != task_ids[b, t - 1])

    def _low_segment_end(self, vec, task_ids, b, t, length):
        """Next segment end: min(next task boundary, t + low_reset_interval, sequence length)."""
        interval = int(self.low_reset_interval)
        if interval <= 0:
            return super()._low_segment_end(vec, task_ids, b, t, length)
        L = int(length)
        task_end = super()._low_segment_end(vec, task_ids, b, t, length)
        interval_end = min(t + interval, L)
        return interval_end

    def _pass_observation_up_no_low_flush(self, low_h, low_c, high_h, high_c, hl_input):
        """Advance high state with observation-only LSTM (shared h/c with boundary high_lstm)."""
        hl_in = hl_input.unsqueeze(0).unsqueeze(1)
        hh_in = high_h.unsqueeze(1)
        hc_in = high_c.unsqueeze(1)
        _, (hh_out, hc_out) = self.high_lstm_obs(hl_in, (hh_in, hc_in))
        high_h = hh_out.squeeze(1)
        high_c = hc_out.squeeze(1)
        return low_h, low_c, high_h, high_c

    def _apply_hl_segment_start(self, vec, task_ids, b, t, fused_features, low_h, low_c, high_h, high_c):
        if t <= 0:
            return
        hl_inp = torch.cat([fused_features[b, t - 1, :], vec[b, t - 1, :]], dim=-1)
    
        low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_observation_up_no_low_flush(
            low_h[b], low_c[b], high_h[b], high_c[b], hl_inp
        )


class ImagePairVecFusionLSTMNetFixedResetCrossEntropy(ImagePairVecFusionLSTMNetCrossEntropy):
    """Same absolute-index fixed stride and segment-start rules as ``ImagePairVecFusionLSTMNetFixedResetMSE``."""

    def __init__(
        self,
        img_shape,
        vec_dim,
        output_dim,
        cnn_latent_dim=256,
        lstm_hidden_dim=512,
        num_layers=1,
        max_seq_len=20,
        lstm_tl_dropout_p=0.0,
        vec_dropout_p=0.0,
        action_count=None,
        param_count=None,
        task_change_dim: int = 1,
        use_spatial_softmax: bool = False,
        low_reset_interval: int = 10,
    ):
        super().__init__(
            img_shape,
            vec_dim,
            output_dim,
            cnn_latent_dim=cnn_latent_dim,
            lstm_hidden_dim=lstm_hidden_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            lstm_tl_dropout_p=lstm_tl_dropout_p,
            vec_dropout_p=vec_dropout_p,
            action_count=action_count,
            param_count=param_count,
            task_change_dim=task_change_dim,
            use_spatial_softmax=use_spatial_softmax,
        )
        self.low_reset_interval = int(low_reset_interval)
        obs_hl_in_dim = self.high_lstm.input_size - self.low_lstm.hidden_size
        self.high_lstm_obs = nn.LSTM(
            obs_hl_in_dim,
            self.high_lstm.hidden_size,
            num_layers=self.high_lstm.num_layers,
            batch_first=True,
        )
        self.init_weights(self.high_lstm_obs)

    def _task_change_at_t(self, vec, task_ids, b, t):
        if t <= 0:
            return False
        tcd = self.task_change_dim
        if tcd > 0:
            return bool((vec[b, t, -tcd:].max() > 0.5).item())
        return bool(task_ids[b, t] != task_ids[b, t - 1])

    def _low_segment_end(self, vec, task_ids, b, t, length):
        interval = int(self.low_reset_interval)
        if interval <= 0:
            return super()._low_segment_end(vec, task_ids, b, t, length)
        L = int(length)
        task_end = super()._low_segment_end(vec, task_ids, b, t, length)
        interval_end = min(t + interval, L)
        return interval_end

    def _pass_observation_up_no_low_flush(self, low_h, low_c, high_h, high_c, hl_input):
        """Advance high state with observation-only LSTM (shared h/c with boundary high_lstm)."""
        hl_in = hl_input.unsqueeze(0).unsqueeze(1)
        hh_in = high_h.unsqueeze(1)
        hc_in = high_c.unsqueeze(1)
        _, (hh_out, hc_out) = self.high_lstm_obs(hl_in, (hh_in, hc_in))
        high_h = hh_out.squeeze(1)
        high_c = hc_out.squeeze(1)
        return low_h, low_c, high_h, high_c

    def _apply_hl_segment_start(self, vec, task_ids, b, t, fused_features, low_h, low_c, high_h, high_c):
        if t <= 0:
            return
        hl_inp = torch.cat([fused_features[b, t - 1], vec[b, t - 1]], dim=-1)
    
        low_h[b], low_c[b], high_h[b], high_c[b] = self._pass_observation_up_no_low_flush(
            low_h[b], low_c[b], high_h[b], high_c[b], hl_inp
        )


class ImagePairVecFusionLSTMNetFlatMSE(nn.Module):
    """Flat (non-hierarchical) RNN version of ImagePairVecFusionLSTMNetMSE.
    Uses a single LSTM over fused features + vec, with same target supervision and sequence_predict.
    """
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=128, lstm_hidden_dim=256, num_layers=1, max_seq_len=20, lstm_tl_dropout_p: float = 0.0, vec_dropout_p: float = 0.0, action_count=None, param_count=None, use_spatial_softmax: bool = False):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p
        self.action_count = action_count if action_count is not None else vec_dim
        self.param_count = param_count if param_count is not None else 0

        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim, use_spatial_softmax=use_spatial_softmax)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True)
        )

        self.lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.lstm_hidden_norm = nn.LayerNorm(lstm_hidden_dim)
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)

        self.output_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + 2 * cnn_latent_dim + vec_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_ih' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _apply_vec_dropout(self, vec):
        if not self.training or self.vec_dropout_p == 0.0:
            return vec
        if vec.dim() == 3:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        elif vec.dim() == 2:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        else:
            return vec

    def _init_hidden(self, batch, device, hidden_cell_tuple, dtype=None):
        dtype = dtype or self.lstm.weight_hh_l0.dtype
        if hidden_cell_tuple is None:
            h = torch.zeros(self.lstm.num_layers, batch, self.lstm.hidden_size, device=device, dtype=dtype)
            c = torch.zeros_like(h)
        else:
            h, c = hidden_cell_tuple
            if h.dim() == 2:
                h = h.unsqueeze(1).expand(-1, batch, -1)
                c = c.unsqueeze(1).expand(-1, batch, -1)
            h = h[:, :batch, :].to(device=device, dtype=dtype)
            c = c[:, :batch, :].to(device=device, dtype=dtype)
        return h, c

    def forward(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False, sequence_predict=False, should_pass_hidden_up: bool = False):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]], device=x_unpacked.device)
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0], device=x_unpacked.device)
        lengths = lengths.to(x_unpacked.device)

        batch, seq, total_dim = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        lat1, lat2 = self.backbone(imgs1, imgs2)
        img_latents1 = lat1.view(batch, seq, -1)
        img_latents2 = lat2.view(batch, seq, -1)
        fusion_input = torch.cat([img_latents1, img_latents2], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        lstm_input = self.lstm_input_dropout(torch.cat([fused_features, vec], dim=-1))

        h, c = self._init_hidden(batch, x_unpacked.device, hidden_cell_tuple, dtype=x_unpacked.dtype)

        lstm_out, (h_n, c_n) = self.lstm(lstm_input, (h, c))
        lstm_norm = self.lstm_hidden_norm(lstm_out)

        head_in = torch.cat([lstm_norm, fused_features, vec], dim=-1)
        outputs = self.output_head(head_in)

        if sequence_predict:
            out_seq = outputs
            if added_batch_dim:
                out_seq = out_seq.squeeze(0)
            if return_tuple:
                return out_seq, (h_n, c_n)
            return out_seq
        else:
            batch_indices = torch.arange(batch, device=x_unpacked.device)
            last_indices = (lengths - 1).clamp(min=0)
            output = outputs[batch_indices, last_indices, :]
            if added_batch_dim:
                output = output.squeeze(0)
            if return_tuple:
                return output, (h_n, c_n)
            return output

    def predict_as_discrete(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False, should_pass_hidden_up=False):
        output = self.forward(x, is_sequential=is_sequential, hidden_cell_tuple=hidden_cell_tuple, return_tuple=return_tuple, should_pass_hidden_up=should_pass_hidden_up)
        if return_tuple:
            out_val, hidden = output
            return out_val, hidden
        return output

    def loss_function(self, x, target, is_sequential=True, timesteps=None, sequence_predict=False):
        if not isinstance(is_sequential, bool) and timesteps is None:
            timesteps = is_sequential
            is_sequential = True

        if sequence_predict:
            preds = self.forward(x, is_sequential=is_sequential, sequence_predict=True)
            device = preds.device
            lengths = _infer_sequence_lengths(x).to(device).long()

            # hl_param: no is_change upweighting (hl CrossEntropy nets keep it)
            if timesteps is not None:
                total_timesteps = 0
                total_loss = 0.0
                B, T, D = preds.shape
                for b in range(B):
                    if isinstance(timesteps, torch.Tensor):
                        ts_b = timesteps[b]
                        if ts_b.ndim == 0:
                            ts_list = [int(ts_b.item())]
                        else:
                            ts_list = ts_b.flatten().tolist()
                    else:
                        ts_list = list(timesteps[b]) if isinstance(timesteps[b], (list, tuple)) else [int(timesteps[b])]
                    max_valid = int(lengths[b].item())
                    ts_list = [int(t) for t in ts_list if 0 <= int(t) < max_valid]
                    if len(ts_list) == 0:
                        continue
                    p_b = preds[b, ts_list, :]
                    t_b = target[b, ts_list, ...]
                    l_b = F.mse_loss(p_b, t_b, reduction='none').view(p_b.shape[0], -1).mean(dim=1) if p_b.numel() > 0 else torch.zeros(0, device=device)
                    if p_b.numel() > 0:
                        total_loss += l_b.sum()
                        total_timesteps += len(ts_list)
                if total_timesteps == 0:
                    return torch.tensor(0.0, device=device)
                return total_loss / total_timesteps
            else:
                B, T, D = preds.shape
                l = F.mse_loss(preds, target, reduction='none').view(B, T, -1).mean(dim=2)
                mask = torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)
                total_loss = (l * mask.float()).sum()
                total_timesteps = mask.sum()
                return total_loss / torch.clamp(total_timesteps.float(), min=1.0)
        return torch.tensor(0.0, device=x.device)


class ImagePairVecFusionLSTMNetFlatCrossEntropy(nn.Module):
    """Flat (non-hierarchical) RNN version of ImagePairVecFusionLSTMNetCrossEntropy.
    Uses a single LSTM over fused features + vec, with same target supervision and sequence_predict.
    """
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, lstm_hidden_dim=512, num_layers=1, max_seq_len=20, lstm_tl_dropout_p=0.0, vec_dropout_p=0.0, action_count=None, param_count=None, use_spatial_softmax: bool = False):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p
        self.use_class_weights = False
        self.class_weights = None
        self.action_count = action_count if action_count is not None else vec_dim
        self.param_count = param_count if param_count is not None else 0

        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim, use_spatial_softmax=use_spatial_softmax)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True)
        )

        self.lstm = nn.LSTM(2 * cnn_latent_dim + vec_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.lstm_hidden_norm = nn.LayerNorm(lstm_hidden_dim)
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)

        self.output_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + 2 * cnn_latent_dim + vec_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.SiLU(),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 1e-4
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
                    if 'bias_ih' in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size:2*hidden_size].fill_(1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _apply_vec_dropout(self, vec):
        if not self.training or self.vec_dropout_p == 0.0:
            return vec
        if vec.dim() == 3:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        elif vec.dim() == 2:
            batch_size = vec.shape[0]
            keep = torch.bernoulli(torch.full((batch_size, 1), 1 - self.vec_dropout_p, device=vec.device, dtype=vec.dtype))
            keep = keep / (1 - self.vec_dropout_p)
            return vec * keep
        else:
            return vec

    def _init_hidden(self, batch, device, hidden_cell_tuple, dtype=None):
        dtype = dtype or self.lstm.weight_hh_l0.dtype
        if hidden_cell_tuple is None:
            h = torch.zeros(self.lstm.num_layers, batch, self.lstm.hidden_size, device=device, dtype=dtype)
            c = torch.zeros_like(h)
        else:
            h, c = hidden_cell_tuple
            if h.dim() == 2:
                h = h.unsqueeze(1).expand(-1, batch, -1)
                c = c.unsqueeze(1).expand(-1, batch, -1)
            h = h[:, :batch, :].to(device=device, dtype=dtype)
            c = c[:, :batch, :].to(device=device, dtype=dtype)
        return h, c

    def forward(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False, sequence_predict=False, return_last_attention=False, should_pass_hidden_up: bool = False):
        packed = False
        if hasattr(x, 'data') and hasattr(x, 'batch_sizes'):
            packed = True
            x_unpacked, lengths = pad_packed_sequence(x, batch_first=True)
        else:
            x_unpacked = x
            lengths = None
        if len(x_unpacked.shape) == 2:
            x_unpacked = x_unpacked.unsqueeze(0)
            added_batch_dim = True
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]], device=x_unpacked.device)
        else:
            added_batch_dim = False
            if lengths is None:
                lengths = torch.tensor([x_unpacked.shape[1]] * x_unpacked.shape[0], device=x_unpacked.device)
        lengths = lengths.to(x_unpacked.device)

        batch, seq, total_dim = x_unpacked.shape
        img_dim = int(np.prod(self.img_shape))
        img1_flat = x_unpacked[..., :img_dim]
        img2_flat = x_unpacked[..., img_dim:2*img_dim]
        vec = x_unpacked[..., -self.vec_dim:]
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        lat1, lat2 = self.backbone(imgs1, imgs2)
        img_latents1 = lat1.view(batch, seq, -1)
        img_latents2 = lat2.view(batch, seq, -1)
        fusion_input = torch.cat([img_latents1, img_latents2], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        lstm_input = self.lstm_input_dropout(torch.cat([fused_features, vec], dim=-1))

        h, c = self._init_hidden(batch, x_unpacked.device, hidden_cell_tuple, dtype=x_unpacked.dtype)

        lstm_out, (h_n, c_n) = self.lstm(lstm_input, (h, c))
        lstm_norm = self.lstm_hidden_norm(lstm_out)

        head_in = torch.cat([lstm_norm, fused_features, vec], dim=-1)
        outputs = self.output_head(head_in)

        if sequence_predict:
            logits_seq = outputs
            if added_batch_dim:
                logits_seq = logits_seq.squeeze(0)
            if return_tuple:
                return logits_seq, (h_n, c_n)
            return logits_seq
        else:
            batch_indices = torch.arange(batch, device=x_unpacked.device)
            last_indices = (lengths - 1).clamp(min=0)
            logits = outputs[batch_indices, last_indices, :]
            if added_batch_dim:
                logits = logits.squeeze(0)
            if return_last_attention:
                return logits, None
            if return_tuple:
                return logits, (h_n, c_n)
            return logits

    def predict_as_discrete(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False, should_pass_hidden_up=False):
        if return_tuple:
            logits, (h_n, c_n) = self.forward(
                x, is_sequential=is_sequential, hidden_cell_tuple=hidden_cell_tuple, return_tuple=True, should_pass_hidden_up=should_pass_hidden_up,
            )
        else:
            logits = self.forward(
                x, is_sequential=is_sequential, hidden_cell_tuple=hidden_cell_tuple, return_tuple=False, should_pass_hidden_up=should_pass_hidden_up,
            )
            h_n = c_n = None

        if hasattr(self, 'vararg_config') and self.vararg_config is not None:
            predicted_classes = []
            start_idx = 0
            for num_classes in self.vararg_config:
                end_idx = start_idx + num_classes
                logits_slice = logits[..., start_idx:end_idx]
                _, predicted_class = torch.max(logits_slice, dim=-1)
                predicted_classes.append(predicted_class)
                start_idx = end_idx
            predicted_class = predicted_classes
        else:
            _, predicted_class = torch.max(logits, dim=-1)

        if return_tuple:
            return predicted_class, (h_n, c_n)
        return predicted_class

    def loss_function(self, x, target, is_sequential=True, timesteps=None, sequence_predict=False):
        if not isinstance(is_sequential, bool) and timesteps is None:
            timesteps = is_sequential
            is_sequential = True

        logits = self.forward(x, is_sequential, sequence_predict=True)
        device = logits.device

        if sequence_predict:
            class_labels = target[..., 0].long() if target.dim() >= 2 else target.long()
            # With vararg [3, 5, 2] or [3, 8, 2], task_change is encoded in the last digit
            if hasattr(self, 'vararg_config') and self.vararg_config is not None and len(self.vararg_config) == 3:
                is_task_change = (class_labels % 10).float()
            else:
                is_task_change = target[..., 1].float() if target.dim() == 3 else None
            lengths = _infer_sequence_lengths(x).to(device).long()
            weight = self.class_weights.to(device) if (self.use_class_weights and self.class_weights is not None) else None

            def _vararg_ce(log_b, tgt_b):
                if not hasattr(self, 'vararg_config') or self.vararg_config is None:
                    return F.cross_entropy(log_b, tgt_b, weight=weight, reduction='none')
                l_b = torch.zeros(tgt_b.shape[0], device=log_b.device, dtype=log_b.dtype)
                start_idx = 0
                for i, output_dim in enumerate(self.vararg_config):
                    end_idx = start_idx + output_dim
                    log_slice = log_b[:, start_idx:end_idx]
                    tgt_digit = (tgt_b // (10 ** (len(self.vararg_config) - 1 - i))) % 10
                    if i == 0:
                        l_b += F.cross_entropy(log_slice, tgt_digit, weight=weight, reduction='none')
                    else:
                        l_b += F.cross_entropy(log_slice, tgt_digit, reduction='none')
                    start_idx = end_idx
                return l_b

            if timesteps is not None:
                all_losses = []
                total_timesteps = 0
                B, T, C = logits.shape
                for b in range(B):
                    ts_list = timesteps[b] if isinstance(timesteps, (list, tuple)) else timesteps[b].tolist()
                    ts_list = [int(t) for t in ts_list if 0 <= int(t) < int(lengths[b].item())]
                    if len(ts_list) == 0:
                        continue
                    log_b = logits[b, ts_list, :]
                    tgt_b = class_labels[b, ts_list]
                    task_change_b = is_task_change[b, ts_list]
                    l_b = _vararg_ce(log_b, tgt_b)
                    l_b = l_b + 9 * l_b * task_change_b
                    all_losses.append(l_b)
                    total_timesteps += len(ts_list)
                if total_timesteps == 0:
                    return torch.tensor(0.0, device=device)
                loss = torch.cat(all_losses).sum() / total_timesteps
            else:
                B, T, C = logits.shape
                log_flat = logits.reshape(B * T, C)
                tgt = class_labels.reshape(B * T)
                ce = _vararg_ce(log_flat, tgt).reshape(B, T)
                mask = (torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)).float()
                loss = (ce * mask).sum() / mask.sum().clamp(min=1)
            return loss
        return torch.tensor(0.0, device=x.device)


class SpatialSoftmax(nn.Module):
    def __init__(self, height, width, temperature=None):
        super().__init__()
        self.height = height
        self.width = width
        self.temperature = nn.Parameter(torch.ones(1)) if temperature is None else temperature

        # Precompute normalized coordinate grids in [-1, 1] range
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1., 1., width),
            torch.linspace(-1., 1., height),
            indexing='xy'
        )
        self.register_buffer('pos_x', pos_x.reshape(-1))
        self.register_buffer('pos_y', pos_y.reshape(-1))

    def forward(self, feature_map):
        """
        feature_map: Tensor of shape (B, C, H, W)
        returns: Tensor of shape (B, C * 2), [x1, y1, x2, y2, ...]
        """
        B, C, H, W = feature_map.shape
        assert H == self.height and W == self.width

        x = feature_map.reshape(B, C, -1)
        # Temperature scaling (if parameterized)
        softmax = torch.softmax(x / self.temperature, dim=-1)  # (B, C, H*W)

        # Expectation: weighted sum of normalized coordinates
        exp_x = torch.sum(self.pos_x * softmax, dim=-1)  # (B, C)
        exp_y = torch.sum(self.pos_y * softmax, dim=-1)  # (B, C)

        # Interleave x and y: (B, 2C)
        out = torch.cat([exp_x, exp_y], dim=-1)
        return out

class TimeLockedDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        # Expect x to be [batch, seq, feature]
        if x.dim() == 3:
            batch_size, _, feature_dim = x.size()
            mask = x.new_empty(batch_size, 1, feature_dim).bernoulli_(1 - self.p)
            mask = mask / (1 - self.p)
            return x * mask
        # Fallback to regular dropout for other shapes
        return nn.functional.dropout(x, p=self.p, training=True)

class AntiAliasDownsample2D(nn.Module):
    def __init__(self, channels: int, filt_size: int = 3, stride: int = 2):
        super().__init__()
        assert filt_size in (3, 5), "filt_size must be 3 or 5"
        if filt_size == 3:
            a = np.array([1., 2., 1.], dtype=np.float32)
        else:
            a = np.array([1., 4., 6., 4., 1.], dtype=np.float32)
        filt_2d = np.outer(a, a)
        filt_2d = filt_2d / filt_2d.sum()
        filt = torch.tensor(filt_2d, dtype=torch.float32)
        self.register_buffer('filt', filt[None, None, :, :].repeat(channels, 1, 1, 1))
        self.channels = channels
        self.stride = stride
        self.pad = (filt_size - 1) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depthwise low-pass filter with stride for anti-aliased downsample
        return F.conv2d(x, self.filt, stride=self.stride, padding=self.pad, groups=self.channels)


class MixedAdaptivePool2d(nn.Module):
    """
    Mixed adaptive pooling to a fixed grid (default 4x4).

    mode='concat': output = cat([max(x), avg(x)], dim=1)  # channels double
    mode='sum'   : output = alpha * max(x) + (1 - alpha) * avg(x)

    Args:
        output_size (int | tuple): target (H, W), e.g. 4 or (4,4)
        mode (str): 'concat' or 'sum'
        alpha (float | None): weight for max branch when mode='sum' (default 0.5)
        learnable_alpha (bool): make alpha a learnable scalar (mode='sum' only)
    Shapes:
        In : (B, C, H, W)
        Out: (B, 2C, h, w) if mode='concat' else (B, C, h, w)
    """
    def __init__(self, output_size=4, mode='concat', alpha=None, learnable_alpha=False):
        super().__init__()
        assert mode in ('concat', 'sum')
        self.mode = mode

        if isinstance(output_size, int):
            output_size = (output_size, output_size)

        self.max_pool = nn.AdaptiveMaxPool2d(output_size)
        self.avg_pool = nn.AdaptiveAvgPool2d(output_size)

        if mode == 'sum':
            if alpha is None:
                alpha = 0.5
            a = torch.tensor(float(alpha))
            if learnable_alpha:
                self.alpha = nn.Parameter(a)
            else:
                self.register_buffer('alpha', a)
        else:
            self.alpha = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mx = self.max_pool(x)
        av = self.avg_pool(x)
        if self.mode == 'concat':
            return torch.cat([mx, av], dim=1)
        else:
            alpha = torch.sigmoid(self.alpha) if isinstance(self.alpha, nn.Parameter) else self.alpha
            return alpha * mx + (1.0 - alpha) * av

class GeM(nn.Module):
    """
    Generalized Mean (GeM) pooling layer with learnable exponent.
    
    GeM pooling computes: (1/|X| * sum(x_i^p))^(1/p) for each channel
    When p=1, this becomes average pooling.
    When p→∞, this approaches max pooling.
    
    Args:
        p (float): Initial value for the exponent parameter (default: 3.0)
        eps (float): Small epsilon to avoid numerical issues (default: 1e-6)
        learnable (bool): Whether p should be learnable (default: True)
        output_size (int | tuple): Target output size for adaptive pooling (default: 1)
        
    Shapes:
        In : (B, C, H, W)
        Out: (B, C, output_h, output_w)
    """
    def __init__(self, p=3.0, eps=1e-6, learnable=True, output_size=1):
        super().__init__()
        self.eps = eps
        
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        self.output_size = output_size
        
        if learnable:
            self.p = nn.Parameter(torch.tensor(float(p)))
        else:
            self.register_buffer('p', torch.tensor(float(p)))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply adaptive pooling with GeM
        if self.output_size == (1, 1):
            # Global pooling case - more efficient
            return self._gem_pool_global(x)
        else:
            # Spatial pooling case
            return self._gem_pool_spatial(x)
    
    def _gem_pool_global(self, x: torch.Tensor) -> torch.Tensor:
        """Global GeM pooling"""
        # Clamp to avoid numerical issues
        p = torch.clamp(self.p, min=1.0)
        
        # Add eps to avoid taking power of 0
        x_pow = torch.pow(torch.clamp(x, min=self.eps), p)
        
        # Global average of powered values
        pooled = F.adaptive_avg_pool2d(x_pow, (1, 1))
        
        # Take the 1/p power
        return torch.pow(pooled, 1.0 / p)
    
    def _gem_pool_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """Spatial GeM pooling to target output size"""
        B, C, H, W = x.shape
        target_h, target_w = self.output_size
        
        # Calculate kernel and stride sizes for pooling
        kernel_h = H // target_h
        kernel_w = W // target_w
        stride_h = kernel_h
        stride_w = kernel_w
        
        # Clamp p to avoid numerical issues
        p = torch.clamp(self.p, min=1.0)
        
        # Add eps and take power
        x_pow = torch.pow(torch.clamp(x, min=self.eps), p)
        
        # Use unfold to create sliding windows
        x_unfolded = F.unfold(x_pow, kernel_size=(kernel_h, kernel_w), stride=(stride_h, stride_w))
        # x_unfolded shape: (B, C * kernel_h * kernel_w, num_windows)
        
        # Reshape to separate channels and spatial dimensions
        x_unfolded = x_unfolded.view(B, C, kernel_h * kernel_w, -1)
        
        # Take mean over spatial dimensions within each window
        pooled = torch.mean(x_unfolded, dim=2)  # (B, C, num_windows)
        
        # Reshape to target spatial dimensions
        pooled = pooled.view(B, C, target_h, target_w)
        
        # Take the 1/p power
        return torch.pow(pooled, 1.0 / p)
    
    def extra_repr(self) -> str:
        return f'p={self.p.item():.3f}, eps={self.eps}, output_size={self.output_size}'

class TimeLockedChannelDropout(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        # Supports [B, S, C] and [B, S, C, H, W]
        if x.dim() == 3:
            b, s, c = x.shape
            mask = x.new_empty(b, 1, c).bernoulli_(1 - self.p)
            mask = mask / (1 - self.p)
            return x * mask
        elif x.dim() == 5:
            b, s, c, h, w = x.shape
            mask = x.new_empty(b, 1, c, 1, 1).bernoulli_(1 - self.p)
            mask = mask / (1 - self.p)
            return x * mask
        # Default fallback
        return nn.functional.dropout(x, p=self.p, training=True)

class BatchSharedChannelDropout2d(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expect x shape [B, C, H, W]
        if not self.training or self.p == 0.0:
            return x
        assert x.dim() == 4, f"BatchSharedChannelDropout2d expects 4D input, got {x.dim()}D"
        _, c, _, _ = x.shape
        mask = x.new_empty(1, c, 1, 1).bernoulli_(1 - self.p)
        mask = mask / (1 - self.p)
        return x * mask


import torch.nn as nn

def freeze_layernorm_and_groupnorm_affines(model: nn.Module):
    """Freeze γ/β for LayerNorm and GroupNorm (they still normalize per-sample)."""
    for m in model.modules():
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            if m.elementwise_affine:  # LN/GN may be affine=False
                if m.weight is not None:
                    m.weight.requires_grad = False
                if m.bias is not None:
                    m.bias.requires_grad = False

def freeze_batchnorm(model: nn.Module, freeze_affine: True, freeze_running_stats: True):
    """
    Freeze BN's affine params and stop its running mean/var from changing,
    WITHOUT putting the whole model in eval().

    NB: We'll set only the BN layers to .eval() so Dropout etc. keep training.
    """
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            # Stop updates to running stats
            if freeze_running_stats:
                m.eval()               # uses running stats; stops updating buffers
                m.momentum = 0.0       # belt-and-suspenders: no EMA drift if toggled
            # Freeze γ/β
            if freeze_affine and m.affine:
                if m.weight is not None:
                    m.weight.requires_grad = False
                if m.bias is not None:
                    m.bias.requires_grad = False

def unfreeze_all_norms(model: nn.Module):
    """Reverse the freeze if you want to fine-tune later."""
    for m in model.modules():
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            if getattr(m, "weight", None) is not None:
                m.weight.requires_grad = True
            if getattr(m, "bias", None) is not None:
                m.bias.requires_grad = True
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if getattr(m, "weight", None) is not None:
                m.weight.requires_grad = True
            if getattr(m, "bias", None) is not None:
                m.bias.requires_grad = True
            m.train(True)  # re-enable BN stat updates
            m.momentum = 0.1  # PyTorch default
