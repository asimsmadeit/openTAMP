import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence
import math
import numpy as np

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
    def __init__(self, img_shape, cnn_latent_dim):
        super().__init__()
        self.img_shape = img_shape
        # Two conv stacks (separate weights for each image), no pooling here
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
        )
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d((8, 8))
        # 96 channels pooled to 8x8
        pooled_features_per_type = 96 * 8 * 8
        # Projection networks for avg-pooled features
        self.cnn_avg_linear1 = nn.Sequential(
            nn.LayerNorm(pooled_features_per_type, elementwise_affine=True),
            nn.Linear(pooled_features_per_type, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim // 2),
            nn.SiLU(),
        )
        self.cnn_avg_linear2 = nn.Sequential(
            nn.LayerNorm(pooled_features_per_type, elementwise_affine=True),
            nn.Linear(pooled_features_per_type, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim // 2),
            nn.SiLU(),
        )
        # Projection networks for max-pooled features
        self.cnn_max_linear1 = nn.Sequential(
            nn.LayerNorm(pooled_features_per_type, elementwise_affine=True),
            nn.Linear(pooled_features_per_type, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim // 2),
            nn.SiLU(),
        )
        self.cnn_max_linear2 = nn.Sequential(
            nn.LayerNorm(pooled_features_per_type, elementwise_affine=True),
            nn.Linear(pooled_features_per_type, 512),
            nn.SiLU(),
            nn.Linear(512, cnn_latent_dim // 2),
            nn.SiLU(),
        )

    def forward(self, imgs1, imgs2):
        # imgs1/imgs2: [N, C, H, W]
        f1 = self.cnn_conv1(imgs1)
        f2 = self.cnn_conv2(imgs2)
        # avg and max pool
        avg1 = self.adaptive_avg_pool(f1).flatten(1)
        avg2 = self.adaptive_avg_pool(f2).flatten(1)
        max1 = self.adaptive_max_pool(f1).flatten(1)
        max2 = self.adaptive_max_pool(f2).flatten(1)
        # project
        lat_avg1 = self.cnn_avg_linear1(avg1)
        lat_avg2 = self.cnn_avg_linear2(avg2)
        lat_max1 = self.cnn_max_linear1(max1)
        lat_max2 = self.cnn_max_linear2(max2)
        # concatenate avg and max features for each image
        lat1 = torch.cat([lat_avg1, lat_max1], dim=-1)
        lat2 = torch.cat([lat_avg2, lat_max2], dim=-1)
        return lat1, lat2


class ImagePairVecFusionLSTMNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, lstm_hidden_dim=512, num_layers=1, max_seq_len=20, lstm_tl_dropout_p: float = 0.0, vec_dropout_p: float = 0.0):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p

        # Shared backbone (avg + max pool over common conv features)
        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim)

        # # Small fusion MLP to combine CNN features and vector (vec included in fusion)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim + vec_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2* cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True),
        )

        # Dual LSTMs:
        # - recent: fixed buffer over last 20 timesteps (no chunking)
        # - chunks: average pool over 10-timestep chunks from full history, excluding current chunk
        self.lstm_recent = nn.LSTM(2 * cnn_latent_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.lstm_chunks = nn.LSTM(2 * cnn_latent_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        # Back-compat attribute so external code can detect "recurrent"
        self.lstm = self.lstm_recent
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)

        # Output head consumes [recent_hidden, chunk_hidden, fused]
        self.output_head = nn.Sequential(
            nn.Linear((2 * lstm_hidden_dim) + (2 * cnn_latent_dim), lstm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 3e-4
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

    def forward(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False, sequence_predict=False):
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
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        lat1, lat2 = self.backbone(imgs1, imgs2)
        img_latents1 = lat1.view(batch, seq, -1)
        img_latents2 = lat2.view(batch, seq, -1)
        # Fusion includes vec
        fusion_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        lstm_in = self.lstm_input_dropout(fused_features)

        # --- recent path ---
        if sequence_predict:
            # Use entire fused sequence during training for efficiency
            if packed:
                recent_packed = pack_padded_sequence(lstm_in, lengths, batch_first=True, enforce_sorted=False)
                recent_out, (h_recent, c_recent) = self.lstm_recent(recent_packed)
                recent_out_post, _ = pad_packed_sequence(recent_out, batch_first=True)
            else:
                recent_out_post, (h_recent, c_recent) = self.lstm_recent(lstm_in)
        else:
            # Single-step: restrict to last 20 valid timesteps
            batch_indices = torch.arange(batch, device=x_unpacked.device)
            last_valid_indices = lengths - 1
            h_recent, c_recent = None, None
            # Initialize placeholder for per-step output (only last matters)
            recent_last_hidden = []
            for b in range(batch):
                L = int(lengths[b].item())
                start = max(0, L - 20)
                seg = lstm_in[b:b+1, start:L, :]
                if seg.shape[1] == 0:
                    h_b = torch.zeros((self.lstm_recent.num_layers, 1, self.lstm_recent.hidden_size), device=seg.device, dtype=seg.dtype)
                    c_b = torch.zeros_like(h_b)
                    recent_last_hidden.append(h_b[-1].clone())
                    h_recent = h_b if h_recent is None else h_recent
                    c_recent = c_b if c_recent is None else c_recent
                    continue
                out_b, (h_b, c_b) = self.lstm_recent(seg)
                recent_last_hidden.append(h_b[-1].clone())
                h_recent = h_b if h_recent is None else h_recent
                c_recent = c_b if c_recent is None else c_recent
            recent_out_post = None  # not needed in single-step branch

        # --- chunks path ---
        # average-pool over 10-step chunks from full history, excluding current chunk
        h_chunks_in, c_chunks_in = None, None
        if hidden_cell_tuple is not None and isinstance(hidden_cell_tuple, (list, tuple)) and len(hidden_cell_tuple) >= 4:
            try:
                h_chunks_in = hidden_cell_tuple[-4]
                c_chunks_in = hidden_cell_tuple[-3]
            except Exception:
                h_chunks_in, c_chunks_in = None, None
        chunk_seqs = []
        chunk_lengths = []
        for b in range(batch):
            L = int(lengths[b].item())
            n_prev_chunks = max(0, (L - 1) // 10)
            if n_prev_chunks == 0:
                chunk_seqs.append(lstm_in.new_zeros((1, lstm_in.shape[-1])))
                chunk_lengths.append(0)
                continue
            means = []
            for k in range(n_prev_chunks):
                s = k * 10
                e = s + 10
                means.append(lstm_in[b, s:e, :].mean(dim=0, keepdim=True))
            chunk_seqs.append(torch.cat(means, dim=0).unsqueeze(0))
            chunk_lengths.append(n_prev_chunks)
        max_chunks = max([int(c) for c in chunk_lengths]) if len(chunk_lengths) > 0 else 0
        if max_chunks > 0:
            padded_chunks = []
            for i, cs in enumerate(chunk_seqs):
                if chunk_lengths[i] == 0:
                    padded = lstm_in.new_zeros((1, max_chunks, lstm_in.shape[-1]))
                else:
                    c = cs.squeeze(0)
                    pad_len = max_chunks - c.shape[0]
                    if pad_len > 0:
                        pad = lstm_in.new_zeros((pad_len, lstm_in.shape[-1]))
                        c = torch.cat([c, pad], dim=0)
                    padded = c.unsqueeze(0)
                padded_chunks.append(padded)
            chunk_batch = torch.cat(padded_chunks, dim=0)
            chunk_len_t = torch.tensor(chunk_lengths, dtype=torch.long)  # CPU as required by pack_padded_sequence
            chunk_packed = pack_padded_sequence(chunk_batch, torch.clamp(chunk_len_t, min=1), batch_first=True, enforce_sorted=False)
            if (h_chunks_in is not None) and (c_chunks_in is not None):
                try:
                    chunk_out, (h_chunks, c_chunks) = self.lstm_chunks(chunk_packed, (h_chunks_in, c_chunks_in))
                except Exception:
                    chunk_out, (h_chunks, c_chunks) = self.lstm_chunks(chunk_packed)
            else:
                chunk_out, (h_chunks, c_chunks) = self.lstm_chunks(chunk_packed)
            chunk_out_post, _ = pad_packed_sequence(chunk_out, batch_first=True, total_length=max_chunks)
        else:
            h_chunks = torch.zeros((self.lstm_chunks.num_layers, batch, self.lstm_chunks.hidden_size), device=lstm_in.device, dtype=lstm_in.dtype)
            c_chunks = torch.zeros_like(h_chunks)
            chunk_out_post = lstm_in.new_zeros((batch, 1, self.lstm_chunks.hidden_size))
            chunk_len_t = torch.zeros((batch,), dtype=torch.long, device=lstm_in.device)

        if sequence_predict:
            # Produce per-timestep outputs [B, T, output_dim]
            # Map chunk states to each timestep: for timestep t use chunk index (t//10 - 1)
            recent_seq = recent_out_post  # [B, T, H]
            chunk_timestep = lstm_in.new_zeros((batch, seq, self.lstm_chunks.hidden_size))
            for b in range(batch):
                L = int(lengths[b].item())
                for t in range(L):
                    prev_chunk_idx = (t // 10) - 1
                    if prev_chunk_idx >= 0 and prev_chunk_idx < int(chunk_len_t[b].item()):
                        chunk_timestep[b, t, :] = chunk_out_post[b, prev_chunk_idx, :]
            seq_hidden_combined = torch.cat([recent_seq, chunk_timestep], dim=-1)  # [B, T, 2H]
            head_in_seq = torch.cat([seq_hidden_combined, fused_features], dim=-1)  # [B, T, 2H + F]
            B, T, D = head_in_seq.shape
            head_in_flat = head_in_seq.reshape(B * T, D)
            out_flat = self.output_head(head_in_flat)
            out_seq = out_flat.reshape(B, T, -1)
            if added_batch_dim:
                out_seq = out_seq.squeeze(0)
            if return_tuple:
                # Build buffers to persist
                recent_buf = []
                curr_chunk_buf = []
                for b in range(batch):
                    L = int(lengths[b].item())
                    start_recent = max(0, L - 20)
                    recent_buf.append(lstm_in[b, start_recent:L, :].detach().cpu().numpy())
                    # current (incomplete) chunk content
                    curr_idx = (L // 10)
                    s = curr_idx * 10
                    if s < L:
                        curr_chunk_buf.append(lstm_in[b, s:L, :].detach().cpu().numpy())
                    else:
                        curr_chunk_buf.append(lstm_in.new_zeros((0, lstm_in.shape[-1])).detach().cpu().numpy())
                return out_seq, (h_recent, c_recent, h_chunks, c_chunks, recent_buf, curr_chunk_buf)
            return out_seq
        else:
            # Original single-step output using last hidden and last fused features
            batch_indices = torch.arange(batch, device=x_unpacked.device)
            last_valid_indices = lengths - 1
            # recent: last step hidden captured in recent_last_hidden
            x_recent = torch.stack(recent_last_hidden, dim=0)
            # chunk: use prev chunk index
            x_chunk = torch.zeros((batch, self.lstm_chunks.hidden_size), device=x_unpacked.device, dtype=lstm_in.dtype)
            for b in range(batch):
                L = int(lengths[b].item())
                prev_chunk_idx = (L - 1) // 10 - 1
                if max_chunks > 0 and prev_chunk_idx >= 0 and prev_chunk_idx < int(chunk_len_t[b].item()):
                    x_chunk[b, :] = chunk_out_post[b, prev_chunk_idx, :]
            last_fused = fused_features[batch_indices, last_valid_indices, :]
            x_out_with_skip = torch.cat([x_recent, x_chunk, last_fused], dim=-1)
            output = self.output_head(x_out_with_skip)
            if added_batch_dim:
                output = output.squeeze(0)
            if return_tuple:
                # Build buffers to persist
                recent_buf = []
                curr_chunk_buf = []
                for b in range(batch):
                    L = int(lengths[b].item())
                    start_recent = max(0, L - 20)
                    recent_buf.append(lstm_in[b, start_recent:L, :].detach().cpu().numpy())
                    curr_idx = (L // 10)
                    s = curr_idx * 10
                    if s < L:
                        curr_chunk_buf.append(lstm_in[b, s:L, :].detach().cpu().numpy())
                    else:
                        curr_chunk_buf.append(lstm_in.new_zeros((0, lstm_in.shape[-1])).detach().cpu().numpy())
                return output, (h_recent, c_recent, h_chunks, c_chunks, recent_buf, curr_chunk_buf)
            return output

    def predict_as_discrete(self, x, is_sequential=True):
        output = self.forward(x, is_sequential)
        _, predicted_class = torch.max(output, dim=-1)
        return predicted_class

    def loss_function(self, x, target, is_sequential=True, timesteps=None, sequence_predict=False):
        # Backward compatibility: some callers may pass timesteps as the 3rd positional arg
        if not isinstance(is_sequential, bool) and timesteps is None:
            timesteps = is_sequential
            is_sequential = True

        if sequence_predict:
            preds = self.forward(x, is_sequential, sequence_predict=True)  # [B, T, D]
            device = preds.device
            lengths = _infer_sequence_lengths(x).to(device).long()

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
        output = self.forward(x, is_sequential)
        losses = F.mse_loss(output, target, reduction='none')
        losses = losses.view(losses.shape[0], -1).mean(dim=1)
        lengths = _infer_sequence_lengths(x).to(output.device).float()
        if lengths.numel() != losses.shape[0]:
            lengths = torch.ones_like(losses, dtype=torch.float32, device=output.device)
        normalized = losses
        return normalized.mean()


class ImagePairVecFusionMLPNetMSE(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, hidden_dim=256, vec_dropout_p: float = 0.0):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.vec_dropout_p = vec_dropout_p

        # Shared backbone (avg + max pool over common conv features)
        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim)

        # # Small fusion MLP to combine both CNN features and vector (simplified)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 *cnn_latent_dim, elementwise_affine=True),
        )

        # Final MLP on fused features
        self.mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim + vec_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = 3e-4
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
        fused = torch.cat([fused, vec], dim=-1)
        output = self.mlp(fused)
        return output

    def predict_as_discrete(self, x):
        output = self.forward(x)
        _, predicted_class = torch.max(output, dim=1)
        return predicted_class

    def loss_function(self, x, target):
        output = self.forward(x)
        return nn.functional.mse_loss(output, target)


class ImagePairVecFusionLSTMNetCrossEntropy(nn.Module):
    def __init__(self, img_shape, vec_dim, output_dim, cnn_latent_dim=256, lstm_hidden_dim=512, num_layers=1, max_seq_len=20, lstm_tl_dropout_p=0.0, attention_dim=128, guidance_lambda=None, vec_dropout_p=0.0, use_attention=False):
        super().__init__()
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.output_dim = output_dim
        self.guidance_lambda = guidance_lambda # WARNING: buggy! Guidance drops out when the target isn't shaped for...
        self.vec_dropout_p = vec_dropout_p
        self.use_attention = use_attention

        # Shared backbone (avg + max pool over common conv features)
        self.backbone = PairCNNBackboneDualPool(img_shape, cnn_latent_dim)

        # Small fusion MLP to combine CNN features and vec (vec included in fusion)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim + vec_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True),
        )

        # Dual LSTMs:
        # - recent: fixed buffer over last 20 timesteps (no chunking)
        # - chunks: average pool over 10-timestep chunks from full history, excluding current chunk
        self.lstm_recent = nn.LSTM(2 * cnn_latent_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.lstm_chunks = nn.LSTM(2 * cnn_latent_dim, lstm_hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        # Back-compat attribute so external code can detect "recurrent"
        self.lstm = self.lstm_recent
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)

        # Cross-temporal attention over fused embeddings (history-only)
        self.attention_dim = attention_dim
        self.q_proj = nn.Linear(2 * cnn_latent_dim, attention_dim, bias=False)
        self.k_proj = nn.Linear(2 * cnn_latent_dim, attention_dim, bias=False)
        self.v_proj = nn.Linear(2 * cnn_latent_dim, attention_dim, bias=False)

        # Output head consumes [fused, (attention), recent_hidden, chunk_hidden]
        if self.use_attention:
            self.output_head = nn.Sequential(
                nn.Linear(2 * cnn_latent_dim + attention_dim + (2 * lstm_hidden_dim), lstm_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(lstm_hidden_dim, output_dim)
            )
        else:
            self.output_head = nn.Sequential(
                nn.Linear(2 * cnn_latent_dim + (2 * lstm_hidden_dim), lstm_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(lstm_hidden_dim, lstm_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(lstm_hidden_dim, output_dim)
        )
        self.lr = 3e-4
        self.apply(self.init_weights)
        self.use_class_weights = False
        self.class_weights = None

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

    def forward(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False, sequence_predict=False, return_last_attention=False):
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

        # Apply vec dropout
        vec = self._apply_vec_dropout(vec)

        imgs1 = img1_flat.reshape(-1, *self.img_shape)
        imgs2 = img2_flat.reshape(-1, *self.img_shape)
        
        # Extract latents via shared backbone (avg pooled)
        lat1, lat2 = self.backbone(imgs1, imgs2)  # [batch*seq, F], [batch*seq, F]
        img_latents1 = lat1.view(batch, seq, -1)
        img_latents2 = lat2.view(batch, seq, -1)
        fusion_input = torch.cat([img_latents1, img_latents2, vec], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        lstm_input = self.lstm_input_dropout(fused_features)

        # Hidden states (use only chunk hidden as persistent; recent uses explicit buffer)
        recent_hidden = None  # do not consume hidden state for recent path
        if packed:
            recent_packed = pack_padded_sequence(lstm_input, lengths, batch_first=True, enforce_sorted=False)
            recent_out, (h_recent, c_recent) = self.lstm_recent(recent_packed)
            recent_out_post, _ = pad_packed_sequence(recent_out, batch_first=True)
        else:
            recent_out_post, (h_recent, c_recent) = self.lstm_recent(lstm_input)

        # chunks path: compute chunk means excluding current chunk
        h_chunks_in, c_chunks_in = None, None
        if hidden_cell_tuple is not None and isinstance(hidden_cell_tuple, (list, tuple)) and len(hidden_cell_tuple) >= 4:
            try:
                h_chunks_in = hidden_cell_tuple[-4]
                c_chunks_in = hidden_cell_tuple[-3]
            except Exception:
                h_chunks_in, c_chunks_in = None, None
        chunk_seqs = []
        chunk_lengths = []
        for b in range(batch):
            L = int(lengths[b].item())
            n_prev_chunks = max(0, (L - 1) // 10)
            if n_prev_chunks == 0:
                chunk_seqs.append(lstm_input.new_zeros((1, lstm_input.shape[-1])))
                chunk_lengths.append(0)
                continue
            means = []
            for k in range(n_prev_chunks):
                s = k * 10
                e = s + 10
                means.append(lstm_input[b, s:e, :].mean(dim=0, keepdim=True))
            chunk_seqs.append(torch.cat(means, dim=0).unsqueeze(0))
            chunk_lengths.append(n_prev_chunks)
        max_chunks = max([int(c) for c in chunk_lengths]) if len(chunk_lengths) > 0 else 0
        if max_chunks > 0:
            padded_chunks = []
            for i, cs in enumerate(chunk_seqs):
                if chunk_lengths[i] == 0:
                    padded = lstm_input.new_zeros((1, max_chunks, lstm_input.shape[-1]))
                else:
                    c = cs.squeeze(0)
                    pad_len = max_chunks - c.shape[0]
                    if pad_len > 0:
                        pad = lstm_input.new_zeros((pad_len, lstm_input.shape[-1]))
                        c = torch.cat([c, pad], dim=0)
                    padded = c.unsqueeze(0)
                padded_chunks.append(padded)
            chunk_batch = torch.cat(padded_chunks, dim=0)
            chunk_len_t = torch.tensor(chunk_lengths, dtype=torch.long)  # CPU as required by pack_padded_sequence
            chunk_packed = pack_padded_sequence(chunk_batch, torch.clamp(chunk_len_t, min=1), batch_first=True, enforce_sorted=False)
            if (h_chunks_in is not None) and (c_chunks_in is not None):
                try:
                    chunk_out, (h_chunks, c_chunks) = self.lstm_chunks(chunk_packed, (h_chunks_in, c_chunks_in))
                except Exception:
                    chunk_out, (h_chunks, c_chunks) = self.lstm_chunks(chunk_packed)
            else:
                chunk_out, (h_chunks, c_chunks) = self.lstm_chunks(chunk_packed)
            chunk_out_post, _ = pad_packed_sequence(chunk_out, batch_first=True, total_length=max_chunks)
        else:
            h_chunks = torch.zeros((self.lstm_chunks.num_layers, batch, self.lstm_chunks.hidden_size), device=lstm_input.device, dtype=lstm_input.dtype)
            c_chunks = torch.zeros_like(h_chunks)
            chunk_out_post = lstm_input.new_zeros((batch, 1, self.lstm_chunks.hidden_size))
            chunk_len_t = torch.zeros((batch,), dtype=torch.long, device=lstm_input.device)

        if sequence_predict:
            # Produce per-timestep logits [B, T, C]
            seq_hidden_recent = recent_out_post  # [B, T, H]
            # Map chunk hidden to timesteps
            chunk_timestep = lstm_input.new_zeros((batch, seq, self.lstm_chunks.hidden_size))
            for b in range(batch):
                L = int(lengths[b].item())
                for t in range(L):
                    prev_chunk_idx = (t // 10) - 1
                    if prev_chunk_idx >= 0 and prev_chunk_idx < int(chunk_len_t[b].item()):
                        chunk_timestep[b, t, :] = chunk_out_post[b, prev_chunk_idx, :]
            seq_hidden = torch.cat([seq_hidden_recent, chunk_timestep], dim=-1)  # [B, T, 2H]
            
            # Use fused embeddings directly for attention (already layer-normed inside fusion)
            fused_with_vec = lstm_input  # [B, T, F]
            
            # Cross-temporal attention (causal, length-masked): attend over past fused embeddings only
            B, T, _ = fused_with_vec.shape
            A = self.attention_dim
            lengths_device = lengths.to(fused_with_vec.device).long()
            Q = self.q_proj(fused_with_vec)  # [B, T, A]
            K = self.k_proj(fused_with_vec)  # [B, T, A]
            Vv = self.v_proj(fused_with_vec)  # [B, T, A]
            scores = torch.matmul(Q, K.transpose(1, 2)) * (A ** -0.5)  # [B, T, T]
            idx = torch.arange(T, device=fused_with_vec.device)
            key_valid = idx.unsqueeze(0) < lengths_device.unsqueeze(1)  # [B, T]
            query_valid = key_valid  # same construction
            causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=fused_with_vec.device), diagonal=-1)
            attn_mask = query_valid.unsqueeze(2) & key_valid.unsqueeze(1) & causal.unsqueeze(0)  # [B, T, T]
            scores = scores.masked_fill(~attn_mask, -1e9)
            # If previous rollout scores are provided via hidden_cell_tuple[2], prepend them to current scores
            prev_scores_hist = None
            if hidden_cell_tuple is not None and isinstance(hidden_cell_tuple, (list, tuple)) and len(hidden_cell_tuple) >= 3:
                prev_scores_hist = hidden_cell_tuple[2]
            prev_scores_vec = None
            if prev_scores_hist is not None:
                try:
                    # If a list, use the latest row as the prefix (represents full prior timeline)
                    if isinstance(prev_scores_hist, list) and len(prev_scores_hist) > 0:
                        prev_scores_vec = prev_scores_hist[-1]
                    else:
                        prev_scores_vec = prev_scores_hist
                except Exception:
                    prev_scores_vec = None

            if prev_scores_vec is not None:
                prev_scores_t = torch.as_tensor(prev_scores_vec, device=scores.device, dtype=scores.dtype)
                prev_len = int(prev_scores_t.shape[-1])
                # Expand prefix scores across all query timesteps
                prev_expand = prev_scores_t.view(1, 1, -1).expand(B, T, -1)  # [B, T, L_prev]
                combined_scores = torch.cat([prev_expand, scores], dim=-1)  # [B, T, L_prev+T]
                # Build combined causal/length mask: previous keys are always before current timesteps
                mask_prev = (torch.ones((B, T, prev_len), dtype=torch.bool, device=scores.device) & query_valid.unsqueeze(2))
                combined_mask = torch.cat([mask_prev, attn_mask], dim=-1)  # [B, T, L_prev+T]
                combined_scores = combined_scores.masked_fill(~combined_mask, -1e9)
                attn_weights_combined = torch.softmax(combined_scores, dim=-1) * combined_mask.float()
                # Use only weights over current keys for context aggregation; prefix affects normalization/mass
                attn_weights_curr = attn_weights_combined[..., prev_len:]
                attn_context = torch.matmul(attn_weights_curr, Vv)  # [B, T, A]
                # Length normalization uses combined mask length (includes prefix)
                valid_counts = combined_mask.sum(dim=-1).clamp(min=1).unsqueeze(-1).to(attn_context.dtype)
                # Scale context vector by valid_count to emphasize when more has happened
                attn_context = attn_context
                # Latest combined pre-softmax scores row (per batch)
                batch_indices_ctx = torch.arange(B, device=fused_with_vec.device)
                last_valid = (lengths_device - 1).clamp(min=0)
                context_logits_last = combined_scores[batch_indices_ctx, last_valid, :]  # [B, L_prev+T]
            else:
                attn_weights = torch.softmax(scores, dim=-1) * attn_mask.float()
                attn_context = torch.matmul(attn_weights, Vv)  # [B, T, A]
                # Length normalization: divide by number of valid past keys per timestep (>=1)
                valid_counts = attn_mask.sum(dim=-1).clamp(min=1).unsqueeze(-1).to(attn_context.dtype)
                # Scale context vector by valid_count to emphasize when more has happened
                attn_context = attn_context
                # Extract latest pre-softmax context logits (one row per batch element)
                batch_indices_ctx = torch.arange(B, device=fused_with_vec.device)
                last_valid = (lengths_device - 1).clamp(min=0)
                context_logits_last = scores[batch_indices_ctx, last_valid, :]  # [B, T]
            # Append to any passed-in rollout scores in hidden tuple
            prev_scores_hist = None
            if hidden_cell_tuple is not None and isinstance(hidden_cell_tuple, (list, tuple)) and len(hidden_cell_tuple) >= 3:
                prev_scores_hist = hidden_cell_tuple[2]
            try:
                ctx_np = context_logits_last.detach().cpu().numpy()
            except Exception:
                ctx_np = context_logits_last
            if isinstance(prev_scores_hist, list):
                context_scores_hist = prev_scores_hist + [ctx_np]
            elif prev_scores_hist is None:
                context_scores_hist = [ctx_np]
            else:
                try:
                    context_scores_hist = list(prev_scores_hist) + [ctx_np]
                except Exception:
                    context_scores_hist = [ctx_np]
            
            # Extract attention vectors for all valid timesteps if requested
            all_attention_vectors = None
            if return_last_attention:
                all_attention_vectors = []
                for b in range(B):
                    batch_length = int(lengths_device[b].item())
                    # Get attention vectors for all valid timesteps for this batch element
                    if 'attn_weights_combined' in locals():
                        batch_attention_vectors = attn_weights_combined[b, :batch_length, :]  # [valid_T, L_prev+T]
                    else:
                        batch_attention_vectors = attn_weights[b, :batch_length, :]  # [valid_T, T]
                    all_attention_vectors.append(batch_attention_vectors)
            
            # Without RMS normalization: use raw attention context and hidden states
            attn_context_norm = attn_context  # [B, T, A]
            seq_hidden_norm = seq_hidden  # [B, T, 2H]
            
            if self.use_attention:
                head_in_seq = torch.cat([attn_context_norm, fused_features, seq_hidden_norm], dim=-1)  # [B, T, A + F + 2H]
            else:
                head_in_seq = torch.cat([fused_features, seq_hidden_norm], dim=-1)  # [B, T, F + 2H]
            B, T, D = head_in_seq.shape
            head_in_flat = head_in_seq.reshape(B * T, D)
            out_flat = self.output_head(head_in_flat)
            logits_seq = out_flat.reshape(B, T, -1)
            if added_batch_dim:
                logits_seq = logits_seq.squeeze(0)
                if all_attention_vectors is not None and len(all_attention_vectors) > 0:
                    all_attention_vectors = all_attention_vectors[0]
            
            if return_last_attention:
                if return_tuple:
                    # Persist buffers
                    recent_buf = []
                    curr_chunk_buf = []
                    for b in range(batch):
                        L = int(lengths[b].item())
                        start_recent = max(0, L - 20)
                        recent_buf.append(lstm_input[b, start_recent:L, :].detach().cpu().numpy())
                        curr_idx = (L // 10)
                        s = curr_idx * 10
                        if s < L:
                            curr_chunk_buf.append(lstm_input[b, s:L, :].detach().cpu().numpy())
                        else:
                            curr_chunk_buf.append(lstm_input.new_zeros((0, lstm_input.shape[-1])).detach().cpu().numpy())
                    return logits_seq, (h_recent, c_recent, context_scores_hist, None, None, h_chunks, c_chunks, recent_buf, curr_chunk_buf), all_attention_vectors
                else:
                    return logits_seq, all_attention_vectors
            elif return_tuple:
                recent_buf = []
                curr_chunk_buf = []
                for b in range(batch):
                    L = int(lengths[b].item())
                    start_recent = max(0, L - 20)
                    recent_buf.append(lstm_input[b, start_recent:L, :].detach().cpu().numpy())
                    curr_idx = (L // 10)
                    s = curr_idx * 10
                    if s < L:
                        curr_chunk_buf.append(lstm_input[b, s:L, :].detach().cpu().numpy())
                    else:
                        curr_chunk_buf.append(lstm_input.new_zeros((0, lstm_input.shape[-1])).detach().cpu().numpy())
                return logits_seq, (h_recent, c_recent, context_scores_hist, None, None, h_chunks, c_chunks, recent_buf, curr_chunk_buf)
            return logits_seq
        else:
            # Original single-step logits using last hidden and last fused features
            x_recent = h_recent[-1] if hasattr(h_recent, 'shape') else recent_out_post[torch.arange(batch, device=x_unpacked.device), (lengths - 1).to(x_unpacked.device)]
            batch_indices = torch.arange(batch, device=x_unpacked.device)
            last_valid_indices = lengths - 1
            last_fused = fused_features[batch_indices, last_valid_indices, :]  # [B, F]
            # chunk feature for last timestep: use previous chunk index
            x_chunk = torch.zeros((batch, self.lstm_chunks.hidden_size), device=x_unpacked.device, dtype=lstm_input.dtype)
            for b in range(batch):
                L = int(lengths[b].item())
                prev_chunk_idx = (L - 1) // 10 - 1
                if prev_chunk_idx >= 0 and max_chunks > 0 and prev_chunk_idx < int(chunk_len_t[b].item()):
                    x_chunk[b, :] = chunk_out_post[b, prev_chunk_idx, :]
            # Compute attention context for the final valid timestep per sequence
            fused_with_vec = lstm_input  # [B, T, F]
            
            B2, T2, _ = fused_with_vec.shape
            A = self.attention_dim
            lengths_device = lengths.to(fused_with_vec.device).long()
            Q = self.q_proj(fused_with_vec)
            K = self.k_proj(fused_with_vec)
            Vv = self.v_proj(fused_with_vec)
            scores = torch.matmul(Q, K.transpose(1, 2)) * (A ** -0.5)
            idx = torch.arange(T2, device=fused_with_vec.device)
            key_valid = idx.unsqueeze(0) < lengths_device.unsqueeze(1)
            query_valid = key_valid
            causal = torch.tril(torch.ones((T2, T2), dtype=torch.bool, device=fused_with_vec.device), diagonal=-1)
            attn_mask = query_valid.unsqueeze(2) & key_valid.unsqueeze(1) & causal.unsqueeze(0)
            scores = scores.masked_fill(~attn_mask, -1e9)
            # If previous rollout scores/keys/values are provided via hidden_cell_tuple, prepend them
            prev_scores_hist = None
            prev_keys_hist = None
            prev_values_hist = None
            if hidden_cell_tuple is not None and isinstance(hidden_cell_tuple, (list, tuple)):
                if len(hidden_cell_tuple) >= 3:
                    prev_scores_hist = hidden_cell_tuple[2]
                if len(hidden_cell_tuple) >= 4:
                    prev_keys_hist = hidden_cell_tuple[3]
                if len(hidden_cell_tuple) >= 5:
                    prev_values_hist = hidden_cell_tuple[4]
            prev_scores_vec = None
            if prev_scores_hist is not None:
                try:
                    if isinstance(prev_scores_hist, list) and len(prev_scores_hist) > 0:
                        prev_scores_vec = prev_scores_hist[-1]
                    else:
                        prev_scores_vec = prev_scores_hist
                except Exception:
                    prev_scores_vec = None
            prev_keys_vec = None
            prev_values_vec = None
            if (prev_keys_hist is not None) and (prev_values_hist is not None):
                try:
                    prev_keys_vec = prev_keys_hist[-1] if (isinstance(prev_keys_hist, list) and len(prev_keys_hist) > 0) else prev_keys_hist
                    prev_values_vec = prev_values_hist[-1] if (isinstance(prev_values_hist, list) and len(prev_values_hist) > 0) else prev_values_hist
                except Exception:
                    prev_keys_vec = prev_keys_hist
                    prev_values_vec = prev_values_hist

            # Defaults for histories to be returned
            keys_hist_out = None
            values_hist_out = None

            has_prev_kv = (prev_keys_vec is not None) and (prev_values_vec is not None)
            if has_prev_kv:
                # Use provided historical K/V to compute attention and context
                Q_last = Q[batch_indices, last_valid_indices, :]  # [B, A]
                prev_K_t = torch.as_tensor(prev_keys_vec, device=K.device, dtype=K.dtype)
                prev_V_t = torch.as_tensor(prev_values_vec, device=Vv.device, dtype=Vv.dtype)
                if prev_K_t.dim() == 2:
                    prev_K_t = prev_K_t.unsqueeze(0).expand(B2, -1, -1)  # [B, L_prev, A]
                if prev_V_t.dim() == 2:
                    prev_V_t = prev_V_t.unsqueeze(0).expand(B2, -1, -1)  # [B, L_prev, A]
                # Combine with current K/V
                combined_K = torch.cat([prev_K_t, K], dim=1)  # [B, L_prev+T2, A]
                combined_V = torch.cat([prev_V_t, Vv], dim=1)  # [B, L_prev+T2, A]
                # Scores for last query over combined keys
                combined_scores_row = torch.matmul(Q_last.unsqueeze(1), combined_K.transpose(1, 2)).squeeze(1) * (A ** -0.5)  # [B, L_prev+T2]
                # Mask: all previous keys valid; current keys use existing last-row mask
                ones_prev = torch.ones((B2, combined_K.shape[1] - T2), dtype=torch.bool, device=combined_K.device)
                mask_row = attn_mask[batch_indices, last_valid_indices, :]  # [B, T2]
                combined_mask_row = torch.cat([ones_prev, mask_row], dim=-1)  # [B, L_prev+T2]
                combined_scores_row = combined_scores_row.masked_fill(~combined_mask_row, -1e9)
                attn_weights_row = torch.softmax(combined_scores_row, dim=-1) * combined_mask_row.float()  # [B, L_prev+T2]
                # Context over combined values
                last_attn = torch.bmm(attn_weights_row.unsqueeze(1), combined_V).squeeze(1)  # [B, A]
                context_logits_last = combined_scores_row  # [B, L_prev+T2]
                # Persist combined K/V for next call
                try:
                    keys_hist_out = combined_K.detach().cpu().numpy()
                except Exception:
                    keys_hist_out = combined_K
                try:
                    values_hist_out = combined_V.detach().cpu().numpy()
                except Exception:
                    values_hist_out = combined_V
            elif prev_scores_vec is not None:
                prev_scores_t = torch.as_tensor(prev_scores_vec, device=scores.device, dtype=scores.dtype)
                prev_len = int(prev_scores_t.shape[-1])
                # Select last valid row from current scores/mask
                scores_last = scores[batch_indices, last_valid_indices, :]  # [B, T2]
                mask_row = attn_mask[batch_indices, last_valid_indices, :]  # [B, T2]
                # Build combined last-row scores and mask
                prev_scores_b = prev_scores_t.view(B2, -1)  # [B, L_prev] (broadcast if needed)
                ones_prev = torch.ones_like(prev_scores_b, dtype=torch.bool, device=scores.device)  # [B, L_prev]
                combined_scores_row = torch.cat([prev_scores_b, scores_last], dim=-1)  # [B, L_prev+T2]
                combined_mask_row = torch.cat([ones_prev, mask_row], dim=-1)  # [B, L_prev+T2]
                combined_scores_row = combined_scores_row.masked_fill(~combined_mask_row, -1e9)
                attn_weights_row = torch.softmax(combined_scores_row, dim=-1) * combined_mask_row.float()  # [B, L_prev+T2]
                # Use only weights over current keys to aggregate V
                attn_weights_curr_row = attn_weights_row[..., prev_len:]  # [B, T2]
                # Compute context for last valid timestep
                last_attn = torch.bmm(attn_weights_curr_row.unsqueeze(1), Vv).squeeze(1)  # [B, A]
                # Length normalization uses combined mask length (includes prefix)
                valid_counts2 = combined_mask_row.sum(dim=-1).clamp(min=1).unsqueeze(-1).to(last_attn.dtype)  # [B, 1]
                # Scale context vector by valid_count to emphasize when more has happened
                last_attn = last_attn
                # The most recent combined pre-softmax context logits (row for last valid timestep)
                context_logits_last = combined_scores_row  # [B, L_prev+T2]
            else:
                attn_weights = torch.softmax(scores, dim=-1) * attn_mask.float()
                attn_context = torch.matmul(attn_weights, Vv)  # [B, T, A]
                # Length normalization: divide by number of valid past keys per timestep (>=1)
                valid_counts2 = attn_mask.sum(dim=-1).clamp(min=1)  # [B, T]
                last_attn = attn_context[batch_indices, last_valid_indices, :]
                last_counts = valid_counts2[batch_indices, last_valid_indices].unsqueeze(-1).to(last_attn.dtype)
                # Scale context vector by valid_count to emphasize when more has happened
                last_attn = last_attn
                # The most recent pre-softmax context logits (row for last valid timestep)
                context_logits_last = scores[batch_indices, last_valid_indices, :]  # [B, T]
            # Append to any passed-in rollout scores in hidden tuple
            prev_scores_hist = None
            if hidden_cell_tuple is not None and isinstance(hidden_cell_tuple, (list, tuple)) and len(hidden_cell_tuple) >= 3:
                prev_scores_hist = hidden_cell_tuple[2]
            try:
                ctx_np = context_logits_last.detach().cpu().numpy()
            except Exception:
                ctx_np = context_logits_last
            if isinstance(prev_scores_hist, list):
                context_scores_hist = prev_scores_hist + [ctx_np]
            elif prev_scores_hist is None:
                context_scores_hist = [ctx_np]
            else:
                try:
                    context_scores_hist = list(prev_scores_hist) + [ctx_np]
                except Exception:
                    context_scores_hist = [ctx_np]
            
            # Extract attention vectors for all valid timesteps if requested
            all_attention_vectors = None
            if return_last_attention:
                all_attention_vectors = []
                for b in range(B2):
                    batch_length = int(lengths_device[b].item())
                    # Get attention vectors for all valid timesteps for this batch element
                    if has_prev_kv or (prev_scores_vec is not None):
                        # In this case, we only have the last attention vector
                        batch_attention_vectors = last_attn[b:b+1, :]  # [1, A]
                    else:
                        batch_attention_vectors = attn_context[b, :batch_length, :]  # [valid_T, A]
                    all_attention_vectors.append(batch_attention_vectors)
            
            # Without RMS normalization: use raw attention context and hidden state
            last_attn_norm = last_attn  # [B, A]
            x_out_recent = x_recent  # [B, H]
            
            if self.use_attention:
                x_out_with_skip = torch.cat([last_attn_norm, last_fused, x_chunk, x_out_recent], dim=-1)
            else:
                x_out_with_skip = torch.cat([last_fused, x_chunk, x_out_recent], dim=-1)
            logits = self.output_head(x_out_with_skip)
            if added_batch_dim:
                logits = logits.squeeze(0)
                if all_attention_vectors is not None and len(all_attention_vectors) > 0:
                    all_attention_vectors = all_attention_vectors[0]
            
            if return_last_attention:
                if return_tuple:
                    # Persist buffers
                    recent_buf = []
                    curr_chunk_buf = []
                    for b in range(batch):
                        L = int(lengths[b].item())
                        start_recent = max(0, L - 20)
                        recent_buf.append(lstm_input[b, start_recent:L, :].detach().cpu().numpy())
                        curr_idx = (L // 10)
                        s = curr_idx * 10
                        if s < L:
                            curr_chunk_buf.append(lstm_input[b, s:L, :].detach().cpu().numpy())
                        else:
                            curr_chunk_buf.append(lstm_input.new_zeros((0, lstm_input.shape[-1])).detach().cpu().numpy())
                    return logits, (h_recent, c_recent, context_scores_hist, keys_hist_out, values_hist_out, h_chunks, c_chunks, recent_buf, curr_chunk_buf), all_attention_vectors
                else:
                    return logits, all_attention_vectors
            elif return_tuple:
                recent_buf = []
                curr_chunk_buf = []
                for b in range(batch):
                    L = int(lengths[b].item())
                    start_recent = max(0, L - 20)
                    recent_buf.append(lstm_input[b, start_recent:L, :].detach().cpu().numpy())
                    curr_idx = (L // 10)
                    s = curr_idx * 10
                    if s < L:
                        curr_chunk_buf.append(lstm_input[b, s:L, :].detach().cpu().numpy())
                    else:
                        curr_chunk_buf.append(lstm_input.new_zeros((0, lstm_input.shape[-1])).detach().cpu().numpy())
                return logits, (h_recent, c_recent, context_scores_hist, keys_hist_out, values_hist_out, h_chunks, c_chunks, recent_buf, curr_chunk_buf)
            return logits

    def predict_as_discrete(self, x, is_sequential=True, hidden_cell_tuple=None, return_tuple=False):
        if return_tuple:
            logits, extra = self.forward(x, is_sequential, hidden_cell_tuple=hidden_cell_tuple, return_tuple=return_tuple)
        else:
            logits = self.forward(x, is_sequential, hidden_cell_tuple=hidden_cell_tuple, return_tuple=return_tuple)
        
        # Check if this class has vararg_config
        if hasattr(self, 'vararg_config') and self.vararg_config is not None:
            # Get max per vararg_config[i] logit indices
            predicted_classes = []
            start_idx = 0
            for i, num_classes in enumerate(self.vararg_config):
                end_idx = start_idx + num_classes
                logits_slice = logits[..., start_idx:end_idx]
                _, predicted_class = torch.max(logits_slice, dim=-1)
                predicted_classes.append(predicted_class)
                start_idx = end_idx
            predicted_class = predicted_classes
        else:
            _, predicted_class = torch.max(logits, dim=-1)
        
        if return_tuple:
            return predicted_class, extra
        else:
            return predicted_class
    
    def loss_function(self, x, target, is_sequential=True, timesteps=None, sequence_predict=False):
        # Backward compatibility: some callers may pass timesteps as the 3rd positional arg
        if not isinstance(is_sequential, bool) and timesteps is None:
            timesteps = is_sequential
            is_sequential = True

        logits = self.forward(x, is_sequential, sequence_predict=True)  # [B, T, C]
        device = logits.device

        if sequence_predict:
            logits = self.forward(x, is_sequential, sequence_predict=True)  # [B, T, C]
            # Extract class labels and upweight mask from target
            if target.dim() == 3:  # [B, T, 2]
                class_labels = target[..., 0].long()
                upweight_mask = target[..., 1].bool()
            else:  # [B, 2] - single timestep
                class_labels = target[..., 0].long()
                upweight_mask = target[..., 1].bool()

            lengths = _infer_sequence_lengths(x).to(device).long()
            weight = self.class_weights.to(device) if (self.use_class_weights and self.class_weights is not None) else None

            if timesteps is not None:
                all_losses = []
                total_timesteps = 0
                B, T, C = logits.shape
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
                    log_b = logits[b, ts_list, :]
                    tgt_b = class_labels[b, ts_list]
                    upweight_b = upweight_mask[b, ts_list]
                    
                    # Create transition weight mask: upweight first step and transition steps by 10, pre-transition by 3
                    transition_weights = torch.ones_like(tgt_b, dtype=torch.float32, device=device)
                    
                    # Upweight first step by 10
                    if tgt_b.numel() > 0:
                        transition_weights[0] = 10.0
                    
                    if tgt_b.numel() > 1:
                        # Find changes in target
                        target_changes = upweight_b[1:]
                        change_indices = torch.nonzero(target_changes, as_tuple=False).squeeze(-1)
                        
                        if change_indices.numel() > 0:
                            # Upweight the transition step itself by 10
                            change_positions = change_indices + 1  # Convert to actual positions
                            ts_list_tensor = torch.tensor(ts_list, dtype=torch.float32, device=device)
                            transition_weights[change_positions] = 10.0
                            
                            # # Upweight the 3 timesteps BEFORE each transition by 3
                            # pre_transition_pos = change_positions - 3 # TODO address noncontinuous indices
                            # pre_transition_pos = torch.clamp(pre_transition_pos, min=0)
                            # transition_weights[pre_transition_pos] = 3.0
                                                            
                    # Apply timestep weighting: multiply by square root of timestep
                    # timestep_weights = torch.ones_like(tgt_b, dtype=torch.float32, device=device)
                    # for i, ts in enumerate(ts_list):
                    #     timestep_weights[i] = torch.sqrt(torch.tensor(ts + 1, dtype=torch.float32, device=device))
                    
                    # Combine both weighting schemes
                    combined_weights = transition_weights # * timestep_weights
        
                    if hasattr(self, 'vararg_config'):
                        l_b = torch.zeros_like(combined_weights, device=device)
                        start_idx = 0
                        task_indices = (tgt_b // (10 ** (len(self.vararg_config) - 1))) % 10
                        for i, output_dim in enumerate(self.vararg_config):
                            end_idx = start_idx + output_dim
                            log_b_slice = log_b[:, start_idx:end_idx]
                            tgt_b_digit = (tgt_b // (10 ** (len(self.vararg_config) - 1 - i))) % 10
                            if i == 0:
                                l_b += F.cross_entropy(log_b_slice, tgt_b_digit, weight=weight, reduction='none')
                            else:
                                l_b += F.cross_entropy(log_b_slice, tgt_b_digit, reduction='none') * weight[task_indices]
                            start_idx = end_idx
                    else:
                        l_b = F.cross_entropy(log_b, tgt_b, weight=weight, reduction='none')
                    l_b = l_b * combined_weights
                    all_losses.append(l_b)
                    total_timesteps += len(ts_list)
                if len(all_losses) == 0:
                    return torch.tensor(0.0, device=device)
                loss = torch.cat(all_losses).sum() / total_timesteps
            else:
                # Average over valid timesteps per sequence
                B, T, C = logits.shape
                # Flatten for CE with reduction='none'
                log_flat = logits.reshape(B * T, C)
                tgt = class_labels.reshape(B * T)
                ce = F.cross_entropy(log_flat, tgt, weight=weight, reduction='none').reshape(B, T)
                if hasattr(self, 'vararg_config'):
                    l_b = torch.zeros_like(tgt, device=device)
                    start_idx = 0
                    for i, output_dim in enumerate(self.vararg_config):
                        end_idx = start_idx + output_dim
                        log_slice = log_flat[:, start_idx:end_idx]
                        tgt_digit = (tgt // (10 ** (len(self.vararg_config) - 1 - i))) % 10
                        if i == 0:
                            l_b += F.cross_entropy(log_slice, tgt_digit, weight=weight, reduction='none')
                        else:
                            l_b += F.cross_entropy(log_slice, tgt_digit, reduction='none')
                        start_idx = end_idx
                else:
                    l_b = F.cross_entropy(log_flat, tgt, weight=weight, reduction='none')
                
                # Create transition weight mask: upweight first step and transition steps by 10, pre-transition by 3
                transition_weights = torch.ones_like(ce, dtype=torch.float32, device=device)
                valid_mask = (torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1))
                
                # Upweight first step by 10
                transition_weights[:, 0] = 10.0
                
                if T > 1:
                    # Find changes in target for all sequences at once
                    target_changes = (class_labels[:, 1:] != class_labels[:, :-1])  # [B, T-1]
                    
                    # Get change positions for each sequence
                    batch_indices, change_indices = torch.nonzero(target_changes, as_tuple=True)
                    
                    if len(change_indices) > 0:
                        # Convert to actual positions (add 1 because change_indices is relative to target[:, 1:])
                        change_positions = change_indices + 1
                        
                        # Upweight the transition step itself by 10
                        for i in range(len(batch_indices)):
                            b_idx = batch_indices[i]
                            change_pos = change_positions[i]
                            transition_weights[b_idx, change_pos] = 10.0
                            
                            # Upweight the 3 timesteps BEFORE each transition by 3
                            # pre_transition_pos = change_pos - 3
                            # pre_transition_pos = torch.clamp(pre_transition_pos, min=0)
                            # transition_weights[b_idx, pre_transition_pos] = 3.0
                
                # Apply upweight mask: multiply by 10 where mask is True
                # upweight_multiplier = torch.where(upweight_mask, 10.0, 1.0)
                transition_weights = transition_weights * upweight_multiplier
                
                # Apply timestep weighting: multiply by square root of timestep
                # timestep_indices = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
                # timestep_weights = torch.sqrt((timestep_indices + 1).float())
                
                # Combine both weighting schemes
                combined_weights = transition_weights # * timestep_weights
                
                mask = valid_mask.float()
                ce = ce * combined_weights
                # Sum all valid losses and divide by total number of valid timesteps
                total_valid_timesteps = torch.sum(mask)
                loss = (ce * mask).sum() / total_valid_timesteps

            # Add guidance reward if lambda is specified
            if self.guidance_lambda is not None:
                # Get attention vectors for guidance reward calculation
                _, attention_vectors = self.forward(x, is_sequential, sequence_predict=sequence_predict, return_last_attention=True)
                
                guidance_reward = 0.0
                total_guidance_timesteps = 0
                
                if timesteps is not None:
                    # For specific timesteps case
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
                            
                        # Get upweight mask for this batch
                        upweight_b = upweight_mask[b, ts_list]
                        
                        # For each timestep with upweight_mask=1, reward attention to previous upweighted timesteps
                        for i, ts in enumerate(ts_list):
                            if upweight_b[i]:  # Current timestep is upweighted
                                # Find previous timesteps that were upweighted
                                prev_upweight_timesteps = []
                                for prev_ts in range(ts):
                                    if prev_ts < upweight_mask.shape[1] and upweight_mask[b, prev_ts]:
                                        prev_upweight_timesteps.append(prev_ts)
                                
                                if len(prev_upweight_timesteps) > 0:
                                    # Get attention vector for current timestep
                                    if isinstance(attention_vectors, list):
                                        attn_vec = attention_vectors[b]  # [valid_T, A] or [1, A]
                                        if attn_vec.shape[0] == 1:  # Only last attention
                                            if i == len(ts_list) - 1:  # This is the last timestep
                                                current_attn = attn_vec[0]  # [A]
                                            else:
                                                continue  # Skip if not the last timestep
                                        else:
                                            current_attn = attn_vec[i]  # [A]
                                    else:
                                        current_attn = attention_vectors[b, i]  # [A]
                                    
                                    # Sum attention scores for previous upweighted timesteps
                                    for prev_ts in prev_upweight_timesteps:
                                        if prev_ts < current_attn.shape[0]:
                                            guidance_reward += current_attn[prev_ts]
                                            total_guidance_timesteps += 1
                else:
                    # For all timesteps case
                    for b in range(B):
                        max_valid = int(lengths[b].item())
                        upweight_b = upweight_mask[b, :max_valid]
                        
                        # For each timestep with upweight_mask=1, reward attention to previous upweighted timesteps
                        for ts in range(max_valid):
                            if upweight_b[ts]:  # Current timestep is upweighted
                                # Find previous timesteps that were upweighted
                                prev_upweight_timesteps = []
                                for prev_ts in range(ts):
                                    if upweight_b[prev_ts]:
                                        prev_upweight_timesteps.append(prev_ts)
                                
                                if len(prev_upweight_timesteps) > 0:
                                    # Get attention vector for current timestep
                                    if isinstance(attention_vectors, list):
                                        attn_vec = attention_vectors[b]  # [valid_T, A]
                                        current_attn = attn_vec[ts]  # [A]
                                    else:
                                        current_attn = attention_vectors[b, ts]  # [A]
                                    
                                    # Sum attention scores for previous upweighted timesteps
                                    for prev_ts in prev_upweight_timesteps:
                                        if prev_ts < current_attn.shape[0]:
                                            guidance_reward += current_attn[prev_ts]
                                            total_guidance_timesteps += 1
                
                # Normalize guidance reward by number of guidance timesteps
                if total_guidance_timesteps > 0:
                    guidance_reward = guidance_reward / total_guidance_timesteps

                # Apply guidance: loss - lambda * guidance_reward
                loss = loss - self.guidance_lambda * guidance_reward
            
            return loss

        else:
            return torch.tensor(0.0, device=device) # for now, not figured out validation for HL

        # # Original single-step objective
        # logits = self.forward(x, is_sequential)
        
        # # Extract class labels and upweight mask from target
        # if target.dim() == 2:  # [B, 2]
        #     class_labels = target[:, 0].long()
        #     upweight_mask = target[:, 1].bool()
        # else:  # [B] - backward compatibility
        #     class_labels = target.long()
        #     upweight_mask = torch.zeros_like(class_labels, dtype=torch.bool)
        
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
