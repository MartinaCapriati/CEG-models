import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split, Subset
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
import torch.nn.functional as F
import numpy as np
import sys, os
import matplotlib.pyplot as plt

class CappedExponential(torch.nn.Module):
    '''
    Capped Exponential Activation Function.
    This activation function applies an exponential function to the input and caps the output at a specified maximum value.
    Arguments:
        max_value: maximum value to cap the output
    '''
    def __init__(self, max_value=np.exp(10.0)):
        super(CappedExponential, self).__init__()
        max_value = torch.log(torch.tensor(max_value))
        self.register_buffer('max_value', max_value)

    def forward(self, x):
        return torch.exp(torch.clamp(x, max=self.max_value))

activation_dict = {
    'relu' : nn.ReLU,
    'leaky_relu' : nn.LeakyReLU,
    'sigmoid' : nn.Sigmoid,
    'tanh' : nn.Tanh,
    'softmax' : nn.Softmax,
    'gelu' : nn.GELU,
    'elu' : nn.ELU,
    'selu' : nn.SELU,
    'prelu' : nn.PReLU,
    'softplus' : nn.Softplus,
    'exp' : CappedExponential,
    'identity' : nn.Identity,
    'none' : nn.Identity
}

def numpy_correlation_coefficient(x, y, axis = -1):
    '''
    Compute the Pearson correlation coefficient between two numpy arrays along a specified axis.
    These arrays mush have the same shape.
    Arguments:
        x: numpy array
        y: numpy array
        axis: axis along which to compute the correlation coefficient
    Returns:
        correlation: numpy array of correlation coefficients of shape x.shape with the specified axis removed'''
    if axis is None:
        x = x.flatten()
        y = y.flatten()
        axis = 0
    x_mean = np.mean(x, axis=axis, keepdims=True)
    y_mean = np.mean(y, axis=axis, keepdims=True)
    x_centered = x - x_mean
    y_centered = y - y_mean
    covariance = np.sum(x_centered * y_centered, axis=axis)
    x_std = np.sqrt(np.sum(x_centered ** 2, axis=axis))
    y_std = np.sqrt(np.sum(y_centered ** 2, axis=axis))
    correlation = covariance / (x_std * y_std + 1e-8)
    return correlation

def torch_correlation_coefficient(x, y, axis = -1):
    ''' 
    Compute the Pearson correlation coefficient between two torch tensors along a specified axis.
    These tensors mush have the same shape.
    Arguments:
        x: torch tensor
        y: torch tensor
        axis: axis along which to compute the correlation coefficient
    Returns:
        correlation: torch tensor of correlation coefficients of shape x.shape with the specified axis removed'''
    if axis is None:
        x = x.flatten()
        y = y.flatten()
        axis = 0
    x_mean = torch.mean(x, dim=axis, keepdim=True)
    y_mean = torch.mean(y, dim=axis, keepdim=True)
    x_centered = x - x_mean
    y_centered = y - y_mean
    covariance = torch.sum(x_centered * y_centered, dim=axis)
    x_std = torch.sqrt(torch.sum(x_centered ** 2, dim=axis))
    y_std = torch.sqrt(torch.sum(y_centered ** 2, dim=axis))
    correlation = covariance / (x_std * y_std + 1e-8)
    return correlation

class CorrelationLoss(nn.Module):
    def __init__(self, axis=None, reduction='mean'):
        '''
        Custom loss function that computes 1 - Pearson correlation coefficient between input and target.
        This can be useful to add more emphasis on differences across conditions in axis specified.
        Arguments:
            axis: axis along which to compute the correlation coefficient. If None, computes over entire tensor.
        '''
        super(CorrelationLoss, self).__init__()
        self.axis = axis
        self.reduction = reduction

    def forward(self, input, target):
        if self.axis is None:
            corr = torch_correlation_coefficient(input.flatten(), target.flatten(), axis = None)
        else:
            corr = torch_correlation_coefficient(input, target, axis=self.axis)
        if self.reduction == 'mean':
            corr = torch.mean(corr)
        elif self.reduction == 'sum':
            corr = torch.sum(corr)
        elif self.reduction == 'none':
            pass
        loss = 1 - corr
        return loss

class MixLoss(nn.Module):
    def __init__(self, loss1, loss2, alpha=0.5):
        '''
        Combine two loss functions with a weighting factor alpha.
        Arguments:
            loss1: first loss function (nn.Module)
            loss2: second loss function (nn.Module)
            alpha: weighting factor for loss1 (0 <= alpha <= 1)
        '''
        super(MixLoss, self).__init__()
        self.loss1 = loss1
        self.loss2 = loss2
        self.alpha = alpha

    def forward(self, input, target):
        loss_value1 = self.loss1(input, target)
        loss_value2 = self.loss2(input, target)
        mixed_loss = self.alpha * loss_value1 + (1 - self.alpha) * loss_value2
        return mixed_loss

class Logp1ANYLoss(nn.Module):
    '''
    Custom loss function that computes the MSE of logged values between input and target.
    This can be useful to reduce the impact of large values.
    '''
    def __init__(self, loss = nn.MSELoss, base=2, pseudocount=1.0, reduction='mean'):
        super(Logp1ANYLoss, self).__init__()
        self.loss_func = loss(reduction=reduction)
        base = torch.tensor(base)
        self.pseudocount = pseudocount
        self.register_buffer('base', base)

    def forward(self, input, target):
        log_input = torch.log(input + self.pseudocount) / torch.log(self.base)
        log_target = torch.log(target + self.pseudocount) / torch.log(self.base)
        loss = self.loss_func(log_input, log_target)
        return loss

# Dictionary of available loss functions
loss_dict = {
    "mse": torch.nn.MSELoss,
    "mae": torch.nn.L1Loss,
    "cross_entropy": torch.nn.CrossEntropyLoss,
    "smooth_l1": torch.nn.SmoothL1Loss,
    "huber": torch.nn.HuberLoss,
    "binary_cross_entropy": torch.nn.BCELoss,
    "poisson": torch.nn.PoissonNLLLoss,
    "kl_divergence": torch.nn.KLDivLoss,
    "cosine_similarity": torch.nn.CosineEmbeddingLoss,
    "loglikelihood": torch.nn.NLLLoss,
    "focal_loss": torch.nn.BCEWithLogitsLoss,
    "correlationAll": CorrelationLoss,
    'correlationDim0': lambda: CorrelationLoss(axis=0, reduction='mean'),
    'correlationDim-1': lambda: CorrelationLoss(axis=-1, reduction='mean'),
    "mix_correlation_mse": lambda: MixLoss(torch.nn.MSELoss(), CorrelationLoss(), alpha=0.05),
    'mix_mse_correlation': lambda: MixLoss(torch.nn.MSELoss(), CorrelationLoss(), alpha=0.95), 
    'Logp1MSE': lambda: Logp1ANYLoss(loss=torch.nn.MSELoss, base=2, pseudocount=1.0, reduction='mean'),
    'Logp1Correlation': lambda: Logp1ANYLoss(loss=CorrelationLoss, base=2, pseudocount=1.0, reduction='mean')
}

# Define available optimizers
optimizer_dict = {
    "adam": torch.optim.Adam,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
    "adamw": torch.optim.AdamW
}


class PositionalEncoding(nn.Module):
    """Inject some information about the relative or absolute position of the tokens
    in the sequence. The positional encodings have the same dimension as
    the embeddings, so that the two can be summed. Here, we use sine and cosine
    functions of different frequencies.
    Arguments:
        d_model: dimension of the model
        max_len: maximum length of the input sequences, can also be exactly the length of the input sequences
    Returns:
        A tensor of shape (max_len, 1, d_model) containing the sum of the positional encodings and the input embeddings.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # initialize positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        # compute the positional encodings once in log space
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # compute 1/lambda, with lambda the wavelengths, the largest wavelength is max_len
        div_term = torch.arange(1, d_model+1, 2).float()/(d_model+1) * max_len  
        # to create sin(x/lambda) and cos(x/lambda)
        pe[:, 0::2] = torch.sin(position*np.pi / div_term)
        pe[:, 1::2] = torch.cos(position*np.pi / div_term)
        pe = pe.unsqueeze(1)  # Shape (max_len, 1, d_model)
        self.register_buffer('pe', pe) # register as buffer so it's saved and moved to GPU with the model

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x

# build a self attention layer 
class SelfAttention(nn.Module):

    def __init__(self, in_channels, embed_dim, num_heads, positional_encoding = True, activation_func = 'relu', dropout=0.1):
        '''
        Self-attention layer with optional positional encoding.
        Args:
            in_channels (int): Number of input channels.
            embed_dim (int): Dimension of the embedding space for key, query, and value.
            num_heads (int): Number of attention heads. Note that embed_dim will be split across num_heads (i.e. each head will have dimension embed_dim // num_heads).
            positional_encoding (bool): Whether to use positional encoding.
            activation_func (str): Activation function to use after attention.
            dropout (float): Dropout rate for attention weights.
        Returns:
            Output tensor of shape (batch_size, embed_dim, seq_len).
        '''
        super(SelfAttention, self).__init__()
        # Embedding for key, query, and value, all in one convolution, multiplying by 3 for key, query, value
        # and multiplying by num_heads to have separate projections for each head
        self.embed_conv = nn.Conv1d(in_channels=in_channels, out_channels=embed_dim*3*num_heads, kernel_size=1)
        # Multi-head attention layer from PyTorch
        self.multihead_attn = nn.MultiheadAttention(embed_dim*num_heads, num_heads, dropout=dropout)
        # Post-attention processing convolution layer to mix the heads
        self.after_conv = nn.Conv1d(embed_dim*num_heads, embed_dim, kernel_size=1)
        self.norm = nn.BatchNorm1d(embed_dim)
        self.activation = activation_dict[activation_func]()
        self.positional_encoding = positional_encoding
        if positional_encoding:
            self.pos_encoder = PositionalEncoding(embed_dim, dropout)

    def forward(self, x):
        query, key, value = torch.chunk(self.embed_conv(x), 3, dim=1)
        query = query.permute(2, 0, 1)  # Needs x shape: (seq_len, batch_size, embed_dim)
        key = key.permute(2, 0, 1)  # Needs x shape: (seq_len, batch_size, embed_dim)
        value = value.permute(2, 0, 1)  # Needs x shape: (seq_len, batch_size, embed_dim)
        if self.positional_encoding:
            query = self.pos_encoder(query)
            key = self.pos_encoder(key)
        attn_output, _ = self.multihead_attn(query, key, value)
        attn_output = attn_output.permute(1, 2, 0)  # Back to (batch_size, embed_dim, seq_len)
        x = self.after_conv(attn_output) + x  # Residual connection
        x = self.norm(x)
        x = self.activation(x)
        return x

class SoftmaxPool1d(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        '''
        Softmax-based pooling layer for 1D inputs.
        Args:
            kernel_size (int): Size of the pooling window.
            stride (int, optional): Stride of the pooling window. If None, defaults to kernel_size.
            padding (int, optional): Amount of zero-padding to add to both sides of the input.
        '''
        super(SoftmaxPool1d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x):
        x_unfolded = F.unfold(x.unsqueeze(-1), kernel_size=(self.kernel_size, 1), stride=(self.stride, 1), padding=(self.padding, 0))
        x_unfolded = x_unfolded.view(x.size(0), x.size(1), self.kernel_size, -1)
        weights = F.softmax(x_unfolded, dim=2)
        pooled = torch.sum(weights * x_unfolded, dim=2)
        return pooled


###
### Exercise: Build convolutional tower with residual connections, and potential pooling afterwards that can be reused in different models
###

class multiKernelConv1d(nn.Module):
    ''' 
    1D convolutional layer with multiple kernel sizes in parallel.
    Arguments:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_sizes: list of kernel sizes to use
    Returns:
        Output tensor of shape (batch_size, out_channels*len(kernel_sizes), seq_len)
    '''
    def __init__(self, in_channels, out_channels, kernel_sizes = [7, 11, 15], activation_func = 'relu'):
        super(multiKernelConv1d, self).__init__()
        self.convs = nn.ModuleList()
        for kernel_size in kernel_sizes:
            padding = kernel_size // 2 # Needed to keep the same size
            conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, padding_mode='zeros')
            self.convs.append(conv)

    def forward(self, x):
        conv_outputs = []
        for conv in self.convs:
            conv_out = conv(x)
            conv_outputs.append(conv_out)
        # Concatenate along the channel dimension
        x = torch.cat(conv_outputs, dim=1)
        return x
    
class bidirectionalConv1d(nn.Module):
    ''' 
    Bidirectional 1D convolutional layer that processes the input in both forward and reverse strand directions.
    Arguments:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_size: size of the convolutional kernel, or list of kernel sizes for multi-kernel convolution
        pooling_function: pooling function to use ('max' or 'avg')
    Returns:
        Output tensor of shape (batch_size, out_channels, seq_len)
    '''
    def __init__(self, in_channels, out_channels, kernel_size = 11, pooling_function = 'max'):
        super(bidirectionalConv1d, self).__init__()
        padding = kernel_size // 2 # Needed to keep the same size
        if isinstance(kernel_size, list):
            self.conv = multiKernelConv1d(in_channels, out_channels // len(kernel_size), kernel_sizes=kernel_size)
        else:
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, padding_mode='zeros')
        if pooling_function == 'max':
            self.pool = nn.MaxPool1d(kernel_size=2)
        elif pooling_function == 'avg':
            self.pool = nn.AvgPool1d(kernel_size=2)
        else:
            raise ValueError("pooling_function must be 'max' or 'avg'")
    def forward(self, x):
        # Forward strand
        x_fwd = self.conv(x)
        # Reverse strand: reverse the sequence dimension
        x_rev = torch.flip(x, dims=[1,2]) # Flip the 5' to 3' direction (2), 
        # and also the channel dimension (1), i.e. A<->T, C<->G, only works for one-hot encoded DNA in ACGT order

        x_rev = self.conv(x_rev)
        x_rev = torch.flip(x_rev, dims=[1,2]) # Flip back to original order
        # Combine concatenate both strands
        x = torch.stack((x_fwd, x_rev), dim=1)  # shape (batch_size, 2, out_channels, seq_len)
        # Get last dimension as the strands to apply self.pool on it
        x = x.permute(0, 2, 3, 1)  # shape (batch_size, out_channels, seq_len, 2)
        # Apply pooling
        x = self.pool(x)
        # return to original shape
        x = x.permute(0, 3, 1, 2).squeeze(1)  # shape (batch_size, out_channels, seq_len)
        return x


# Define the CNN model
class seqtofuncCNN(pl.LightningModule): # inherit from LightningModule
    '''
    Convolutional Neural Network for sequence to function prediction.
    This is a flexible but large architecture that allows for multiple convolutional layers, dilated convolutional layers, pooling layers, and transformer layers.
    The output can either be a position-wise output (same length as input sequence), or a single output per sequence (using a prediction head).
    Arguments:
    ----------
    input_channels: int, number of input channels (e.g. 4 for one-hot encoded DNA)
    output_dim: int, number of output dimensions (e.g. 1 for single task model, or number of tasks)
    activation_func: str, activation function to use in convolutional layers
    convlayers: int, number of additional convolutional layers after initial conv
    nd_conv1: int, number of kernels in additional convolutional layers
    convkernel_size: int, kernel size for additional convolutional layers
    conv_residuals_after: int, add residual connections after this many conv layers
    dilated_conv_layers: int, number of dilated convolutional layers
    nd_convdil: int, number of kernels in dilated convolutional layers
    dilconvkernel_size: int, kernel size for dilated convolutional layers
    dilated_conv_residuals_after: int, add residual connections after this many dilated conv layers
    poolconvlayers: int, number of pooling convolutional layers
    nd_poolconv: int, number of kernels in pooling convolutional layers
    poolconvkernel_size: int, kernel size for pooling convolutional layers
    pool_size: int, pooling size for pooling layers
    pool_type: str, type of pooling ('max' or 'avg')
    transformer_layers: int, number of transformer encoder layers
    transformer_nhead: int, number of attention heads in transformer layers
    transformer_dim_feedforward: int, feedforward dimension in transformer layers
    transformer_dropout: float, dropout rate in transformer layers
    head_type: str, type of prediction head ('flatten', 'global_avg', 'deconv')
    head_width: int, width of the prediction head (kernel size for deconv, length for flatten/global_avg)
    head_depth: int, number of layers in the prediction head
    nd_head: int, number of kernels in the prediction head layers
    loss_func: str, loss function to use during training
    val_loss_func: str, loss function to use during validation
    learning_rate: float, learning rate for optimizer
    optimizer: str, optimizer to use ('adam', 'sgd', etc.)
    use_scheduler: bool, whether to use a learning rate scheduler
    scheduler_type: str, type of scheduler ('cosine', 'step', etc.)
    warmup_epochs: int, number of warmup epochs for scheduler
    total_epochs: int, total number of epochs for scheduler
    **kwargs: additional keyword arguments
    '''
    def __init__(self, input_channels, output_dim, output_length = None, # define input and output dimensions
                 nd_conv0 = 256, kernel_size = 19, bidirectional = False, # parameters for initial convolution
                 keep_size_padding = True, activation_func = 'relu', # general parameters for conv layers
                 # work with three slightly types of pooling layers
                 convlayers = 2, nd_conv1 = None, convkernel_size = 11, conv_residuals_after = None, conv_residuals = False, # parameters for additional conv layers,
                 dilated_conv_layers = 0, nd_convdil = None, dilconvkernel_size = 7, dilated_conv_residuals_after = None, dilated_conv_residuals = False, # parameters for dilated conv layers
                 poolconvlayers = 0, nd_poolconv = None, poolconvkernel_size = 11, pool_size = 2, pool_type = 'max', # parameters for pooling conv layers
                 transformer_layers = 0, transformer_nhead = 4, transformer_dim_feedforward = 256, transformer_dropout=0.1, # parameters for transformer layers
                 # output head parameters
                 out_activation_func = 'none', # activation function for output layer
                 head_type = None, head_width = 1, head_depth = 3, nd_head = None, head_dropout = 0.1, # parameters for predictions head, if head_type == 'flatten', then flatten the conv output
                 #, if head_type == 'global_avg', then global average pool the conv output, if head_type == 'deconv' then use deconvolutional head
                 # if head_type != 'deconv' head_width is the length of the tensor given to the head (compute yourself based on conv and input sequence size)
                 loss_func = 'mse', val_loss_func = None, learning_rate=1e-3, optimizer = 'adam', 
                 use_scheduler = True, scheduler_type = 'linear', warmup_epochs = 5, total_epochs = 100,
                 **kwargs # additional keyword arguments
                 ):
        
        super(seqtofuncCNN, self).__init__()
        self.save_hyperparameters() # saves hyperparameters to self.hparams

        self.input_channels = input_channels
        self.output_dim = output_dim
        self.output_length = output_length # only used for deconv head, if None, output length depends on pooling and input size
        # If defined with deconv head it uses the central part of the output to match output_length
        
        # Initial convolution parameters
        self.nd_conv0 = nd_conv0
        self.kernel_size = kernel_size
        self.activation_func = activation_func
        self.keep_size_padding = keep_size_padding
        self.bidirectional = bidirectional # determines if scanning should also be performed on reverse strand and pooled over positions
        # see above for bidirectionalConv1d class

        # This subsequent convolutional layer mixes the locally detected patterns from the first layer
        self.convlayers = convlayers
        self.conv_residuals_after = conv_residuals_after # Tells after how many conv layers to add residual connections
        self.conv_residuals = conv_residuals
        # You can then add dilated convolutional layers to learn long-range dependencies
        self.dilated_conv_layers = dilated_conv_layers
        self.dilated_conv_residuals_after = dilated_conv_residuals_after
        self.dilated_conv_residuals = dilated_conv_residuals
        
        # Poolconv layers to reduce size since they come with pooling after the convolution
        self.poolconvlayers = poolconvlayers
        self.poolconvkernel_size = poolconvkernel_size
        self.pool_size = pool_size
        self.pool_type = pool_type
        
        # Transformer layers to learn even longer-range dependencies
        self.transformer_layers = transformer_layers
        self.transformer_nhead = transformer_nhead
        self.transformer_dim_feedforward = transformer_dim_feedforward
        self.transformer_dropout = transformer_dropout

        # Potentially add a poolconv layer before the head to reduce size further after long range layers

        # Prediction head parameters
        # deconv head currently uses regular convolutions to keep the length the same as the input size but return a predicted value for each position
        # flatten head flattens the conv output and uses fully connected layers to predict a single output per sequence per task
        # global_avg head uses global average pooling to reduce the conv output to a fixed size and then uses fully flatten and connected layers to predict a single output per sequence per task
        if head_type is None: # default to deconv head
            head_type = 'deconv'
        self.head_type = head_type
        self.head_width = head_width # for deconv head its the kernel size, for flatten/global_avg its the length of the tensor given to the head
        self.head_depth = head_depth # number of layers in the prediction head
        self.head_dropout = head_dropout # dropout rate in the prediction head
        
        self.loss_func = loss_func
        self.val_loss_func = val_loss_func
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.sgd_momentum = sgd_momentum = kwargs.get('sgd_momentum', 0.9) # momentum for SGD optimizer
        # Momemtum not used for other optimizers
        # Momentum is a hyperparameter that helps accelerate SGD in the relevant direction and dampens oscillations.
        # It basically adds a fraction of the previous update vector to the current update vector to smooth out the updates.
        
        # Scheduler parameters
        self.use_scheduler = use_scheduler
        self.scheduler_type = scheduler_type
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        
        # Store additional keyword arguments
        self.kwargs = kwargs
        
        # To collect losses during training for quick visualization after training
        self.train_losses = []
        self.val_losses = []

        # Determine default channel sizes if not provided, but others were provided
        if self.convlayers > 0:
            if nd_conv1 is None:
                self.nd_conv1 = nd_conv0       
            else:  
                self.nd_conv1 = nd_conv1
        
        if self.dilated_conv_layers > 0:
            if nd_convdil is None:
                if self.convlayers > 0:
                    self.nd_convdil = self.nd_conv1
                else:
                    self.nd_convdil = self.nd_conv0
            else:
                self.nd_convdil = nd_convdil
        
        if self.poolconvlayers > 0:
            if nd_poolconv is None:
                if self.dilated_conv_layers > 0:
                    self.nd_poolconv = self.nd_convdil
                elif self.convlayers > 0:
                    self.nd_poolconv = self.nd_conv1
                else:
                    self.nd_poolconv = self.nd_conv0
            else:
                self.nd_poolconv = nd_poolconv

        if self.head_depth > 0:
            if nd_head is None:
                if self.dilated_conv_layers > 0:
                    self.nd_head = self.nd_convdil
                elif self.convlayers > 0:
                    self.nd_head = self.nd_conv1
                else:
                    self.nd_head = self.nd_conv0
            else:
                self.nd_head = nd_head
        
        
        # initial convolution that learns directly from the patterns in the input data
        if self.bidirectional:
            self.conv0 = bidirectionalConv1d(self.input_channels, self.nd_conv0, kernel_size=self.kernel_size, pooling_function = 'max')
        else:
            self.conv0 = nn.Conv1d(self.input_channels, self.nd_conv0, kernel_size=self.kernel_size, padding='same', padding_mode='zeros')
        # Don't use batchnorm here. 
        self.activation0 = activation_dict[activation_func]() # initialize activation function
        # !!! We need separate torch modules for each layer to register parameters correctly, so we use activation_dict to get the correct activation function class
        # and then instantiate it here.

        # Add additional convolutional layers that combine the local signal from the first layers
        if self.convlayers > 0:
            self.convs = nn.ModuleDict()
            if conv_residuals_after is not None:
                # Add residual connections to the convolutional layers
                self.resconvs = nn.ModuleDict()
            for i in range(self.convlayers):
                if i == 0:
                    in_channels = self.nd_conv0
                else:
                    in_channels = self.nd_conv1
                self.convs[f'conv_{i}'] = nn.Conv1d(in_channels, self.nd_conv1, kernel_size=convkernel_size, padding='same', padding_mode='zeros')
                self.convs[f'batchnorm_{i}'] = nn.BatchNorm1d(self.nd_conv1) # add batchnorm after conv to stabilize training !!!
                self.convs[f'activation_{i}'] = activation_dict[activation_func]()
                if conv_residuals_after is not None:
                    if i % conv_residuals_after == 0:
                        # convolution of size 1 mixes the input to fit the output channels
                        if self.conv_residuals or in_channels != self.nd_conv1:
                            self.resconvs[f'resconv_{i}'] = nn.Conv1d(in_channels, self.nd_conv1, kernel_size=1, padding='same', padding_mode='zeros')
                        else:
                            self.resconvs[f'resconv_{i}'] = nn.Identity()
        # Add dilated convolutional layers to learn long-range dependencies
        if self.dilated_conv_layers > 0:
            self.dilated_convs = nn.ModuleDict()
            if dilated_conv_residuals_after is not None:
                self.dilated_resconvs = nn.ModuleDict()
            for i in range(self.dilated_conv_layers):
                if i == 0:
                    if self.convlayers > 0:
                        in_channels = self.nd_conv1
                    else:
                        in_channels = self.nd_conv0
                else:
                    in_channels = self.nd_convdil
                self.dilated_convs[f'dilated_conv_{i}'] = nn.Conv1d(in_channels, self.nd_convdil, kernel_size=dilconvkernel_size, padding='same', dilation=2**i, padding_mode='zeros')
                self.dilated_convs[f'batchnorm_{i}'] = nn.BatchNorm1d(self.nd_convdil)
                self.dilated_convs[f'activation_{i}'] = activation_dict[activation_func]()
                if dilated_conv_residuals_after is not None:
                    if i % dilated_conv_residuals_after == 0:
                        if self.dilated_conv_residuals or in_channels != self.nd_convdil:
                            self.dilated_resconvs[f'dilated_resconv_{i}'] = nn.Conv1d(in_channels, self.nd_convdil, kernel_size=1, padding='same', padding_mode='zeros')
                        else:
                            self.dilated_resconvs[f'dilated_resconv_{i}'] = nn.Identity()

        # Add pooling convolutional layers to reduce size
        if self.poolconvlayers > 0:
            self.poolconvs = nn.ModuleDict()
            for i in range(self.poolconvlayers):
                if i == 0:
                    if self.dilated_conv_layers > 0:
                        in_channels = self.nd_convdil
                    elif self.convlayers > 0:
                        in_channels = self.nd_conv1
                    else:
                        in_channels = self.nd_conv0
                else:
                    in_channels = self.nd_poolconv
                self.poolconvs[f'poolconv_{i}'] = nn.Conv1d(in_channels, self.nd_poolconv, kernel_size=poolconvkernel_size, padding='same', padding_mode='zeros')
                self.poolconvs[f'batchnorm_{i}'] = nn.BatchNorm1d(self.nd_poolconv)
                self.poolconvs[f'activation_{i}'] = activation_dict[activation_func]()
                if pool_type == 'max':
                    self.poolconvs[f'pool_{i}'] = nn.MaxPool1d(kernel_size=pool_size)
                elif pool_type == 'avg':
                    self.poolconvs[f'pool_{i}'] = nn.AvgPool1d(kernel_size=pool_size)
                elif pool_type == 'softmax':
                    self.poolconvs[f'pool_{i}'] = SoftmaxPool1d(kernel_size=pool_size)
                else:
                    raise ValueError("pool_type must be 'max' or 'avg'")

        # Add a transformer encoder here
        if self.transformer_layers > 0:
            # build the transformer encoder layers with SelfAttention layers
            self.transformers = nn.ModuleDict()
            for i in range(self.transformer_layers):
                if i == 0:
                    if self.poolconvlayers > 0:
                        in_channels = self.nd_poolconv
                    elif self.dilated_conv_layers > 0:
                        in_channels = self.nd_convdil
                    elif self.convlayers > 0:
                        in_channels = self.nd_conv1
                    else:
                        in_channels = self.nd_conv0
                else:
                    in_channels = self.transformer_dim_feedforward
                self.transformers[f'transformer_{i}'] = SelfAttention(in_channels=in_channels, embed_dim=self.transformer_dim_feedforward, num_heads=self.transformer_nhead, positional_encoding=True,  activation_func=activation_func, dropout=self.transformer_dropout)

        # Define the prediction head
        # If there is only a single output to predict for a sequence for each task, not a position-wise output, or a window-wise output
        # Flatten the sequence representation and use fully connected layers to predict the output
        self.pred_head = nn.ModuleDict()
        if head_type == 'flatten':
            self.pred_head['flatten'] = nn.Flatten()
            out_features = self.head_width
            if head_depth > 0:
                for i in range(head_depth):
                    if i == 0:
                        in_features = self.head_width
                    else:
                        in_features = self.nd_head
                    self.pred_head[f'fc_{i}'] = nn.Linear(in_features, self.nd_head)
                    self.pred_head[f'batchnorm_{i}'] = nn.BatchNorm1d(self.nd_head)
                    self.pred_head[f'activation_{i}'] = activation_dict[activation_func]()
                    self.pred_head[f'dropout_{i}'] = nn.Dropout(self.head_dropout)
                    out_features = self.nd_head
            self.pred_head['head'] = nn.Linear(out_features , self.output_dim)
            self.pred_head['out_activation'] = activation_dict[out_activation_func]()
        
        # Alternatively, one can use global average pooling to reduce the sequence representation to a fixed size
        elif head_type == 'global_avg':
            self.pred_head['global_avg'] = nn.AdaptiveAvgPool1d(self.head_width)
            self.pred_head['flatten'] = nn.Flatten(start_dim=-2)
            if self.poolconvlayers > 0:
                last_conv_size = self.nd_poolconv
            elif self.dilated_conv_layers > 0:
                last_conv_size = self.nd_convdil
            elif self.convlayers > 0:
                last_conv_size = self.nd_conv1
            else:
                last_conv_size = self.nd_conv0
            out_features = self.head_width * last_conv_size
            if head_depth > 0:
                for i in range(head_depth):
                    if i == 0:
                        in_features = self.head_width * last_conv_size
                    else:
                        in_features = self.nd_head
                    self.pred_head[f'fc_{i}'] = nn.Linear(in_features, self.nd_head)
                    self.pred_head[f'batchnorm_{i}'] = nn.BatchNorm1d(self.nd_head)
                    self.pred_head[f'activation_{i}'] = activation_dict[activation_func]()
                    self.pred_head[f'dropout_{i}'] = nn.Dropout(self.head_dropout)
                    out_features = self.nd_head
            self.pred_head['head'] = nn.Linear(out_features , self.output_dim)
            self.pred_head['out_activation'] = activation_dict[out_activation_func]()

        # Add a deconvolutional head to keep the output to the original size
        elif head_type is None or head_type == 'deconv':
            if head_depth > 0:
                for i in range(head_depth):
                    if i == 0:
                        if self.poolconvlayers > 0:
                            in_channels = self.nd_poolconv
                        elif self.dilated_conv_layers > 0:
                            in_channels = self.nd_convdil
                        elif self.convlayers > 0:
                            in_channels = self.nd_conv1
                        else:
                            in_channels = self.nd_conv0
                    else: 
                        in_channels = self.nd_head
                    
                    self.pred_head[f'deconv_{i}'] = nn.Conv1d(in_channels, self.nd_head, kernel_size=head_width, padding='same', padding_mode='zeros')
                    self.pred_head[f'batchnorm_{i}'] = nn.BatchNorm1d(self.nd_head)
                    self.pred_head[f'activation_{i}'] = activation_dict[activation_func]()
                    self.pred_head[f'dropout_{i}'] = nn.Dropout(self.head_dropout)
            
            if head_depth > 0: 
                in_channels = self.nd_head
            elif self.poolconvlayers > 0:
                in_channels = self.nd_poolconv
            elif self.dilated_conv_layers > 0:
                in_channels = self.nd_convdil
            elif self.convlayers > 0:
                in_channels = self.nd_conv1
            else:
                in_channels = self.nd_conv0
            self.pred_head['head'] = nn.Conv1d(in_channels, output_dim, kernel_size=head_width, padding='same', padding_mode='zeros')
            self.pred_head['out_activation'] = activation_dict[out_activation_func]()
        
        # training parameters
        if loss_func not in loss_dict:
            raise ValueError(f"Invalid loss function. Choose from: {list(loss_dict.keys())}")
        if val_loss_func is None:
            val_loss_func = loss_func
        if val_loss_func not in loss_dict:
            raise ValueError(f"Invalid validation loss function. Choose from: {list(loss_dict.keys())}")    
        self.loss_func = loss_dict[loss_func]()
        self.learning_rate = learning_rate
        self.val_loss_func = loss_dict[val_loss_func]()
        if optimizer not in optimizer_dict:
            raise ValueError(f"Invalid optimizer. Choose from: {list(optimizer_dict.keys())}")
        
        self.optimizer = optimizer
        self.sgd_momentum = sgd_momentum

    def forward(self, x, return_embeddings=False, verbose=False):
        # Initial convolution
        x = self.conv0(x)
        if verbose:
            print(f'After conv0: {x.shape}')       
        x = self.activation0(x)
        # Additional convolutional layers
        if self.convlayers > 0:
            for i in range(self.convlayers):
                if self.conv_residuals_after is not None:
                    if i != 0 and i % self.conv_residuals_after == 0:
                        x = x + res # add residual connection
                    if i % self.conv_residuals_after == 0:
                        res = self.resconvs[f'resconv_{i}'](x) # save residual for next addition
                x = self.convs[f'conv_{i}'](x)
                x = self.convs[f'batchnorm_{i}'](x)
                if verbose:
                    print(f'After conv layer {i}: {x.shape}')       
                x = self.convs[f'activation_{i}'](x)
        # Dilated convolutional layers
        if self.dilated_conv_layers > 0:
            for i in range(self.dilated_conv_layers):
                if self.dilated_conv_residuals_after is not None:
                    if i != 0 and i % self.dilated_conv_residuals_after == 0:
                        x = x + res
                    if i % self.dilated_conv_residuals_after == 0:
                        res = self.dilated_resconvs[f'dilated_resconv_{i}'](x)
                x = self.dilated_convs[f'dilated_conv_{i}'](x)
                if verbose:
                    print(f'After dilated conv layer {i}: {x.shape}')
                x = self.dilated_convs[f'batchnorm_{i}'](x)
                x = self.dilated_convs[f'activation_{i}'](x)
        # Pooling convolutional layers
        if self.poolconvlayers > 0:
            for i in range(self.poolconvlayers):
                x = self.poolconvs[f'poolconv_{i}'](x)
                x = self.poolconvs[f'batchnorm_{i}'](x)
                x = self.poolconvs[f'activation_{i}'](x)
                x = self.poolconvs[f'pool_{i}'](x)
            if verbose:
                print(f'After pool conv layer {i}: {x.shape}')       
        
        if self.transformer_layers > 0:
            for i in range(self.transformer_layers):
                x = self.transformers[f'transformer_{i}'](x)
                if verbose:
                    print(f'After transformer layer {i}: {x.shape}')

        # Prediction head
        if self.head_type == 'flatten' or self.head_type == 'global_avg':
            # this flattens the conv output and uses fully connected layers
            # The length of the activation given to the head must be specified by head_width
            # We should not make this larger than dim_embedding * length < 3000 to avoid too many parameters
            for i in range(self.head_depth):
                if i == 0 and self.head_type == 'global_avg':
                    x = self.pred_head['global_avg'](x)
                    if verbose:
                        print(f'After global avg pool: {x.shape}')
                if i == 0:
                    x = self.pred_head['flatten'](x)
                    if verbose:
                        print(f'After flatten: {x.shape}')
                x = self.pred_head[f'fc_{i}'](x)
                x = self.pred_head[f'batchnorm_{i}'](x)
                x = self.pred_head[f'activation_{i}'](x)
                x = self.pred_head[f'dropout_{i}'](x)
                if verbose:
                    print(f'After fc_{i}: {x.shape}')

            if return_embeddings:
                return x
            if verbose:
                print(f'Before final head: {x.shape}')
       
            x = self.pred_head['head'](x)
            if verbose:
                print(f'After final head: {x.shape}')

            x = self.pred_head['out_activation'](x)
            if verbose:
                print(f'Final: {x.shape}')

        
        # Deconvolutional head
        # Deconvolutional head is used when you want position-wise output, or window-wise output
        elif self.head_type is None or self.head_type == 'deconv':
            for i in range(self.head_depth):
                x = self.pred_head[f'deconv_{i}'](x)
                x = self.pred_head[f'batchnorm_{i}'](x)
                x = self.pred_head[f'activation_{i}'](x)
                x = self.pred_head[f'dropout_{i}'](x)
            if return_embeddings:
                # Transpose to have (batch_size, seq_len, channels), so that each position has its embedding
                return x.transpose(-1,-2)
            if verbose:
                print(f'Before final head: {x.shape}')
            x = self.pred_head['head'](x)
            x = self.pred_head['out_activation'](x)
            if verbose:
                print(f'After final head: {x.shape}')
            # adjust output length if specified
            if self.output_length is not None:
                current_length = x.size(-1)
                if current_length > self.output_length:
                    start = (current_length - self.output_length) // 2
                    end = start + self.output_length
                    if verbose:
                        print(f'Adjusting output length from {current_length} to {self.output_length}, taking indices {start}:{end}')
                    x = x[:, :, start:end]
                elif current_length < self.output_length:
                    raise ValueError("Current output length is smaller than desired output_length.")
        return x

    def training_step(self, batch, batch_idx):
        # Manual warmup for plateau scheduler (since SequentialLR doesn't support ReduceLROnPlateau)
        if self.use_scheduler and self.scheduler_type == 'plateau' and self.warmup_epochs > 0:
            if self.current_epoch < self.warmup_epochs:
                warmup_factor = 0.1 + (1.0 - 0.1) * (self.current_epoch / self.warmup_epochs)
                for param_group in self.optimizers().param_groups:
                    param_group['lr'] = self.learning_rate * warmup_factor
        x, y = batch
        y_hat = self(x)
        loss = self.loss_func(y_hat, y)
        self.log("train_loss", loss, on_epoch=True, on_step=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.val_loss_func(y_hat, y)
        self.log("val_loss", loss, on_epoch=True, on_step=False, prog_bar=True)
        val_train_loss = self.loss_func(y_hat, y)
        self.log("val_train_loss", val_train_loss, on_epoch=True, on_step=False, prog_bar=True)

    def on_train_epoch_end(self):
        # Collect training loss at the end of each epoch
        if 'train_loss' in self.trainer.callback_metrics:
            self.train_losses.append(self.trainer.callback_metrics.get('train_loss').item())
    
    def on_validation_epoch_end(self):
        # Collect validation loss at the end of each epoch
        if 'val_loss' in self.trainer.callback_metrics:
            self.val_losses.append(self.trainer.callback_metrics.get('val_loss').item())
    
    def configure_optimizers(self):
        if self.optimizer == "sgd":
            optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.sgd_momentum)
        else:
            optimizer = optimizer_dict[self.optimizer](self.parameters(), lr=self.learning_rate)
        
        if not self.use_scheduler:
            return optimizer
        
        # Configure scheduler with warmup
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, ReduceLROnPlateau, SequentialLR
        
        if self.scheduler_type == 'cosine':
            # Cosine annealing scheduler
            scheduler = CosineAnnealingLR(optimizer, T_max=self.total_epochs - self.warmup_epochs)
            if self.warmup_epochs > 0:
                warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=self.warmup_epochs)
                scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, scheduler], 
                                        milestones=[self.warmup_epochs])
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                }
            }
        
        elif self.scheduler_type == 'plateau':
            # ReduceLROnPlateau cannot be combined with SequentialLR
            # We'll use a custom approach: manually handle warmup in training_step
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "interval": "epoch",
                    "frequency": 1,
                }
            }
        
        elif self.scheduler_type == 'linear':
            # Linear decay scheduler
            scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=self.total_epochs - self.warmup_epochs)
            if self.warmup_epochs > 0:
                warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=self.warmup_epochs)
                scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, scheduler], 
                                        milestones=[self.warmup_epochs])
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                }
            }
        
        else:
            raise ValueError(f"Invalid scheduler_type: {self.scheduler_type}. Choose from: ['cosine', 'plateau', 'linear']")


# Function to perform batched predictions
def batched_predictions(model, dataloader, device="cuda" if torch.cuda.is_available() else "cpu",
                        return_model_to_cpu = True):
    '''Generate predictions in batches using the provided model and dataloader.
    Arguments:
    ----------
    model: PyTorch model to use for predictions
    dataloader: DataLoader providing the data in batches
    device: device to run the model on ('cuda' or 'cpu')
    return_model_to_cpu: bool, whether to return the model to cpu after prediction
    Returns:
    ----------
    Tensor of predictions
    '''
    model.eval()
    model.to(device)
    # set dataloader to not shuffle
    dataloader.shuffle = False
    predictions = []
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            preds = model(x)
            predictions.append(preds.cpu())
    
    if return_model_to_cpu:
        model.to('cpu')
    return torch.cat(predictions, dim=0)

def batched_predictions_numpy(model, data, batch_size=64, device="cuda" if torch.cuda.is_available() else "cpu",
                              return_model_to_cpu = True):
    '''Generate predictions in batches using the provided model and numpy data.
    Works also for torch tensors.
    puts data into a DataLoader internally.
    Returns model back to cpu after prediction.'''
    model.eval()
    model.to(device)
    dataset = TensorDataset(torch.tensor(data, dtype=torch.float32))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    predictions = []
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            preds = model(x)
            predictions.append(preds.cpu())
    if return_model_to_cpu:
        model.to('cpu')
    return torch.cat(predictions, dim=0).numpy()

