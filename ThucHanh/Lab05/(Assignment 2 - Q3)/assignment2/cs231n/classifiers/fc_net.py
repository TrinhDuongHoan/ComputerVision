import numpy as np
from cs231n.layers import *
from cs231n.layer_utils import *

class FullyConnectedNet(object):
    def __init__(self, hidden_dims, input_dim=3 * 32 * 32, num_classes=10,
                 dropout_keep_ratio=1, normalization=None, reg=0.0,
                 weight_scale=1e-2, dtype=np.float32, seed=None):
        
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        # --- Khởi tạo Parameters ---
        dims = [input_dim] + hidden_dims + [num_classes]
        
        for i in range(1, self.num_layers + 1):
            self.params[f'W{i}'] = np.random.normal(0, weight_scale, (dims[i-1], dims[i]))
            self.params[f'b{i}'] = np.zeros(dims[i])
            
            # Khởi tạo gamma, beta cho các hidden layers (cho cả Batch Norm và Layer Norm)
            if self.normalization in ['batchnorm', 'layernorm'] and i < self.num_layers:
                self.params[f'gamma{i}'] = np.ones(dims[i])
                self.params[f'beta{i}'] = np.zeros(dims[i])

        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None: self.dropout_param["seed"] = seed

        # Khởi tạo parameters truyền vào cho normalization
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for _ in range(self.num_layers - 1)]
        elif self.normalization == "layernorm":
            self.bn_params = [{} for _ in range(self.num_layers - 1)] 
            
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode

        scores = None
        caches = {}
        current_input = X
        
        # --- Forward Pass ---
        for i in range(1, self.num_layers):
            w = self.params[f'W{i}']
            b = self.params[f'b{i}']
            
            # 1. Affine
            fc_out, fc_cache = affine_forward(current_input, w, b)
            
            # 2. Normalization (BatchNorm hoặc LayerNorm)
            if self.normalization == 'batchnorm':
                gamma, beta = self.params[f'gamma{i}'], self.params[f'beta{i}']
                norm_out, norm_cache = batchnorm_forward(fc_out, gamma, beta, self.bn_params[i-1])
            elif self.normalization == 'layernorm':
                gamma, beta = self.params[f'gamma{i}'], self.params[f'beta{i}']
                norm_out, norm_cache = layernorm_forward(fc_out, gamma, beta, self.bn_params[i-1])
            else:
                norm_out = fc_out
                norm_cache = None
                
            # 3. ReLU
            relu_out, relu_cache = relu_forward(norm_out)
            
            # 4. Dropout
            if self.use_dropout:
                drop_out, drop_cache = dropout_forward(relu_out, self.dropout_param)
            else:
                drop_out = relu_out
                drop_cache = None
                
            current_input = drop_out
            
            # Cập nhật cache để lưu thêm drop_cache
            caches[i] = (fc_cache, norm_cache, relu_cache, drop_cache)

        # Layer cuối cùng (chỉ dùng Affine, không dùng Norm/ReLU/Dropout)
        w_last = self.params[f'W{self.num_layers}']
        b_last = self.params[f'b{self.num_layers}']
        scores, last_cache = affine_forward(current_input, w_last, b_last)
        caches[self.num_layers] = last_cache

        if mode == "test":
            return scores

        # --- Backward Pass ---
        loss, grads = 0.0, {}
        loss, dscores = softmax_loss(scores, y)

        # Cộng dồn L2 Regularization vào loss
        for i in range(1, self.num_layers + 1):
            loss += 0.5 * self.reg * np.sum(self.params[f'W{i}']**2)

        # Backprop layer cuối
        dout, dw_last, db_last = affine_backward(dscores, caches[self.num_layers])
        grads[f'W{self.num_layers}'] = dw_last + self.reg * self.params[f'W{self.num_layers}']
        grads[f'b{self.num_layers}'] = db_last

        # Backprop các hidden layers
        for i in range(self.num_layers - 1, 0, -1):
            # Lấy thêm drop_cache ra từ tuple
            fc_cache, norm_cache, relu_cache, drop_cache = caches[i]
            
            # 1. Backprop Dropout (đi ngược từ trên xuống)
            if self.use_dropout:
                dout = dropout_backward(dout, drop_cache)
                
            # 2. Backprop ReLU
            dout = relu_backward(dout, relu_cache)
            
            # 3. Backprop Normalization
            if self.normalization == 'batchnorm':
                dout, dgamma, dbeta = batchnorm_backward(dout, norm_cache)
                grads[f'gamma{i}'] = dgamma
                grads[f'beta{i}'] = dbeta
            elif self.normalization == 'layernorm':
                dout, dgamma, dbeta = layernorm_backward(dout, norm_cache)
                grads[f'gamma{i}'] = dgamma
                grads[f'beta{i}'] = dbeta
            
            # 4. Backprop Affine
            dout, dw, db = affine_backward(dout, fc_cache)
            grads[f'W{i}'] = dw + self.reg * self.params[f'W{i}']
            grads[f'b{i}'] = db

        return loss, grads