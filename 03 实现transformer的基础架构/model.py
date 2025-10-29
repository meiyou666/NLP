import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy


class MultiheadAttention(nn.Module):
    """
    多头注意力机制
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        dropout: dropout 概率
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiheadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # Q, K, V 的线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # 输出的线性变换
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(self, query, key, value, mask=None):
        """
        参数:
            query: (batch_size, seq_len_q, d_model)
            key: (batch_size, seq_len_k, d_model)
            value: (batch_size, seq_len_v, d_model)
            mask: (batch_size, 1, seq_len_q, seq_len_k) 或 (batch_size, num_heads, seq_len_q, seq_len_k)
        
        返回:
            output: (batch_size, seq_len_q, d_model)
            attention_weights: (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = query.size(0)
        
        # 线性变换并分割成多头
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k) -> (batch_size, num_heads, seq_len, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算注意力分数
        # (batch_size, num_heads, seq_len_q, d_k) @ (batch_size, num_heads, d_k, seq_len_k)
        # -> (batch_size, num_heads, seq_len_q, seq_len_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # 应用 mask (用于 padding mask 和 subsequent mask)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重到 V
        # (batch_size, num_heads, seq_len_q, seq_len_k) @ (batch_size, num_heads, seq_len_v, d_k)
        # -> (batch_size, num_heads, seq_len_q, d_k)
        context = torch.matmul(attention_weights, V)
        
        # 合并多头
        # (batch_size, num_heads, seq_len_q, d_k) -> (batch_size, seq_len_q, num_heads, d_k)
        # -> (batch_size, seq_len_q, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # 最后的线性变换
        output = self.W_o(context)
        
        return output, attention_weights


class PositionalEncoding(nn.Module):
    """
    位置编码
    使用正弦和余弦函数对位置进行编码
    
    参数:
        d_model: 模型维度
        max_len: 最大序列长度
        dropout: dropout 概率
    """
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        参数:
            x: (batch_size, seq_len, d_model)
        
        返回:
            output: (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class FeedForward(nn.Module):
    """
    前馈神经网络
    包含两个线性变换和一个 ReLU 激活
    
    参数:
        d_model: 模型维度
        d_ff: 前馈网络的隐藏层维度
        dropout: dropout 概率
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        """
        参数:
            x: (batch_size, seq_len, d_model)
        
        返回:
            output: (batch_size, seq_len, d_model)
        """
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """
    Transformer 编码器层
    包含:
        1. 多头自注意力机制
        2. 残差连接和 Layer Normalization
        3. 前馈神经网络
        4. 残差连接和 Layer Normalization
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        d_ff: 前馈网络的隐藏层维度
        dropout: dropout 概率
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len, d_model)
            mask: (batch_size, 1, 1, seq_len) padding mask
        
        返回:
            output: (batch_size, seq_len, d_model)
        """
        # 多头自注意力
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)
        
        # 前馈神经网络
        ff_output = self.feed_forward(x)
        x = x + self.dropout2(ff_output)
        x = self.norm2(x)
        
        return x


class TransformerDecoderLayer(nn.Module):
    """
    Transformer 解码器层
    包含:
        1. 多头自注意力机制 (带 subsequent mask)
        2. 残差连接和 Layer Normalization
        3. 多头交叉注意力机制
        4. 残差连接和 Layer Normalization
        5. 前馈神经网络
        6. 残差连接和 Layer Normalization
    
    参数:
        d_model: 模型维度
        num_heads: 注意力头数
        d_ff: 前馈网络的隐藏层维度
        dropout: dropout 概率
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerDecoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiheadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        参数:
            x: (batch_size, tgt_seq_len, d_model) 目标序列
            encoder_output: (batch_size, src_seq_len, d_model) 编码器输出
            src_mask: (batch_size, 1, 1, src_seq_len) 源序列的 padding mask
            tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len) 目标序列的 mask (padding + subsequent)
        
        返回:
            output: (batch_size, tgt_seq_len, d_model)
        """
        # 多头自注意力 (带 subsequent mask)
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)
        
        # 多头交叉注意力
        attn_output, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = x + self.dropout2(attn_output)
        x = self.norm2(x)
        
        # 前馈神经网络
        ff_output = self.feed_forward(x)
        x = x + self.dropout3(ff_output)
        x = self.norm3(x)
        
        return x


class TransformerEncoder(nn.Module):
    """
    Transformer 编码器
    由 N 个 TransformerEncoderLayer 堆叠而成
    
    参数:
        encoder_layer: TransformerEncoderLayer 实例
        num_layers: 编码器层数
    """
    def __init__(self, encoder_layer, num_layers):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len, d_model)
            mask: (batch_size, 1, 1, seq_len)
        
        返回:
            output: (batch_size, seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, mask)
        return x


class TransformerDecoder(nn.Module):
    """
    Transformer 解码器
    由 N 个 TransformerDecoderLayer 堆叠而成
    
    参数:
        decoder_layer: TransformerDecoderLayer 实例
        num_layers: 解码器层数
    """
    def __init__(self, decoder_layer, num_layers):
        super(TransformerDecoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        参数:
            x: (batch_size, tgt_seq_len, d_model)
            encoder_output: (batch_size, src_seq_len, d_model)
            src_mask: (batch_size, 1, 1, src_seq_len)
            tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len)
        
        返回:
            output: (batch_size, tgt_seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return x


class Transformer(nn.Module):
    """
    完整的 Transformer 模型
    
    参数:
        src_vocab_size: 源词表大小
        tgt_vocab_size: 目标词表大小
        d_model: 模型维度
        num_heads: 注意力头数
        num_encoder_layers: 编码器层数
        num_decoder_layers: 解码器层数
        d_ff: 前馈网络的隐藏层维度
        max_seq_len: 最大序列长度
        dropout: dropout 概率
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
                 max_seq_len=5000, dropout=0.1):
        super(Transformer, self).__init__()
        
        self.d_model = d_model
        
        # 词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # 编码器和解码器
        encoder_layer = TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers)
        
        decoder_layer = TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers)
        
        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        参数:
            src: (batch_size, src_seq_len) 源序列
            tgt: (batch_size, tgt_seq_len) 目标序列
            src_mask: (batch_size, 1, 1, src_seq_len) 源序列的 padding mask
            tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len) 目标序列的 mask
        
        返回:
            output: (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        # 词嵌入 + 位置编码
        src_emb = self.dropout(self.positional_encoding(self.src_embedding(src) * math.sqrt(self.d_model)))
        tgt_emb = self.dropout(self.positional_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model)))
        
        # 编码器
        encoder_output = self.encoder(src_emb, src_mask)
        
        # 解码器
        decoder_output = self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)
        
        # 输出层
        output = self.fc_out(decoder_output)
        
        return output
    
    def encode(self, src, src_mask=None):
        """
        仅执行编码
        
        参数:
            src: (batch_size, src_seq_len)
            src_mask: (batch_size, 1, 1, src_seq_len)
        
        返回:
            encoder_output: (batch_size, src_seq_len, d_model)
        """
        src_emb = self.dropout(self.positional_encoding(self.src_embedding(src) * math.sqrt(self.d_model)))
        return self.encoder(src_emb, src_mask)
    
    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        仅执行解码
        
        参数:
            tgt: (batch_size, tgt_seq_len)
            encoder_output: (batch_size, src_seq_len, d_model)
            src_mask: (batch_size, 1, 1, src_seq_len)
            tgt_mask: (batch_size, 1, tgt_seq_len, tgt_seq_len)
        
        返回:
            output: (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        tgt_emb = self.dropout(self.positional_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model)))
        decoder_output = self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)
        return self.fc_out(decoder_output)


class DecoderOnlyTransformer(nn.Module):
    """
    Decoder-Only Transformer (类似 GPT)
    仅使用解码器部分,适合语言模型任务
    
    参数:
        vocab_size: 词表大小
        d_model: 模型维度
        num_heads: 注意力头数
        num_layers: 层数
        d_ff: 前馈网络的隐藏层维度
        max_seq_len: 最大序列长度
        dropout: dropout 概率
    """
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6,
                 d_ff=2048, max_seq_len=5000, dropout=0.1):
        super(DecoderOnlyTransformer, self).__init__()
        
        self.d_model = d_model
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # 解码器层 (但不使用交叉注意力)
        self.layers = nn.ModuleList([
            DecoderOnlyLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 输出层
        self.fc_out = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len)
            mask: (batch_size, 1, seq_len, seq_len) causal mask
        
        返回:
            output: (batch_size, seq_len, vocab_size)
        """
        # 词嵌入 + 位置编码
        x = self.dropout(self.positional_encoding(self.embedding(x) * math.sqrt(self.d_model)))
        
        # 通过所有层
        for layer in self.layers:
            x = layer(x, mask)
        
        # 输出层
        output = self.fc_out(x)
        
        return output


class DecoderOnlyLayer(nn.Module):
    """
    Decoder-Only Layer
    仅包含自注意力和前馈网络,不包含交叉注意力
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderOnlyLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len, d_model)
            mask: (batch_size, 1, seq_len, seq_len)
        
        返回:
            output: (batch_size, seq_len, d_model)
        """
        # 多头自注意力
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)
        
        # 前馈神经网络
        ff_output = self.feed_forward(x)
        x = x + self.dropout2(ff_output)
        x = self.norm2(x)
        
        return x


def create_padding_mask(seq, pad_idx=0):
    """
    创建 padding mask
    
    参数:
        seq: (batch_size, seq_len)
        pad_idx: padding token 的索引
    
    返回:
        mask: (batch_size, 1, 1, seq_len)
    """
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask


def create_subsequent_mask(size):
    """
    创建 subsequent mask (因果掩码)
    用于防止解码器看到未来的信息
    
    参数:
        size: 序列长度
    
    返回:
        mask: (1, 1, size, size)
    """
    mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
    mask = ~mask
    return mask.unsqueeze(0).unsqueeze(0)


def create_target_mask(tgt, pad_idx=0):
    """
    创建目标序列的完整 mask (padding mask + subsequent mask)
    
    参数:
        tgt: (batch_size, tgt_seq_len)
        pad_idx: padding token 的索引
    
    返回:
        mask: (batch_size, 1, tgt_seq_len, tgt_seq_len)
    """
    batch_size, tgt_len = tgt.shape
    
    # Padding mask
    tgt_padding_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, tgt_len)
    
    # Subsequent mask
    tgt_subsequent_mask = create_subsequent_mask(tgt_len).to(tgt.device)  # (1, 1, tgt_len, tgt_len)
    
    # 组合两个 mask
    tgt_mask = tgt_padding_mask & tgt_subsequent_mask
    
    return tgt_mask
