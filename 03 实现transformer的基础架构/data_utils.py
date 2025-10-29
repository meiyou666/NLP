"""
数据生成和预处理工具

包含:
1. 多位数加法数据生成
2. 语言模型数据生成
3. 数据集类和数据加载器
4. Tokenizer 实现
"""

import torch
from torch.utils.data import Dataset, DataLoader
import random
import numpy as np
from collections import Counter
import re


# ========== 子任务1: 多位数加法数据生成 ==========

class AdditionDataGenerator:
    """多位数加法数据生成器"""
    
    def __init__(self, digit_pairs, num_samples=100000, test_ratio=0.2, use_abacus=True, max_digits=10):
        """
        参数:
            digit_pairs: list of tuples, 例如 [(3,3), (3,4), (4,3)]
            num_samples: 每种digit pair生成的样本数
            test_ratio: 测试集比例
            use_abacus: 是否使用Abacus Embeddings编码
            max_digits: 最大位数(用于Abacus Embeddings)
        """
        self.digit_pairs = digit_pairs
        self.num_samples = num_samples
        self.test_ratio = test_ratio
        self.use_abacus = use_abacus
        self.max_digits = max_digits
        
        # 特殊标记
        self.PAD_TOKEN = '<PAD>'
        self.SOS_TOKEN = '<SOS>'
        self.EOS_TOKEN = '<EOS>'
        
        # 构建词表
        self.vocab = self._build_vocab()
        self.token2idx = {token: idx for idx, token in enumerate(self.vocab)}
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}
    
    def _build_vocab(self):
        """构建词表"""
        vocab = [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN]
        
        if self.use_abacus:
            # Abacus Embeddings: 每个数字+位置的组合
            # 格式: "digit_position", 例如 "5_2" 表示百位上的5
            for digit in range(10):
                for pos in range(self.max_digits):
                    vocab.append(f"{digit}_{pos}")
            vocab.extend(['+', ' '])  # 加号、空格
        else:
            # 传统编码: 只编码数字值
            vocab.extend([str(i) for i in range(10)])  # 0-9
            vocab.extend(['+', ' '])  # 加号、空格
        
        return vocab
    
    def generate_addition(self, digits1, digits2):
        """
        生成一个加法样本
        
        返回:
            input_str: 加法表达式,例如 "123+456"
            output_str: 结果,例如 "579"
        """
        # 生成两个随机数
        num1 = random.randint(10**(digits1-1), 10**digits1 - 1)
        num2 = random.randint(10**(digits2-1), 10**digits2 - 1)
        result = num1 + num2
        
        # 格式化为字符串
        input_str = f"{num1}+{num2}"
        output_str = str(result)
        
        return input_str, output_str
    
    def generate_dataset(self, split='train'):
        """
        生成数据集
        
        参数:
            split: 'train' 或 'test'
        
        返回:
            inputs: list of str
            outputs: list of str
        """
        inputs = []
        outputs = []
        
        for digits1, digits2 in self.digit_pairs:
            samples_per_pair = self.num_samples // len(self.digit_pairs)
            
            for _ in range(samples_per_pair):
                input_str, output_str = self.generate_addition(digits1, digits2)
                inputs.append(input_str)
                outputs.append(output_str)
        
        # 打乱数据集
        indices = list(range(len(inputs)))
        random.shuffle(indices)
        inputs = [inputs[i] for i in indices]
        outputs = [outputs[i] for i in indices]
        
        # 使用 PyTorch 的方式划分训练集和测试集
        n_train = int(len(inputs) * (1 - self.test_ratio))
        n_test = len(inputs) - n_train
        
        if split == 'train':
            return inputs[:n_train], outputs[:n_train]
        else:
            return inputs[n_train:], outputs[n_train:]
    
    def generate_generalization_test(self, test_digit_pairs, num_samples=1000):
        """
        生成泛化测试集 (不同的digit pairs)
        
        参数:
            test_digit_pairs: list of tuples, 测试用的digit pairs
            num_samples: 样本数
        
        返回:
            inputs: list of str
            outputs: list of str
        """
        inputs = []
        outputs = []
        
        for digits1, digits2 in test_digit_pairs:
            samples_per_pair = num_samples // len(test_digit_pairs)
            
            for _ in range(samples_per_pair):
                input_str, output_str = self.generate_addition(digits1, digits2)
                inputs.append(input_str)
                outputs.append(output_str)
        
        return inputs, outputs
    
    def tokenize(self, text):
        """
        将文本转换为token列表 (支持Abacus Embeddings)
        
        Abacus Embeddings编码:
        - 每个数字带有位置信息: "digit_position"
        - 例如: "123" -> ['3_0', '2_1', '1_2'] (从个位到高位)
        - 加法表达式: "123+456" -> ['3_0', '2_1', '1_2', '+', '6_0', '5_1', '4_2']
        - 结果: "579" -> ['9_0', '7_1', '5_2']
        
        传统编码:
        - 字符级别: "123" -> ['1', '2', '3']
        """
        if not self.use_abacus:
            # 传统编码: 字符级别
            return list(text)
        else:
            # Abacus Embeddings编码
            tokens = []
            
            if '+' in text:
                # 加法表达式: "123+456"
                parts = text.split('+')
                
                for part_idx, part in enumerate(parts):
                    part = part.strip()
                    
                    if part.isdigit():
                        # 从右到左(个位到高位)编码每个数字
                        for pos, digit_char in enumerate(reversed(part)):
                            token = f"{digit_char}_{pos}"
                            tokens.append(token)
                    
                    # 添加加号(如果不是最后一个部分)
                    if part_idx < len(parts) - 1:
                        tokens.append('+')
            
            elif text.isdigit():
                # 纯数字(结果): "579"
                # 同样使用Abacus编码
                for pos, digit_char in enumerate(reversed(text)):
                    token = f"{digit_char}_{pos}"
                    tokens.append(token)
            
            else:
                # 其他情况(不应该出现在加法任务中)
                # 回退到字符级编码
                tokens = list(text)
            
            return tokens
    
    def encode(self, text, add_special_tokens=True):
        """将文本编码为索引列表"""
        tokens = self.tokenize(text)
        if add_special_tokens:
            tokens = [self.SOS_TOKEN] + tokens + [self.EOS_TOKEN]
        indices = [self.token2idx.get(token, self.token2idx[self.PAD_TOKEN]) for token in tokens]
        return indices
    
    def decode(self, indices, skip_special_tokens=True):
        """
        将索引列表解码为文本 (支持Abacus Embeddings)
        
        Abacus Embeddings解码:
        - 将带位置信息的tokens还原为数字
        - 例如: ['3_0', '2_1', '1_2', '+', '6_0', '5_1', '4_2'] -> "123+456"
        - 例如: ['9_0', '7_1', '5_2'] -> "579"
        
        传统解码:
        - 直接拼接字符: ['1', '2', '3'] -> "123"
        """
        tokens = [self.idx2token.get(idx, self.PAD_TOKEN) for idx in indices]
        
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN]]
        
        if not self.use_abacus:
            # 传统解码: 直接拼接
            return ''.join(tokens)
        else:
            # Abacus Embeddings解码
            result = []
            i = 0
            
            while i < len(tokens):
                token = tokens[i]
                
                if token == '+':
                    # 加号
                    result.append(token)
                    i += 1
                elif token == ' ':
                    # 空格(通常不应该出现)
                    result.append(token)
                    i += 1
                elif '_' in token:
                    # 收集连续的Abacus tokens (同一个数字的所有位)
                    digit_dict = {}
                    
                    while i < len(tokens) and '_' in tokens[i]:
                        try:
                            digit_char, pos_str = tokens[i].split('_')
                            pos = int(pos_str)
                            digit_dict[pos] = digit_char
                            i += 1
                        except:
                            # 解析失败,跳过
                            i += 1
                            break
                    
                    # 重建数字: 从最高位到个位
                    if digit_dict:
                        max_pos = max(digit_dict.keys())
                        num_str = ''.join([digit_dict.get(p, '0') for p in range(max_pos, -1, -1)])
                        result.append(num_str)
                else:
                    # 其他token(可能是padding或未知token)
                    # 跳过或保留
                    if token not in [self.PAD_TOKEN]:
                        result.append(token)
                    i += 1
            
            return ''.join(result)


class AdditionDataset(Dataset):
    """
    多位数加法数据集
    
    支持两种编码方式:
    1. 传统编码: 每个字符作为一个token (如 "123" -> ['1','2','3'])
    2. Abacus Embeddings: 每个数字包含位置信息 (如 "123" -> ['3_0','2_1','1_2'])
       其中 '3_0' 表示个位上的3, '2_1' 表示十位上的2, '1_2' 表示百位上的1
    """
    
    def __init__(self, inputs, outputs, tokenizer, max_len=50):
        """
        参数:
            inputs: list of str
            outputs: list of str
            tokenizer: AdditionDataGenerator 实例
            max_len: 最大序列长度
        """
        self.inputs = inputs
        self.outputs = outputs
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_idx = tokenizer.token2idx[tokenizer.PAD_TOKEN]
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        input_str = self.inputs[idx]
        output_str = self.outputs[idx]
        
        # 编码
        input_indices = self.tokenizer.encode(input_str, add_special_tokens=True)
        output_indices = self.tokenizer.encode(output_str, add_special_tokens=True)
        
        # Padding
        input_indices = self._pad_sequence(input_indices)
        output_indices = self._pad_sequence(output_indices)
        
        return {
            'input': torch.tensor(input_indices, dtype=torch.long),
            'output': torch.tensor(output_indices, dtype=torch.long),
            'input_str': input_str,
            'output_str': output_str
        }
    
    def _pad_sequence(self, seq):
        """对序列进行padding"""
        if len(seq) < self.max_len:
            seq = seq + [self.pad_idx] * (self.max_len - len(seq))
        else:
            seq = seq[:self.max_len]
        return seq


def create_dataloader(dataset, batch_size=32, shuffle=True, num_workers=0):
    """
    创建数据加载器
    
    参数:
        dataset: Dataset 实例
        batch_size: 批次大小
        shuffle: 是否打乱数据
        num_workers: 数据加载的进程数
    
    返回:
        DataLoader 实例
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


def set_seed(seed=42):
    """
    设置随机种子以确保实验可复现
    
    参数:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # 确保 CUDA 卷积算法的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




