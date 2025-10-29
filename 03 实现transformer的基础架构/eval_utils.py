"""
评估和可视化工具

包含:
1. 模型评估函数
2. 生成函数 (贪婪搜索和束搜索)
3. 指标计算
4. 可视化工具
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pandas as pd





class Evaluator:
    """模型评估器"""
    
    def __init__(self, model, tokenizer, device, max_len=50):
        """
        参数:
            model: Transformer 模型
            tokenizer: Tokenizer 实例
            device: 设备
            max_len: 最大生成长度
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_len = max_len
        self.pad_idx = tokenizer.token2idx[tokenizer.PAD_TOKEN]
        self.sos_idx = tokenizer.token2idx[tokenizer.SOS_TOKEN]
        self.eos_idx = tokenizer.token2idx[tokenizer.EOS_TOKEN]
    
    def greedy_decode(self, src, src_mask=None):
        """
        贪婪解码
        
        参数:
            src: (batch_size, src_seq_len) 源序列
            src_mask: 源序列的 mask
        
        返回:
            output: (batch_size, max_len) 生成的序列
        """
        self.model.eval()
        batch_size = src.size(0)
        
        with torch.no_grad():
            # 编码
            encoder_output = self.model.encode(src, src_mask)
            
            # 初始化解码器输入
            tgt = torch.full((batch_size, 1), self.sos_idx, dtype=torch.long, device=self.device)
            
            # 逐个生成 token
            for _ in range(self.max_len - 1):
                # 创建目标 mask
                tgt_mask = self._create_target_mask(tgt)
                
                # 解码
                output = self.model.decode(tgt, encoder_output, src_mask, tgt_mask)
                
                # 获取最后一个位置的预测
                next_token_logits = output[:, -1, :]
                next_token = next_token_logits.argmax(dim=-1, keepdim=True)
                
                # 添加到序列
                tgt = torch.cat([tgt, next_token], dim=1)
                
                # 如果所有序列都生成了 EOS,则停止
                if (next_token == self.eos_idx).all():
                    break
            
            return tgt
    
    def beam_search_decode(self, src, src_mask=None, beam_width=5):
        """
        束搜索解码
        
        参数:
            src: (1, src_seq_len) 源序列 (只支持 batch_size=1)
            src_mask: 源序列的 mask
            beam_width: 束宽度
        
        返回:
            output: (1, max_len) 生成的序列
        """
        self.model.eval()
        
        with torch.no_grad():
            # 编码
            encoder_output = self.model.encode(src, src_mask)
            
            # 初始化束
            beams = [(torch.tensor([[self.sos_idx]], device=self.device), 0.0)]  # (sequence, score)
            
            for _ in range(self.max_len - 1):
                new_beams = []
                
                for seq, score in beams:
                    # 如果序列已经结束,直接添加到新束
                    if seq[0, -1].item() == self.eos_idx:
                        new_beams.append((seq, score))
                        continue
                    
                    # 创建 mask
                    tgt_mask = self._create_target_mask(seq)
                    
                    # 解码
                    output = self.model.decode(seq, encoder_output, src_mask, tgt_mask)
                    
                    # 获取最后一个位置的预测
                    next_token_logits = output[0, -1, :]
                    log_probs = F.log_softmax(next_token_logits, dim=-1)
                    
                    # 选择 top-k 个候选
                    topk_log_probs, topk_indices = torch.topk(log_probs, beam_width)
                    
                    # 创建新的候选序列
                    for log_prob, idx in zip(topk_log_probs, topk_indices):
                        new_seq = torch.cat([seq, idx.unsqueeze(0).unsqueeze(0)], dim=1)
                        new_score = score + log_prob.item()
                        new_beams.append((new_seq, new_score))
                
                # 选择 top beam_width 个序列
                beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]
                
                # 如果所有束都结束了,停止
                if all(seq[0, -1].item() == self.eos_idx for seq, _ in beams):
                    break
            
            # 返回得分最高的序列
            best_seq, _ = beams[0]
            return best_seq
    
    def evaluate_dataset(self, dataloader, use_beam_search=False, beam_width=5):
        """
        评估整个数据集
        
        参数:
            dataloader: 数据加载器
            use_beam_search: 是否使用束搜索
            beam_width: 束宽度
        
        返回:
            results: dict, 包含准确率等指标
        """
        self.model.eval()
        
        total_correct = 0
        total_samples = 0
        exact_match = 0
        
        predictions = []
        references = []
        
        print("评估模型...")
        for batch in tqdm(dataloader):
            src = batch['input'].to(self.device)
            tgt = batch['output'].to(self.device)
            
            # 创建 mask
            src_mask = self._create_padding_mask(src)
            
            # 生成预测
            if use_beam_search and src.size(0) == 1:
                pred = self.beam_search_decode(src, src_mask, beam_width)
            else:
                pred = self.greedy_decode(src, src_mask)
            
            # 计算指标
            for i in range(src.size(0)):
                # 解码
                pred_text = self.tokenizer.decode(pred[i].cpu().tolist(), skip_special_tokens=True)
                tgt_text = batch['output_str'][i] if 'output_str' in batch else self.tokenizer.decode(
                    tgt[i].cpu().tolist(), skip_special_tokens=True
                )
                
                predictions.append(pred_text)
                references.append(tgt_text)
                # 完全匹配
                if pred_text == tgt_text:
                    exact_match += 1
                
                total_samples += 1
        
        # 计算指标
        exact_match_acc = exact_match / total_samples if total_samples > 0 else 0
        
        results = {
            'exact_match_accuracy': exact_match_acc,
            'total_samples': total_samples,
            'predictions': predictions,
            'references': references
        }
        
        return results
    

    def _create_padding_mask(self, seq):
        """创建 padding mask"""
        mask = (seq != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask
    
    def _create_target_mask(self, tgt):
        """创建目标序列的 mask"""
        batch_size, tgt_len = tgt.shape
        
        tgt_padding_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        
        tgt_subsequent_mask = torch.triu(
            torch.ones(tgt_len, tgt_len, device=self.device),
            diagonal=1
        ).bool()
        tgt_subsequent_mask = ~tgt_subsequent_mask
        tgt_subsequent_mask = tgt_subsequent_mask.unsqueeze(0).unsqueeze(0)
        
        tgt_mask = tgt_padding_mask & tgt_subsequent_mask
        
        return tgt_mask


class DecoderOnlyEvaluator:
    """Decoder-Only 模型评估器（支持HuggingFace和自定义tokenizer）"""
    
    def __init__(self, model, tokenizer, device, max_len=100):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_len = max_len
        
        # 检测tokenizer类型并设置特殊token索引
        if hasattr(tokenizer, 'token2idx'):
            # 自定义tokenizer
            self.pad_idx = tokenizer.token2idx[tokenizer.PAD_TOKEN]
            self.sos_idx = tokenizer.token2idx[tokenizer.SOS_TOKEN]
            self.eos_idx = tokenizer.token2idx[tokenizer.EOS_TOKEN]
        else:
            # HuggingFace tokenizer (如GPT2Tokenizer)
            self.pad_idx = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            self.sos_idx = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
            self.eos_idx = tokenizer.eos_token_id
    
    def generate(self, prompt, temperature=1.0, top_k=None, top_p=None):
        """
        生成文本
        
        参数:
            prompt: str, 提示文本
            temperature: float, 温度参数
            top_k: int, top-k 采样
            top_p: float, top-p (nucleus) 采样
        
        返回:
            generated_text: str
        """
        self.model.eval()
        
        # 编码提示（兼容不同tokenizer）
        if hasattr(self.tokenizer, 'encode'):
            # HuggingFace tokenizer
            if hasattr(self.tokenizer, 'add_special_tokens'):
                input_ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=False)], 
                                         device=self.device)
            else:
                # 自定义tokenizer
                input_ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=True)], 
                                         device=self.device)
        else:
            # 其他tokenizer
            input_ids = torch.tensor([self.tokenizer.encode(prompt)], device=self.device)
        
        with torch.no_grad():
            for _ in range(self.max_len):
                # 创建 mask
                mask = self._create_causal_mask(input_ids.size(1))
                
                # 前向传播
                output = self.model(input_ids, mask)
                
                # 获取最后一个位置的 logits
                next_token_logits = output[0, -1, :] / temperature
                
                # Top-k 采样
                if top_k is not None:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = -float('Inf')
                
                # Top-p (nucleus) 采样
                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = -float('Inf')
                
                # 采样
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # 添加到序列
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
                
                # 如果生成 EOS,停止
                if next_token.item() == self.eos_idx:
                    break
        
        # 解码（兼容不同tokenizer）
        token_ids = input_ids[0].cpu().tolist()
        if hasattr(self.tokenizer, 'decode'):
            # HuggingFace tokenizer 或兼容的tokenizer
            generated_text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        else:
            # 自定义tokenizer
            generated_text = self.tokenizer.decode(token_ids)
        
        return generated_text
    
    def _create_causal_mask(self, size):
        """创建因果掩码"""
        mask = torch.triu(torch.ones(size, size, device=self.device), diagonal=1).bool()
        mask = ~mask
        return mask.unsqueeze(0).unsqueeze(0)
    
    def greedy_decode(self, input_seq):
        """
        贪婪解码 - 用于Decoder-Only模型
        
        参数:
            input_seq: (batch_size, seq_len) 输入序列
        
        返回:
            output_seq: (batch_size, max_len) 生成的序列
        """
        self.model.eval()
        batch_size = input_seq.size(0)
        
        # 初始化输出序列为输入序列
        output_seq = input_seq.clone()
        
        with torch.no_grad():
            for _ in range(self.max_len):
                # 创建 mask
                mask = self._create_causal_mask(output_seq.size(1))
                
                # 前向传播
                logits = self.model(output_seq, mask)
                
                # 获取最后一个位置的预测
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # 添加到输出序列
                output_seq = torch.cat([output_seq, next_token], dim=1)
                
                # 检查是否所有序列都生成了EOS
                if (next_token == self.eos_idx).all():
                    break
        
        return output_seq
    
    def evaluate_dataset(self, dataloader):
        """
        评估整个数据集 - 用于Decoder-Only模型
        
        参数:
            dataloader: 数据加载器
        
        返回:
            results: dict, 包含准确率等指标
        """
        self.model.eval()
        
        exact_match = 0
        total_samples = 0
        
        predictions = []
        references = []
        
        print("评估模型...")
        for batch in tqdm(dataloader):
            input_seq = batch['input'].to(self.device)
            target_seq = batch['target'].to(self.device)
            
            # 生成预测
            pred = self.greedy_decode(input_seq)
            
            # 计算指标
            for i in range(input_seq.size(0)):
                # 解码预测和目标
                pred_text = self.tokenizer.decode(pred[i].cpu().tolist(), skip_special_tokens=True)
                tgt_text = batch['output_str'][i] if 'output_str' in batch else self.tokenizer.decode(
                    target_seq[i].cpu().tolist(), skip_special_tokens=True
                )
                
                predictions.append(pred_text)
                references.append(tgt_text)
                
                # 完全匹配
                if pred_text == tgt_text:
                    exact_match += 1
                
                total_samples += 1
        
        # 计算指标
        exact_match_acc = exact_match / total_samples if total_samples > 0 else 0
        
        results = {
            'exact_match_accuracy': exact_match_acc,
            'total_samples': total_samples,
            'predictions': predictions,
            'references': references
        }
        
        return results


# ========== 可视化工具 ==========

def plot_attention_weights(attention_weights, src_tokens, tgt_tokens, save_path=None):
    """
    可视化注意力权重
    
    参数:
        attention_weights: (num_heads, tgt_len, src_len) 注意力权重
        src_tokens: list of str, 源序列的 tokens
        tgt_tokens: list of str, 目标序列的 tokens
        save_path: 保存路径
    """
    num_heads = attention_weights.shape[0]
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for head in range(min(num_heads, 8)):
        ax = axes[head]
        
        sns.heatmap(
            attention_weights[head].cpu().numpy(),
            xticklabels=src_tokens,
            yticklabels=tgt_tokens,
            cmap='viridis',
            ax=ax,
            cbar=True
        )
        
        ax.set_title(f'Head {head + 1}')
        ax.set_xlabel('Source')
        ax.set_ylabel('Target')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_comparison_results(results_dict, metric_name='exact_match_accuracy', save_path=None):
    """
    比较不同实验的结果
    
    参数:
        results_dict: dict, {实验名称: 结果字典}
        metric_name: str, 要比较的指标名称
        save_path: 保存路径
    """
    experiment_names = list(results_dict.keys())
    scores = [results_dict[name][metric_name] for name in experiment_names]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(experiment_names, scores, color='steelblue', alpha=0.8)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    plt.xlabel('Experiment')
    plt.ylabel(metric_name)
    plt.title(f'Comparison of {metric_name}')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_generalization_results(results, labels, save_path=None):
    """
    绘制泛化性能结果
    
    参数:
        results: list of dicts, 每个字典包含评估结果
        labels: list of str, 每个结果对应的标签
        save_path: 保存路径
    """
    accuracies = [r['exact_match_accuracy'] for r in results]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, accuracies, color=['green', 'orange', 'red', 'purple'][:len(labels)], alpha=0.7)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    plt.xlabel('Dataset Type')
    plt.ylabel('Exact Match Accuracy')
    plt.title('Model Generalization Performance')
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_results_table(results_dict, save_path=None):
    """
    创建结果表格
    
    参数:
        results_dict: dict, {实验名称: 结果字典}
        save_path: 保存路径 (CSV)
    """
    # 提取数据
    data = []
    for exp_name, results in results_dict.items():
        row = {'Experiment': exp_name}
        row.update(results)
        data.append(row)
    
    # 创建 DataFrame
    df = pd.DataFrame(data)
    
    # 显示表格
    print("\n实验结果汇总:")
    print(df.to_string(index=False))
    
    # 保存
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"\n结果已保存到: {save_path}")
    
    return df


def analyze_errors(predictions, references, tokenizer=None, num_examples=10):
    """
    分析错误样本
    
    参数:
        predictions: list of str, 预测结果
        references: list of str, 参考答案
        tokenizer: tokenizer 实例
        num_examples: 显示的错误样本数量
    """
    errors = []
    
    for pred, ref in zip(predictions, references):
        if pred != ref:
            errors.append((pred, ref))
    
    print(f"\n错误样本数量: {len(errors)} / {len(predictions)}")
    print(f"错误率: {len(errors) / len(predictions):.2%}\n")
    
    print(f"显示前 {min(num_examples, len(errors))} 个错误样本:\n")
    for i, (pred, ref) in enumerate(errors[:num_examples]):
        print(f"样本 {i+1}:")
        print(f"  预测: {pred}")
        print(f"  参考: {ref}")
        print()
