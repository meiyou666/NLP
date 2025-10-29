"""
训练和评估工具

包含:
1. 训练循环
2. 评估函数
3. 模型保存和加载
4. 学习率调度器
5. 早停机制
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
from tqdm import tqdm
import os
import matplotlib.pyplot as plt


class Trainer:
    """Transformer 模型训练器"""
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 device, scheduler=None, pad_idx=0, save_dir='checkpoints'):
        """
        参数:
            model: Transformer 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            criterion: 损失函数
            optimizer: 优化器
            device: 设备 (cuda 或 cpu)
            scheduler: 学习率调度器
            pad_idx: padding token 的索引
            save_dir: 模型保存目录
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.pad_idx = pad_idx
        self.save_dir = save_dir
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.patience_counter = 0
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_tokens = 0
        
        # 进度条
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # 获取数据
            src = batch['input'].to(self.device)
            tgt = batch['output'].to(self.device)
            
            # 准备解码器输入和目标
            tgt_input = tgt[:, :-1]  # 去掉最后一个token
            tgt_output = tgt[:, 1:]  # 去掉第一个token (SOS)
            
            # 创建mask
            src_mask = self._create_padding_mask(src)
            tgt_mask = self._create_target_mask(tgt_input)
            
            # 前向传播
            output = self.model(src, tgt_input, src_mask, tgt_mask)
            
            # 计算损失
            output = output.reshape(-1, output.size(-1))
            tgt_output = tgt_output.reshape(-1)
            
            loss = self.criterion(output, tgt_output)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            
            # 计算准确率 (忽略padding)
            pred = output.argmax(dim=-1)
            mask = (tgt_output != self.pad_idx)
            correct = (pred == tgt_output) & mask
            total_correct += correct.sum().item()
            total_tokens += mask.sum().item()
            
            # 更新进度条
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = total_correct / total_tokens if total_tokens > 0 else 0
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{avg_acc:.4f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = total_correct / total_tokens if total_tokens > 0 else 0
        
        return avg_loss, avg_acc
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # 获取数据
                src = batch['input'].to(self.device)
                tgt = batch['output'].to(self.device)
                
                # 准备解码器输入和目标
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                
                # 创建mask
                src_mask = self._create_padding_mask(src)
                tgt_mask = self._create_target_mask(tgt_input)
                
                # 前向传播
                output = self.model(src, tgt_input, src_mask, tgt_mask)
                
                # 计算损失
                output = output.reshape(-1, output.size(-1))
                tgt_output = tgt_output.reshape(-1)
                
                loss = self.criterion(output, tgt_output)
                
                # 统计
                total_loss += loss.item()
                
                # 计算准确率
                pred = output.argmax(dim=-1)
                mask = (tgt_output != self.pad_idx)
                correct = (pred == tgt_output) & mask
                total_correct += correct.sum().item()
                total_tokens += mask.sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        avg_acc = total_correct / total_tokens if total_tokens > 0 else 0
        
        return avg_loss, avg_acc
    
    def train(self, num_epochs, early_stopping_patience=None):
        """
        训练模型
        
        参数:
            num_epochs: 训练轮数
            early_stopping_patience: 早停的耐心值
        """
        print(f"开始训练,共 {num_epochs} 个 epoch...")
        print(f"设备: {self.device}")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 记录学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 保存历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # 打印信息
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch}/{num_epochs} - {epoch_time:.2f}s")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, 'best_loss.pt')
                print(f"保存最佳损失模型: {val_loss:.4f}")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_checkpoint(epoch, 'best_acc.pt')
                print(f"保存最佳准确率模型: {val_acc:.4f}")
            
            # 早停
            if early_stopping_patience is not None and self.patience_counter >= early_stopping_patience:
                print(f"\n早停触发!已经 {self.patience_counter} 个 epoch 没有改善.")
                break
            
            print("-" * 70)
        
        # 保存最终模型
        self.save_checkpoint(num_epochs, 'final.pt')
        print("\n训练完成!")
    
    def save_checkpoint(self, epoch, filename):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        filepath = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filename):
        """加载模型检查点"""
        filepath = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"加载检查点: {filename}")
        print(f"Epoch: {checkpoint['epoch']}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"Best Val Acc: {self.best_val_acc:.4f}")
    
    def _create_padding_mask(self, seq):
        """创建 padding mask"""
        mask = (seq != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask
    
    def _create_target_mask(self, tgt):
        """创建目标序列的完整 mask"""
        batch_size, tgt_len = tgt.shape
        
        # Padding mask
        tgt_padding_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        
        # Subsequent mask
        tgt_subsequent_mask = torch.triu(
            torch.ones(tgt_len, tgt_len, device=self.device),
            diagonal=1
        ).bool()
        tgt_subsequent_mask = ~tgt_subsequent_mask
        tgt_subsequent_mask = tgt_subsequent_mask.unsqueeze(0).unsqueeze(0)
        
        # 组合
        tgt_mask = tgt_padding_mask & tgt_subsequent_mask
        
        return tgt_mask
    
    def plot_history(self, save_path=None):
        """绘制训练历史"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.history['val_acc'], label='Val Acc')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning Rate
        axes[1, 0].plot(self.history['learning_rate'])
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Over Time')
        axes[1, 0].grid(True)
        
        # Loss Difference
        if len(self.history['train_loss']) > 0 and len(self.history['val_loss']) > 0:
            loss_diff = np.array(self.history['val_loss']) - np.array(self.history['train_loss'])
            axes[1, 1].plot(loss_diff)
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Val Loss - Train Loss')
            axes[1, 1].set_title('Loss Difference (Overfitting Indicator)')
            axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.3)
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练历史图表已保存到: {save_path}")
        
        plt.show()


class DecoderOnlyTrainer:
    """Decoder-Only Transformer 训练器 (用于语言模型)"""
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer,
                 device, scheduler=None, pad_idx=0, save_dir='checkpoints'):
        """参数同上"""
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.pad_idx = pad_idx
        self.save_dir = save_dir
        
        os.makedirs(save_dir, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'train_perplexity': [],
            'val_loss': [],
            'val_perplexity': [],
            'learning_rate': []
        }
        
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # 获取数据
            x = batch['input'].to(self.device)
            target = batch['target'].to(self.device)
            
            # 创建 causal mask
            mask = self._create_causal_mask(x.size(1))
            
            # 前向传播
            output = self.model(x, mask)
            
            # 计算损失
            output = output.reshape(-1, output.size(-1))
            target = target.reshape(-1)
            
            # 忽略padding
            loss = self.criterion(output, target)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            
            # 更新进度条
            avg_loss = total_loss / (batch_idx + 1)
            perplexity = np.exp(avg_loss)
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'ppl': f'{perplexity:.2f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        perplexity = np.exp(avg_loss)
        
        return avg_loss, perplexity
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                x = batch['input'].to(self.device)
                target = batch['target'].to(self.device)
                
                mask = self._create_causal_mask(x.size(1))
                output = self.model(x, mask)
                
                output = output.reshape(-1, output.size(-1))
                target = target.reshape(-1)
                
                loss = self.criterion(output, target)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        perplexity = np.exp(avg_loss)
        
        return avg_loss, perplexity
    
    def train(self, num_epochs, early_stopping_patience=None):
        """训练模型"""
        print(f"开始训练 Decoder-Only Transformer,共 {num_epochs} 个 epoch...")
        print(f"设备: {self.device}")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # 训练
            train_loss, train_ppl = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_ppl = self.validate()
            
            # 记录
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['train_perplexity'].append(train_ppl)
            self.history['val_loss'].append(val_loss)
            self.history['val_perplexity'].append(val_ppl)
            self.history['learning_rate'].append(current_lr)
            
            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # 打印
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch}/{num_epochs} - {epoch_time:.2f}s")
            print(f"Train Loss: {train_loss:.4f}, Train PPL: {train_ppl:.2f}")
            print(f"Val Loss: {val_loss:.4f}, Val PPL: {val_ppl:.2f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, 'best.pt')
                print(f"保存最佳模型: Loss={val_loss:.4f}, PPL={val_ppl:.2f}")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # 早停
            if early_stopping_patience is not None and self.patience_counter >= early_stopping_patience:
                print(f"\n早停触发!已经 {self.patience_counter} 个 epoch 没有改善.")
                break
            
            print("-" * 70)
        
        self.save_checkpoint(num_epochs, 'final.pt')
        print("\n训练完成!")
    
    def save_checkpoint(self, epoch, filename):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        filepath = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filename):
        """加载模型检查点"""
        filepath = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"加载检查点: {filename}")
        print(f"Epoch: {checkpoint['epoch']}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
    
    def _create_causal_mask(self, size):
        """创建因果掩码"""
        mask = torch.triu(torch.ones(size, size, device=self.device), diagonal=1).bool()
        mask = ~mask
        return mask.unsqueeze(0).unsqueeze(0)
    
    def plot_history(self, save_path=None):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Loss
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Over Time')
        axes[0].legend()
        axes[0].grid(True)
        
        # Perplexity
        axes[1].plot(self.history['train_perplexity'], label='Train PPL')
        axes[1].plot(self.history['val_perplexity'], label='Val PPL')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Perplexity')
        axes[1].set_title('Perplexity Over Time')
        axes[1].legend()
        axes[1].grid(True)
        
        # Learning Rate
        axes[2].plot(self.history['learning_rate'])
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Over Time')
        axes[2].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def get_device():
    """获取可用设备"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用 CPU")
    return device
