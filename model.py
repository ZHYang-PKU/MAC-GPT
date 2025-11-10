import torch, math
from torch import nn
from transformers import GPT2Config, GPT2Model
import loralib as lora

class MACScheduler(nn.Module):
    def __init__(self, n_ue_max=20, n_rb=8, d_model=128, n_layer=4, use_lora=False, lora_r=4):
        super().__init__()
        self.n_ue_max, self.n_rb = n_ue_max, n_rb
        self.d_model = d_model
        self.use_lora = use_lora

        # 输入 token = UE 级特征 或 RB 级特征
        self.emb = nn.Sequential(
            nn.Linear(n_rb + 1, d_model),   # CSI+queue
            nn.ReLU()
        )
        config = GPT2Config(
            n_positions=1024,
            n_embd=d_model,
            n_layer=n_layer,
            n_head=8,
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1,
        )
        self.backbone = GPT2Model(config)
        if use_lora:
            self.convert_to_lora(lora_r)
            lora.mark_only_lora_as_trainable(self.backbone)
        self.head = nn.Linear(d_model, n_rb)  # 每 UE 输出 8 维 logit → sigmoid

    def convert_to_lora(self, r=4):
        """将backbone中的线性层替换为LoRA层"""
        for name, module in self.backbone.named_children():
            # 递归处理子模块
            if isinstance(module, nn.ModuleDict) or isinstance(module, nn.ModuleList):
                for subname, submodule in module.named_children():
                    self._replace_linear(submodule, name + '.' + subname, r)
            else:
                self._replace_linear(module, name, r)

    def _replace_linear(self, module, prefix, r):
        """递归替换线性层"""
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name

            # 如果是线性层，替换为LoRA层
            if isinstance(child, nn.Linear):
                # 创建LoRA层并复制原始权重
                lora_layer = lora.Linear(
                    child.in_features,
                    child.out_features,
                    r=r,
                    bias=child.bias is not None
                )
                lora_layer.weight = child.weight
                if child.bias is not None:
                    lora_layer.bias = child.bias

                # 替换模块
                setattr(module, name, lora_layer)
            # 递归处理子模块
            elif len(list(child.children())) > 0:
                self._replace_linear(child, full_name, r)

    def print_lora_info(self):
        """打印LoRA层信息"""
        lora_count = 0
        for name, module in self.backbone.named_modules():
            if isinstance(module, lora.Linear):
                lora_count += 1
                print(f"LoRA层: {name}")
                print(f"  - in_features: {module.in_features}")
                print(f"  - out_features: {module.out_features}")
                print(f"  - r: {module.r}")
                print(f"  - lora_A shape: {module.lora_A.weight.shape}")
                print(f"  - lora_B shape: {module.lora_B.weight.shape}")

        print(f"共找到 {lora_count} 个LoRA层")

        # 打印可训练参数
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"可训练参数总数: {trainable_params}")

    def forward(self, csi, queue, ue_mask):
        B = csi.size(0)
        # csi: (B, n_ue_max*n_rb) → (B, n_ue_max, n_rb)
        csi = csi.view(B, self.n_ue_max, self.n_rb)
        queue = queue.unsqueeze(-1)  # (B, n_ue_max, 1)
        x = torch.cat([csi, queue], dim=-1)  # (B, n_ue_max, n_rb+1)
        x = self.emb(x)  # (B, n_ue_max, d_model)
        x = self.backbone(inputs_embeds=x).last_hidden_state
        logits = self.head(x)  # (B, n_ue_max, n_rb)
        logits = logits.masked_fill(~ue_mask.unsqueeze(-1), -1e9)   # (B, n_ue_max, n_rb)
        return logits.flatten(1)