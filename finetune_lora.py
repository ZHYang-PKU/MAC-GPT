# finetune_lora.py
import torch, loralib as lora
from model import MACScheduler
from dataset import MACDataset
from torch.utils.data import DataLoader

def finetune_with_lora(model, dataloader, device):
    criterion = torch.nn.BCEWithLogitsLoss()

    # 手动收集所有需要训练的参数
    trainable_params = []
    # 收集 LoRA 参数
    for name, param in model.backbone.named_parameters():
        if 'lora_' in name:  # LoRA 参数通常包含 'lora_' 前缀
            trainable_params.append(param)
    # 添加输出头参数
    trainable_params += list(model.head.parameters())

    # 如果没有找到 LoRA 参数，回退到所有可训练参数
    if len(trainable_params) == 0:
        print("警告: 未找到 LoRA 参数，使用所有可训练参数")
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)

    # 调试：打印可训练参数数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数数量: {trainable_params}")


    for epoch in range(5):
        for batch in dataloader:
            labels = batch['labels'].float().to(device)
            inputs = batch['csi'].to(device)
            queue = batch['queue'].to(device)
            ue_mask = batch['ue_mask'].to(device)
            # 前向传播
            outputs = model(inputs, queue, ue_mask)
            # 调试：检查输出是否需要梯度
            #print(f"输出是否需要梯度: {outputs.requires_grad}")

            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

        print(f"Finetune: Epoch [{epoch + 1}/5], Loss:{loss.item():.4f}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    model = MACScheduler(use_lora=True, lora_r=4).to(device)
    #model.print_lora_info()  # 打印LoRA信息
    # 加载预训练权重（严格模式）
    pretrain_dict = torch.load("pretrain.pt", map_location=device,weights_only=True)
    model.load_state_dict(pretrain_dict, strict=True)
    print("预训练权重加载完成")

    # 打印 LoRA 参数信息
    print("可训练参数:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"- {name}: {param.shape}")

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 如果没有找到可训练参数，手动启用一些参数
    """
    if trainable_count == 0:
        print("警告: 没有可训练参数，手动启用 LoRA 和输出头")
        # 启用 LoRA 参数
        for name, param in model.backbone.named_parameters():
            if 'lora_' in name:
                param.requires_grad = True
        # 启用输出头参数
        for param in model.head.parameters():
            param.requires_grad = True
    """

    ds_online = MACDataset(2000)
    dl = DataLoader(ds_online, batch_size=32, shuffle=True)

    finetune_with_lora(model, dl, device)

    lora_weights = []
    for name, param in model.backbone.named_parameters():
        if 'lora_' in name:
            lora_weights[name] = param.data.clone()

    torch.save(lora_weights, "lora_weights.pt")
    print("LoRA 权重保存完成")
    #torch.save(lora.lora_state_dict(model), "lora.pt")









