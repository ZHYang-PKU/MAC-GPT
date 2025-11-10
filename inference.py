import torch
from model import MACScheduler

if __name__ == "__main__":
    USE_LORA =False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MACScheduler(use_lora=True).eval().to(device)
    model.load_state_dict(torch.load("pretrain.pt" if not USE_LORA else "lora.pt"), strict=False)

    csi = torch.randn(1, 20*8)   # 实际取 PHY 测量
    queue = torch.randint(0,500,(1,20)).float()
    mask = torch.ones(1,20).bool()   # 只保留活跃 UE
    with torch.no_grad():
        logits = model(csi, queue, mask)
    grant = (logits.sigmoid() > 0.5).int()   # (1,20,8)
    print("Grant matrix\n", grant)
