import torch, torch.nn as nn
from torch.utils.data import DataLoader
from dataset import MACDataset
from model import MACScheduler
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm

def train_model(model, dataloader):
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for epoch in range(100):
        for batch in tqdm(dataloader):
            inputs = batch['csi'].to(device)
            labels = batch['labels'].to(device)
            # 前向传播
            outputs = model(inputs, batch['queue'].to(device), batch['ue_mask'].to(device))
            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch [{epoch+1}/10], Loss:{loss.item():.4f}")

if __name__ == "__main__":
    print(f"CUDA: {torch.cuda.is_available()}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = MACScheduler(use_lora=False).to(device)
    dataset = MACDataset(40000)
    dl = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
    train_model(model, dl)
    torch.save(model.state_dict(), "pretrain.pt")
