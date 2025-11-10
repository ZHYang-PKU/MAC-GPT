import torch, random, math
from torch.utils.data import Dataset

class MACDataset(Dataset):
    def __init__(self, n_samples=100000, n_ue_max=20, n_rb=8):
        self.n_ue_max, self.n_rb = n_ue_max, n_rb
        self.samples = [self._one_sample() for _ in range(n_samples)]

    def _one_sample(self):
        k = random.randint(1, self.n_ue_max)          # 活跃 UE 数
        h = torch.randn(k, self.n_rb) + 1j*torch.randn(k, self.n_rb)
        snr = torch.abs(h)**2                         # (k, n_rb)
        q = torch.randint(0, 500, (k,))               # 队列长度
        ue_mask = torch.zeros(self.n_ue_max, dtype=torch.bool)
        ue_mask[:k] = True
        # 用 log(1+snr) 当速率，比例公平 → 最优调度
        rate = torch.log1p(snr)                       # (k, n_rb)
        # 匈牙利/贪婪得到最优 grant
        grant = torch.zeros(self.n_ue_max, self.n_rb)
        # 简单贪婪：把每个 RB 给 rate 最大的 UE
        for r in range(self.n_rb):
            ue_r = rate[:, r].argmax()
            grant[ue_r, r] = 1
        return {
            "csi": snr.float().flatten(end_dim=1),     # (k*n_rb,)
            "queue": q.float(),                        # (k,)
            "ue_mask": ue_mask,                        # (n_ue_max,)
            "grant": grant.flatten(),                  # (n_ue_max*n_rb,)
            "k": k
        }

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        # 把可变长 pad 到 n_ue_max
        csi = torch.zeros(self.n_ue_max * self.n_rb)
        csi[:s["k"] * self.n_rb] = s["csi"]
        queue = torch.zeros(self.n_ue_max); queue[:s["k"]] = s["queue"]
        return {
            "csi": csi, "queue": queue,
            "ue_mask": s["ue_mask"],
            "labels": s["grant"]
        }

if __name__ == "__main__":
    dataset = MACDataset(n_samples=100)  # 创建包含100个样本的数据集
    for i, sample in enumerate(dataset):
        print(f"Sample {i}:")
        print(f"CSI: {sample['csi']}")
        print(f"Queue: {sample['queue']}")
        #print(f"Weight: {sample['weight']}")
        print(f"UE Mask: {sample['ue_mask']}")
        print(f"Grant: {sample['labels']}")
        if i >= 5:  # 只打印前6个样本
            break