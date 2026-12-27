from torch import nn
import torch

class STAN_FC(nn.Module):
    def __init__(self, hidden_dim=128):
        super(STAN_FC, self).__init__()
        # 定义网络层
        self.fc1 = nn.Linear(1, hidden_dim//4)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim//4, hidden_dim)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim, hidden_dim//4)
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(hidden_dim//4, 1)

    def forward(self, x):
        b, h, w = x.size(0), x.size(1), x.size(2)
        x = x.view(b, h, w, 1)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.fc4(x)
        x = torch.sigmoid(x)
        return x.view(b, h, w).contiguous()


