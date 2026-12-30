"""
LaRes - 神经网络结构定义

"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class flatten_mlp(nn.Module):
    """
    全连接 MLP  # 既可做纯策略网咯，又可作 Q 网络
    """
    def __init__(self, input_dims, hidden_size, action_dims=None):
        """初始化网络层。

        Args:
            input_dims：观测维度。
            hidden_size：隐藏层宽度。
            action_dims：若不为 None，则把动作拼进输入（Q 网络模式）。
        """
        super(flatten_mlp, self).__init__()
        # 第一层：Q 网络模式吞下 [obs, action]，否则只吃 obs
        self.fc1 = nn.Linear(input_dims, hidden_size) if action_dims is None else nn.Linear(input_dims + action_dims, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        # 输出层：回归一个标量 Q 值
        self.q_value = nn.Linear(hidden_size, 1)
        # 把隐藏层收集起来，方便 get_fau 遍历统计激活单元
        self.Q = [self.fc1, self.fc2, self.fc3 ]

    def forward(self, obs, action=None):
        """
        前向传播。

        Args:
            obs：观测张量，形状 (batch, obs_dim)。
            action：动作张量，形状 (batch, action_dim)；为 None 时表示纯观测模式。

        Returns:
            Q 值，形状 (batch, 1)。
        """
        # 拼接观测与动作（若给了动作）
        inputs = torch.cat([obs, action], dim=1) if action is not None else obs
        x = F.relu(self.fc1(inputs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        output = self.q_value(x)
        return output

class tanh_gaussian_actor(nn.Module):
    """
    tanh 高斯策略网络   # SAC 智能体的策略网络
    
    输出：高斯分布的均值 mean 和对数标准差 log_std，经过 tanh 变换后压缩到 [-1, 1] 作为动作输出
    """
    def __init__(self, input_dims, action_dims, hidden_size, log_std_min, log_std_max):
        """
        初始化

        Args：
            input_dims：观测维度
            action_dims：动作维度
            hidden_size：隐藏层宽度
            log_std_min：log 标准差下界
            log_std_max：log 标准差上界
        """
        super(tanh_gaussian_actor, self).__init__()
        self.fc1 = nn.Linear(input_dims, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        # 对偶输出头：一个给均值，一个给对数标准差
        self.mean = nn.Linear(hidden_size, action_dims)
        self.log_std = nn.Linear(hidden_size, action_dims)
        # the log_std_min and log_std_max
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        # 隐藏层列表，供 get_fau 统计
        self.Q = [self.fc1, self.fc2,  self.fc3]

    def forward(self, obs):
        """
        前向传播，返回高斯分布参数

        Args：
            obs：观测张量

        """
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        mean = self.mean(x)
        log_std = self.log_std(x)
        # clamp the log std
        # 裁剪对数标准差，保证方差不会爆炸也不会塌缩成确定性策略
        log_std = torch.clamp(log_std, min=self.log_std_min, max=self.log_std_max)
        # the reparameterization trick
        # return mean and std
        # 返回 std（而非 log_std），调用方可直接构造正态分布
        return (mean, torch.exp(log_std))

    def get_fau(self):
        pass

    def set_params(self):
        pass

    def get_params(self):
        pass

    def get_grads(self):
        pass

    def get_size(self):
        pass

    def extract_grad(self):
        pass

    def extract_parameters(self):
        pass

    def inject_parameters(self):
        pass

    def count_parameters(self):
        pass