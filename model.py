import torch
import torch.nn as nn
import torch.nn.functional as F


class LCNN(nn.Module):
    """
    Light CNN for TTS Detection
    输入形状: (batch, n_lfcc*3, time_frames)
    输出形状: (batch, num_classes)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        model_cfg = config['model']
        feat_cfg = config['features']

        # 1. 计算输入特征维度
        self.apply_delta = feat_cfg['apply_delta']
        self.n_lfcc = feat_cfg['n_lfcc']

        if self.apply_delta:
            self.input_channels = self.n_lfcc * 3  # lfcc + delta + delta2
        else:
            self.input_channels = self.n_lfcc

        print(f"== LCNN 模型配置 ==")
        print(f"  输入特征: {self.input_channels} 维 ({self.n_lfcc} LFCC" +
              (f" + delta + delta2)" if self.apply_delta else ")"))

        # 2. 卷积层配置
        conv_channels = model_cfg['channels']  # [32, 64, 128]
        kernel_sizes = model_cfg['kernel_sizes']  # [5, 5, 5]
        strides = model_cfg['strides']  # [2, 2, 1]

        print(f"  卷积层数: {len(conv_channels)}")
        print(f"  通道数: {conv_channels}")
        print(f"  卷积核: {kernel_sizes}")
        print(f"  步长: {strides}")

        # 3. 构建卷积层
        self.conv_layers = self._build_conv_layers(conv_channels, kernel_sizes, strides)

        # 4. 自适应池化
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))

        # 5. 计算全连接层输入维度
        self.fc_input_dim = self._calculate_fc_input_dim()

        # 6. 构建分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.fc_input_dim, model_cfg['hidden_dim']),
            nn.LeakyReLU(0.3),
            nn.Dropout(model_cfg['dropout_rate']),
            nn.Linear(model_cfg['hidden_dim'], model_cfg['hidden_dim'] // 2),
            nn.LeakyReLU(0.3),
            nn.Dropout(model_cfg['dropout_rate'] / 2),
            nn.Linear(model_cfg['hidden_dim'] // 2, model_cfg['num_classes'])
        )

        print(f"  全连接层输入维度: {self.fc_input_dim}")
        print(f"  总参数量: {sum(p.numel() for p in self.parameters()):,}")
        print("=" * 30)

    def _build_conv_layers(self, conv_channels, kernel_sizes, strides):
        """构建卷积层序列"""
        layers = []

        # 第一层卷积：输入通道=1 (单通道特征图)
        layers.append(
            nn.Conv2d(
                in_channels=1,  # 关键修复点
                out_channels=conv_channels[0],
                kernel_size=kernel_sizes[0],
                stride=strides[0],
                padding=kernel_sizes[0] // 2
            )
        )
        layers.append(nn.BatchNorm2d(conv_channels[0]))
        layers.append(nn.LeakyReLU(0.3))

        # 后续卷积层
        for i in range(1, len(conv_channels)):
            layers.append(
                nn.Conv2d(
                    in_channels=conv_channels[i - 1],
                    out_channels=conv_channels[i],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    padding=kernel_sizes[i] // 2
                )
            )
            layers.append(nn.BatchNorm2d(conv_channels[i]))
            layers.append(nn.LeakyReLU(0.3))

        return nn.Sequential(*layers)

    def _calculate_fc_input_dim(self):
        """自动计算全连接层输入维度"""
        with torch.no_grad():
            # 估算时间帧数
            hop_length = self.config['features']['hop_length']
            sample_rate = self.config['audio']['sample_rate']
            duration = self.config['audio']['duration']

            time_frames = int(duration * sample_rate / hop_length)

            # 创建虚拟输入
            dummy_input = torch.randn(1, 1, self.input_channels, time_frames)

            # 通过卷积层
            conv_output = self.conv_layers(dummy_input)

            # 通过池化层
            pooled_output = self.global_pool(conv_output)

            # 计算展平后的维度
            fc_dim = pooled_output.view(1, -1).shape[1]

            return fc_dim

    def forward(self, x):
        """
        前向传播
        输入: (batch, n_lfcc*3, time_frames)
        输出: (batch, num_classes)
        """
        # 确保输入有正确的维度
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, 1, n_lfcc*3, time_frames)

        # 卷积层
        x = self.conv_layers(x)

        # 全局池化
        x = self.global_pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 分类
        return self.classifier(x)

    def get_feature_maps(self, x):
        """获取特征图（用于可视化）"""
        feature_maps = []

        if x.dim() == 3:
            x = x.unsqueeze(1)

        # 记录每层卷积后的特征图
        for layer in self.conv_layers:
            x = layer(x)
            if isinstance(layer, nn.LeakyReLU):
                feature_maps.append(x.detach().cpu())

        return feature_maps