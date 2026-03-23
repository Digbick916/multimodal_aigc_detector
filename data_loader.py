import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T
import torch_dct as dct


from torch.utils.data import Dataset
import os



class LFCCFeatureExtractor:
    """LFCC特征提取器（核心）"""

    def __init__(self, config):
        self.sr = config['audio']['sample_rate']
        self.n_fft = config['features']['n_fft']
        self.win_length = config['features']['win_length']
        self.hop_length = config['features']['hop_length']
        self.n_lfcc = config['features']['n_lfcc']
        self.apply_delta = config['features']['apply_delta']
        self.apply_cmvn = config['features']['apply_cmvn']

    def __call__(self, waveform):
        """
        输入: waveform Tensor (1, samples)
        输出: LFCC特征 Tensor (1, n_lfcc*3, time_frames)
        """
        # 1. 预加重: 提升高频，平衡频谱
        waveform = F.preemphasis(waveform, coeff=0.97)

        # 2. 计算功率谱
        specgram = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hamming_window(self.win_length),
            return_complex=True
        )
        power_spec = torch.abs(specgram) ** 2  # (1, n_fft//2+1, time_frames)

        # 3. 应用线性滤波器组 (关键！与MFCC的区别)
        linear_fbanks = F.linear_fbanks(
            n_freqs=power_spec.shape[1],  # 频点数
            f_min=0.0,
            f_max=self.sr / 2,  # 奈奎斯特频率
            n_filter=self.n_lfcc,  # 滤波器数量
            sample_rate=self.sr
        )  # (n_freqs, n_lfcc)

        # 4. 滤波并取对数
        linear_spec = torch.matmul(power_spec.transpose(1, 2), linear_fbanks).transpose(1, 2)
        log_linear_spec = torch.log(linear_spec + 1e-10)

        # 5. DCT得到LFCC (Type-II DCT，与MFCC相同)
        lfcc = dct.dct(log_linear_spec, norm='ortho')
        # lfcc = torchaudio.functional.dct(log_linear_spec, norm='ortho')

        # 6. 动态特征（一阶、二阶差分）
        if self.apply_delta:
            delta = T.ComputeDeltas()(lfcc)
            delta2 = T.ComputeDeltas()(delta)
            features = torch.cat([lfcc, delta, delta2], dim=1)  # (1, n_lfcc*3, time)
        else:
            features = lfcc

        # 7. 倒谱均值方差归一化 (CMVN)
        if self.apply_cmvn:
            mean = features.mean(dim=2, keepdim=True)
            std = features.std(dim=2, keepdim=True) + 1e-5
            features = (features - mean) / std

        return features  # (1, n_lfcc*3, time_frames)


class TTSDataset(Dataset):
    """TTS检测数据集"""

    def __init__(self, real_dir, tts_dir, config, max_duration=4.0):
        self.config = config
        self.extractor = LFCCFeatureExtractor(config)
        self.max_samples = int(max_duration * config['audio']['sample_rate'])

        # 收集文件
        self.file_paths = []
        self.labels = []

        # 真实语音标签为0
        for fname in os.listdir(real_dir):
            if fname.endswith(('.wav', '.flac', '.mp3')):
                self.file_paths.append(os.path.join(real_dir, fname))
                self.labels.append(0)

        # TTS语音标签为1
        for fname in os.listdir(tts_dir):
            if fname.endswith(('.wav', '.flac', '.mp3')):
                self.file_paths.append(os.path.join(tts_dir, fname))
                self.labels.append(1)

        print(f"数据集: {len(self.file_paths)} 个样本，真实:{self.labels.count(0)}, TTS:{self.labels.count(1)}")

    def _load_and_fix_audio(self, path):
        """加载并统一音频长度"""
        waveform, sr = torchaudio.load(path)

        # 重采样
        if sr != self.config['audio']['sample_rate']:
            resampler = T.Resample(sr, self.config['audio']['sample_rate'])
            waveform = resampler(waveform)

        # 单声道化
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # 长度标准化
        current_samples = waveform.shape[1]
        if current_samples > self.max_samples:
            # 随机裁剪
            start = torch.randint(0, current_samples - self.max_samples, (1,))
            waveform = waveform[:, start:start + self.max_samples]
        elif current_samples < self.max_samples:
            # 零填充
            padding = self.max_samples - current_samples
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        return waveform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        waveform = self._load_and_fix_audio(self.file_paths[idx])
        features = self.extractor(waveform)  # (1, n_lfcc*3, time)
        label = self.labels[idx]

        return {
            'features': features.squeeze(0),  # (n_lfcc*3, time)
            'label': torch.tensor(label, dtype=torch.long),
            'file_path': self.file_paths[idx]
        }