import torch
import torchaudio
import yaml
import numpy as np
from model import LCNN


class TTSDetector:
    def __init__(self, model_path, config_path='voice_config.yaml'):
        with open(config_path, 'r',encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device(self.config['device'] if torch.cuda.is_available() else 'cpu')

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device,weights_only=False)
        self.model = LCNN(self.config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # 加载特征提取器（从训练代码导入）
        from data_loader import LFCCFeatureExtractor
        self.extractor = LFCCFeatureExtractor(self.config)

        print(f"模型加载成功，EER={checkpoint.get('val_eer', 'N/A'):.2%}")

    def preprocess_audio(self, audio_path):
        """预处理音频文件"""
        waveform, sr = torchaudio.load(audio_path)

        # 重采样
        if sr != self.config['audio']['sample_rate']:
            resampler = torchaudio.transforms.Resample(sr, self.config['audio']['sample_rate'])
            waveform = resampler(waveform)

        # 单声道化
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # 裁剪/填充到目标长度
        target_samples = int(self.config['audio']['duration'] * self.config['audio']['sample_rate'])
        current_samples = waveform.shape[1]

        if current_samples > target_samples:
            # 取中间部分
            start = (current_samples - target_samples) // 2
            waveform = waveform[:, start:start + target_samples]
        elif current_samples < target_samples:
            padding = target_samples - current_samples
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        return waveform

    def predict(self, audio_path, threshold=0.5):
        """
        预测单个音频文件
        返回: dict containing prediction, probability, and confidence
        """
        # 预处理
        waveform = self.preprocess_audio(audio_path)

        # 提取特征
        features = self.extractor(waveform)  # (1, n_lfcc*3, time)

        # 推理
        with torch.no_grad():
            features = features.unsqueeze(0).to(self.device)  # (1, 1, n_lfcc*3, time)
            outputs = self.model(features)
            probs = torch.softmax(outputs, dim=1)

            tts_prob = probs[0, 1].item()  # TTS类的概率
            is_tts = tts_prob >= threshold
            confidence = tts_prob if is_tts else 1 - tts_prob

        return {
            'file': audio_path,
            'is_tts': bool(is_tts),
            'probability': tts_prob,
            'confidence': confidence,
            'real_prob': probs[0, 0].item(),
            'tts_prob': tts_prob
        }

    def predict_batch(self, audio_paths, threshold=0.5):
        """批量预测"""
        results = []
        for path in audio_paths:
            try:
                result = self.predict(path, threshold)
                results.append(result)
            except Exception as e:
                print(f"处理文件 {path} 时出错: {e}")
                results.append({
                    'file': path,
                    'error': str(e)
                })
        return results


# 使用示例
if __name__ == '__main__':
    # 初始化检测器
    detector = TTSDetector(
        model_path='./voice_models/lcnn_best.pth',
        config_path='voice_config.yaml'
    )

    # 测试单个文件
    test_audio = './标准录音 1.mp3'  # 替换为你的测试文件
    result = detector.predict(test_audio)

    print(f"文件: {result['file']}")
    print(f"预测: {'TTS语音' if result['is_tts'] else '真实语音'}")
    print(f"置信度: {result['confidence']:.2%}")
    print(f"概率分布 - 真实: {result['real_prob']:.4f}, TTS: {result['tts_prob']:.4f}")

    # 批量测试
    # files = ['audio1.wav', 'audio2.wav', 'audio3.wav']
    # batch_results = detector.predict_batch(files)
    # for r in batch_results:
    #     print(f"{r['file']}: {'TTS' if r['is_tts'] else 'Real'} ({r['confidence']:.2%})")