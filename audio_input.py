import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


SAMPLE_RATE = 16_000


def load_waveform(path):
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = samples.mean(axis=1)
    if not np.isfinite(waveform).all():
        raise ValueError(f"Invalid audio samples in {path}")
    if waveform.size and sample_rate != SAMPLE_RATE:
        waveform = resample_poly(waveform, SAMPLE_RATE, sample_rate)
    return waveform
