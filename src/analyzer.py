import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def load_medical_data(file_path='data/medical_signals.csv'):
    df = pd.read_csv(file_path)
    return df

def preprocess_ecg(ecg_signal, sampling_rate=250):
    filtered = signal.butter(3, [0.5, 50], btype='band', fs=sampling_rate, output='sos')
    ecg_filtered = signal.sosfilt(filtered, ecg_signal)
    
    ecg_normalized = (ecg_filtered - np.mean(ecg_filtered)) / np.std(ecg_filtered)
    
    return ecg_normalized

def detect_r_peaks(ecg_signal, sampling_rate=250):
    smoothed = signal.medfilt(ecg_signal, kernel_size=5)
    
    threshold = np.mean(smoothed) + 0.5 * np.std(smoothed)
    
    peaks, properties = signal.find_peaks(smoothed, height=threshold, distance=sampling_rate*0.3)
    
    return peaks

def calculate_heart_rate_variability(peaks, sampling_rate=250):
    if len(peaks) < 2:
        return {'hrv': 0, 'sdnn': 0, 'rmssd': 0, 'mean_rr': 0, 'rr_intervals': []}
    
    rr_intervals = np.diff(peaks) / sampling_rate * 1000
    
    sdnn = np.std(rr_intervals)
    rmssd = np.sqrt(np.mean(np.diff(rr_intervals) ** 2))
    
    hrv = sdnn
    
    return {
        'hrv': hrv,
        'sdnn': sdnn,
        'rmssd': rmssd,
        'mean_rr': np.mean(rr_intervals),
        'rr_intervals': rr_intervals
    }

def analyze_emg(emg_signal):
    envelope = np.abs(signal.hilbert(emg_signal))
    envelope_filtered = signal.medfilt(envelope, kernel_size=51)
    
    mean_amplitude = np.mean(emg_signal)
    rms = np.sqrt(np.mean(emg_signal ** 2))
    
    fft_result = fft(emg_signal)
    freqs = fftfreq(len(emg_signal), d=0.004)
    
    positive_freqs = freqs > 0
    power = np.abs(fft_result[positive_freqs]) ** 2
    dominant_freq = freqs[positive_freqs][np.argmax(power[:len(power)//2])]
    
    return {
        'mean_amplitude': mean_amplitude,
        'rms': rms,
        'envelope': envelope_filtered,
        'dominant_frequency': dominant_freq,
        'spectral_power': np.sum(power)
    }

def analyze_gsr(gsr_signal, sampling_rate=250):
    filtered = signal.butter(2, 5, btype='low', fs=sampling_rate, output='sos')
    gsr_filtered = signal.sosfilt(filtered, gsr_signal)
    
    tonic = signal.medfilt(gsr_filtered, kernel_size=101)
    phasic = gsr_filtered - tonic
    
    peaks, _ = signal.find_peaks(phasic, height=np.std(phasic), distance=sampling_rate*0.5)
    
    amplitude = np.max(phasic) - np.min(phasic)
    
    return {
        'tonic': tonic,
        'phasic': phasic,
        'num_peaks': len(peaks),
        'amplitude': amplitude,
        'mean_tonic': np.mean(tonic)
    }

def perform_frequency_analysis(signal_data, sampling_rate=250):
    fft_result = fft(signal_data)
    freqs = fftfreq(len(signal_data), d=1/sampling_rate)
    
    positive_freqs = freqs > 0
    power_spectrum = np.abs(fft_result[positive_freqs]) ** 2
    frequencies = freqs[positive_freqs]
    
    total_power = np.sum(power_spectrum)
    
    lf_band = (frequencies >= 0.04) & (frequencies < 0.15)
    hf_band = (frequencies >= 0.15) & (frequencies < 0.4)
    
    lf_power = np.sum(power_spectrum[lf_band])
    hf_power = np.sum(power_spectrum[hf_band])
    
    lf_hf_ratio = lf_power / hf_power if hf_power > 0 else 0
    
    return {
        'frequencies': frequencies,
        'power_spectrum': power_spectrum,
        'total_power': total_power,
        'lf_power': lf_power,
        'hf_power': hf_power,
        'lf_hf_ratio': lf_hf_ratio
    }

def detect_artifacts(signal_data, threshold=3):
    z_scores = np.abs(stats.zscore(signal_data))
    artifact_indices = np.where(z_scores > threshold)[0]
    
    num_artifacts = len(artifact_indices)
    artifact_percentage = (num_artifacts / len(signal_data)) * 100
    
    return {
        'artifact_indices': artifact_indices,
        'num_artifacts': num_artifacts,
        'artifact_percentage': artifact_percentage,
        'has_artifacts': num_artifacts > 0
    }

def calculate_signal_quality(signal_data):
    snr = np.max(signal_data) / np.std(signal_data)
    
    quality_score = min(snr / 10, 1.0)
    
    return {
        'snr': snr,
        'quality_score': quality_score,
        'quality': 'Good' if quality_score > 0.7 else 'Fair' if quality_score > 0.4 else 'Poor'
    }

def analyze_sample(sample_data):
    results = {}
    
    ecg = sample_data['ecg_signal'].values
    emg = sample_data['emg_signal'].values
    gsr = sample_data['gsr_signal'].values
    
    ecg_processed = preprocess_ecg(ecg)
    r_peaks = detect_r_peaks(ecg_processed)
    
    results['ecg'] = {
        'hrv': calculate_heart_rate_variability(r_peaks),
        'r_peak_count': len(r_peaks),
        'quality': calculate_signal_quality(ecg),
        'artifacts': detect_artifacts(ecg)
    }
    
    results['emg'] = analyze_emg(emg)
    results['gsr'] = analyze_gsr(gsr)
    
    results['emg']['quality'] = calculate_signal_quality(emg)
    results['gsr']['quality'] = calculate_signal_quality(gsr)
    
    return results

def perform_comprehensive_analysis(df):
    samples = df['sample_id'].unique()
    all_results = []

    for sample_id in samples:
        sample_data = df[df['sample_id'] == sample_id].copy()
        sample_results = analyze_sample(sample_data)
        sample_results['sample_id'] = sample_id
        sample_results['heart_rate'] = sample_data['heart_rate'].iloc[0]
        all_results.append(sample_results)

    return all_results


def cluster_samples(analysis_results, n_clusters=3, feature_keys=None):
    if feature_keys is None:
        feature_keys = [
            ('ecg', 'hrv', 'sdnn'),
            ('ecg', 'hrv', 'rmssd'),
            ('ecg', 'hrv', 'mean_rr'),
            ('ecg', 'r_peak_count'),
            ('emg', 'rms'),
            ('emg', 'dominant_frequency'),
            ('gsr', 'num_peaks'),
            ('gsr', 'amplitude')
        ]

    features = []
    valid_indices = []

    for i, result in enumerate(analysis_results):
        row = []
        valid = True
        for key_path in feature_keys:
            try:
                value = result
                for key in key_path:
                    value = value[key]
                if isinstance(value, (int, float)) and not np.isnan(value):
                    row.append(value)
                else:
                    valid = False
                    break
            except (KeyError, TypeError):
                valid = False
                break

        if valid and len(row) == len(feature_keys):
            features.append(row)
            valid_indices.append(i)

    if len(features) < n_clusters:
        return {
            'labels': [-1] * len(analysis_results),
            'centers': None,
            'inertia': None,
            'valid_indices': valid_indices
        }

    features_array = np.array(features)

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features_array)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_valid = kmeans.fit_predict(features_scaled)

    labels = [-1] * len(analysis_results)
    for idx, label in zip(valid_indices, labels_valid):
        labels[idx] = label

    return {
        'labels': labels,
        'centers': kmeans.cluster_centers_,
        'inertia': kmeans.inertia_,
        'valid_indices': valid_indices,
        'feature_keys': feature_keys
    }

if __name__ == '__main__':
    df = load_medical_data()
    print(f"Loaded {len(df)} records from {len(df['sample_id'].unique())} samples")
    
    results = perform_comprehensive_analysis(df)
    
    for result in results:
        print(f"\nSample {result['sample_id']}:")
        print(f"  Heart Rate: {result['heart_rate']} BPM")
        print(f"  R-peaks detected: {result['ecg']['r_peak_count']}")
        print(f"  HRV (SDNN): {result['ecg']['hrv']['sdnn']:.2f} ms")
