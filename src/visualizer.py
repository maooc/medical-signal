import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

def plot_ecg_signal(ecg_data, r_peaks=None, save_path='output/ecg_signal.png'):
    fig, ax = plt.subplots(figsize=(14, 5))
    
    time = np.arange(len(ecg_data)) * 0.004
    ax.plot(time, ecg_data, 'b-', linewidth=0.8, label='ECG')
    
    if r_peaks is not None and len(r_peaks) > 0:
        ax.plot(time[r_peaks], ecg_data[r_peaks], 'ro', markersize=4, label='R-peaks')
    
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Amplitude', fontsize=12)
    ax.set_title('ECG Signal with R-peaks', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved ECG signal to {save_path}")

def plot_emg_analysis(emg_data, envelope=None, save_path='output/emg_analysis.png'):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    time = np.arange(len(emg_data)) * 0.004
    
    ax1.plot(time, emg_data, 'g-', linewidth=0.6)
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('EMG Amplitude', fontsize=12)
    ax1.set_title('Raw EMG Signal', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    if envelope is not None:
        ax2.plot(time, envelope, 'purple', linewidth=1.5, label='Envelope')
        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('Envelope Amplitude', fontsize=12)
        ax2.set_title('EMG Envelope', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved EMG analysis to {save_path}")

def plot_gsr_analysis(gsr_data, tonic=None, phasic=None, save_path='output/gsr_analysis.png'):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    time = np.arange(len(gsr_data)) * 0.004
    
    ax1.plot(time, gsr_data, 'orange', linewidth=0.6)
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('GSR Amplitude', fontsize=12)
    ax1.set_title('Raw GSR Signal', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    if tonic is not None and phasic is not None:
        ax2.plot(time, tonic, 'b-', linewidth=1, label='Tonic', alpha=0.7)
        ax2.plot(time, phasic, 'r-', linewidth=1, label='Phasic', alpha=0.7)
        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('GSR Amplitude', fontsize=12)
        ax2.set_title('GSR Decomposition', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved GSR analysis to {save_path}")

def plot_frequency_spectrum(signal_data, sampling_rate=250, save_path='output/frequency_spectrum.png'):
    fft_result = np.fft.fft(signal_data)
    freqs = np.fft.fftfreq(len(signal_data), d=1/sampling_rate)
    
    positive_freqs = freqs > 0
    power_spectrum = np.abs(fft_result[positive_freqs]) ** 2
    frequencies = freqs[positive_freqs]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    ax.semilogy(frequencies, power_spectrum, 'b-', linewidth=1)
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Power Spectral Density', fontsize=12)
    ax.set_title('Frequency Spectrum Analysis', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 50])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved frequency spectrum to {save_path}")

def plot_signal_quality_comparison(results_list, save_path='output/quality_comparison.png'):
    sample_ids = [r['sample_id'] for r in results_list]
    ecg_quality = [r['ecg']['quality']['quality_score'] for r in results_list]
    emg_quality = [r['emg']['quality']['quality_score'] for r in results_list]
    
    x = np.arange(len(sample_ids))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.bar(x - width/2, ecg_quality, width, label='ECG Quality', color='blue', alpha=0.7)
    ax.bar(x + width/2, emg_quality, width, label='EMG Quality', color='green', alpha=0.7)
    
    ax.set_xlabel('Sample ID', fontsize=12)
    ax.set_ylabel('Quality Score', fontsize=12)
    ax.set_title('Signal Quality Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(sample_ids)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.2])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved quality comparison to {save_path}")

def plot_hrv_analysis(rr_intervals, save_path='output/hrv_analysis.png'):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    time_points = np.cumsum(rr_intervals) / 1000
    
    ax1.plot(time_points[:-1], rr_intervals, 'b-o', markersize=3, linewidth=1)
    ax1.axhline(y=np.mean(rr_intervals), color='r', linestyle='--', label=f'Mean: {np.mean(rr_intervals):.0f}ms')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('RR Interval (ms)', fontsize=12)
    ax1.set_title('RR Intervals (Heart Rate Variability)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    ax2.hist(rr_intervals, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(x=np.mean(rr_intervals), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rr_intervals):.0f}ms')
    ax2.set_xlabel('RR Interval (ms)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('RR Interval Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved HRV analysis to {save_path}")

def generate_all_medical_charts(df, analysis_results):
    import os
    os.makedirs('output', exist_ok=True)
    
    for result in analysis_results:
        sample_id = result['sample_id']
        
        ecg = df[df['sample_id'] == sample_id]['ecg_signal'].values
        emg = df[df['sample_id'] == sample_id]['emg_signal'].values
        gsr = df[df['sample_id'] == sample_id]['gsr_signal'].values
        
        try:
            from src.analyzer import preprocess_ecg, detect_r_peaks
            ecg_processed = preprocess_ecg(ecg)
            r_peaks = detect_r_peaks(ecg_processed)
            plot_ecg_signal(ecg_processed, r_peaks, f'output/ecg_{sample_id}.png')
        except Exception as e:
            print(f"Error plotting ECG for {sample_id}: {e}")
        
        try:
            from src.analyzer import analyze_emg
            emg_result = analyze_emg(emg)
            plot_emg_analysis(emg, emg_result['envelope'], f'output/emg_{sample_id}.png')
        except Exception as e:
            print(f"Error plotting EMG for {sample_id}: {e}")
        
        try:
            from src.analyzer import analyze_gsr
            gsr_result = analyze_gsr(gsr)
            plot_gsr_analysis(gsr, gsr_result['tonic'], gsr_result['phasic'], f'output/gsr_{sample_id}.png')
        except Exception as e:
            print(f"Error plotting GSR for {sample_id}: {e}")
        
        try:
            plot_frequency_spectrum(ecg, f'output/spectrum_{sample_id}.png')
        except Exception as e:
            print(f"Error plotting spectrum for {sample_id}: {e}")
    
    try:
        plot_signal_quality_comparison(analysis_results)
    except Exception as e:
        print(f"Error plotting quality comparison: {e}")
    
    if len(analysis_results) > 0 and 'rr_intervals' in analysis_results[0]['ecg']['hrv']:
        try:
            rr = analysis_results[0]['ecg']['hrv']['rr_intervals']
            if len(rr) > 2:
                plot_hrv_analysis(rr)
        except Exception as e:
            print(f"Error plotting HRV: {e}")

if __name__ == '__main__':
    from analyzer import load_medical_data, perform_comprehensive_analysis
    
    df = load_medical_data()
    results = perform_comprehensive_analysis(df)
    generate_all_medical_charts(df, results)
    print("All medical signal charts generated!")
