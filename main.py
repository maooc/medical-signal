import pandas as pd
import numpy as np
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from src.analyzer import load_medical_data, perform_comprehensive_analysis, perform_clustering
from src.visualizer import generate_all_medical_charts

def generate_report(analysis_results, output_file='output/medical_report.txt'):
    os.makedirs('output', exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Medical Signal Analysis Report\n")
        f.write("=" * 60 + "\n\n")
        
        for result in analysis_results:
            sample_id = result['sample_id']
            heart_rate = result['heart_rate']
            
            f.write(f"SAMPLE: {sample_id}\n")
            f.write("-" * 40 + "\n")
            f.write(f"Heart Rate: {heart_rate} BPM\n\n")
            
            ecg = result['ecg']
            f.write("ECG Analysis:\n")
            f.write(f"  R-peaks detected: {ecg['r_peak_count']}\n")
            hrv = ecg['hrv']
            f.write(f"  HRV (SDNN): {hrv['sdnn']:.2f} ms\n")
            f.write(f"  RMSSD: {hrv['rmssd']:.2f} ms\n")
            f.write(f"  Mean RR: {hrv['mean_rr']:.2f} ms\n")
            f.write(f"  Quality: {ecg['quality']['quality']}\n")
            f.write(f"  Artifacts: {ecg['artifacts']['num_artifacts']}\n\n")
            
            emg = result['emg']
            f.write("EMG Analysis:\n")
            f.write(f"  Mean Amplitude: {emg['mean_amplitude']:.4f}\n")
            f.write(f"  RMS: {emg['rms']:.4f}\n")
            f.write(f"  Dominant Frequency: {emg['dominant_frequency']:.2f} Hz\n")
            f.write(f"  Spectral Power: {emg['spectral_power']:.2f}\n")
            f.write(f"  Quality: {emg['quality']['quality']}\n\n")
            
            gsr = result['gsr']
            f.write("GSR Analysis:\n")
            f.write(f"  Number of Peaks: {gsr['num_peaks']}\n")
            f.write(f"  Amplitude: {gsr['amplitude']:.4f}\n")
            f.write(f"  Mean Tonic: {gsr['mean_tonic']:.4f}\n")
            f.write(f"  Quality: {gsr['quality']['quality']}\n\n")
            
            f.write("\n")
    
    print(f"Report saved to {output_file}")

def main():
    print("Medical Signal Analysis System v1.0")
    print("=" * 40)
    
    os.makedirs('output', exist_ok=True)
    
    df = load_medical_data('data/medical_signals.csv')
    print(f"Loaded {len(df)} records")
    print(f"Samples: {df['sample_id'].unique().tolist()}")
    
    print("\nPerforming analysis...")
    results = perform_comprehensive_analysis(df)
    
    print(f"\nAnalyzed {len(results)} samples")
    
    for result in results:
        sample_id = result['sample_id']
        print(f"\n{sample_id}:")
        print(f"  Heart Rate: {result['heart_rate']} BPM")
        print(f"  R-peaks: {result['ecg']['r_peak_count']}")
        print(f"  HRV (SDNN): {result['ecg']['hrv']['sdnn']:.2f} ms")
        print(f"  EMG RMS: {result['emg']['rms']:.4f}")
        print(f"  GSR peaks: {result['gsr']['num_peaks']}")
    
    print("\nGenerating charts...")
    generate_all_medical_charts(df, results)
    
    print("\nGenerating report...")
    generate_report(results)
    
    print("\nAnalysis complete!")
    print("Output files saved to 'output/' directory")

if __name__ == '__main__':
    main()
