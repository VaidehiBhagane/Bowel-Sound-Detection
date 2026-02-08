import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import streamlit as st

def plot_results(time, raw, filtered, env, fs, peaks, intervals_s):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(time, raw, label="raw", alpha=0.4)
    ax.plot(time, filtered, label="filtered", linewidth=0.8)
    ax.plot(time, env / np.max(env) * 0.8 * np.max(filtered),
            label="envelope (scaled)", linewidth=1)
    ax.scatter(peaks / fs, env[peaks], c="red", marker="x", label="detected events")
    ax.set_xlabel("Time (s)")
    ax.set_title("Bowel sound waveform")
    ax.legend()
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(14, 4))
    f, t, Sxx = signal.spectrogram(filtered, fs=fs, nperseg=1024, noverlap=512)
    pcm = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading='gouraud')
    ax.set_ylim(0, 1500)
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Spectrogram")
    fig.colorbar(pcm, ax=ax, label="dB")
    st.pyplot(fig)
