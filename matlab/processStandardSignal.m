function [envelope] = processStandardSignal(rawSignal, fs)
% processEMG - Processes an EMG signal using traditional methods with a moving average filter for smoothing.
%
% Syntax:  [envelope, denoisedSignal] = processEMG(rawSignal, fs)
%
% Inputs:
%    rawSignal - Vector of raw EMG data.
%    fs        - Sampling frequency in Hz.
%
% Outputs:
%    envelope       - Smoothed envelope of the rectified EMG signal (using moving average).
%    denoisedSignal - Bandpass filtered version of the raw signal.
%
% Example:
%    fs = 1000;                   % Sampling frequency in Hz.
%    rawEMG = load('emgData.txt');% Load your raw EMG data.
%    [env, denoised] = processEMG(rawEMG, fs);
%
% Processing Steps:
%    1. Denoising: A Butterworth bandpass filter is applied (20-450 Hz).
%    2. Rectification: Full-wave rectification is performed.
%    3. Smoothing: A moving average filter (window size 100 ms) is applied to obtain the envelope.
%
% Literature:
%    - De Luca, C.J. (1997). "The Use of Surface Electromyography in Biomechanics."
%      Journal of Applied Biomechanics, 13(2), 135-163. ?cite DeLuca1997?
%    - Merletti, R. & Parker, P.A. (2004). "Electromyography: Physiology, Engineering,
%      and Non-Invasive Applications." ?cite Merletti2004?

%% Denoising: Bandpass Filtering
lowCut = 20;       % Lower cutoff frequency (Hz)
highCut = 450;     % Upper cutoff frequency (Hz)
filterOrder = 4;   % Filter order

% Normalize cutoff frequencies with respect to the Nyquist frequency
Wn = [lowCut highCut] / (fs/2);

% Design a Butterworth bandpass filter
[b_bp, a_bp] = butter(filterOrder, Wn, 'bandpass');

% Apply zero-phase filtering to prevent phase distortion
denoisedSignal = filtfilt(b_bp, a_bp, rawSignal);

%% Rectification: Full-Wave Rectification
rectifiedSignal = abs(denoisedSignal);

%% Smoothing: Moving Average Filter for Envelope Extraction
% Choose window length for moving average, e.g., 100 ms window
windowSize = round(0.1 * fs); % Window size in samples

% Apply moving average filter to smooth the rectified signal and obtain the envelope
envelope = movmean(rectifiedSignal, windowSize);

end
