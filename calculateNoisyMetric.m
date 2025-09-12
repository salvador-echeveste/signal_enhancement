%% calculateSNR_original.m
% This script calculates the SNR metric for each original signal stored in
% 'synthEMGProfiles.txt' and saves the results into 'SNR_metrics.txt'.

clear; close all; clc;

% --- 1. Load the original signals ---
% Each row in the file is assumed to be a separate signal.
emgProfiles = readmatrix('synthEMGProfiles.txt');
nProfiles = size(emgProfiles, 1);

% Preallocate a vector for SNR values.
SNR_values = zeros(nProfiles, 1);

% --- 2. Loop through each signal and compute SNR ---
for i = 1:nProfiles
    % Extract the i-th signal as a column vector.
    signal = abs(emgProfiles(i, :))';
    
    % Compute the SNR using a windowed approach.
    SNR_values(i) = computeSNR_windowed(signal);
    
    fprintf('Computed SNR for signal %d of %d\n', i, nProfiles);
end

% --- 3. Save the SNR values to a text file ---
writematrix(SNR_values, 'SNR_metrics.txt', 'Delimiter', 'tab');
fprintf('SNR metrics saved to SNR_metrics.txt\n');

% --- Function to compute the SNR using a moving window ---
function SNR_val = computeSNR_windowed(signal, windowSize)
    if nargin < 2
        windowSize = 50; % default window size
    end
    % Compute moving average and standard deviation.
    mu = movmean(signal, windowSize);
    sigma = movstd(signal, windowSize);
    
    % Avoid division by zero using eps.
    localSNR = mu ./ (sigma + eps);
    
    % Average the local SNR values over the entire signal.
    SNR_val = mean(localSNR);
end
