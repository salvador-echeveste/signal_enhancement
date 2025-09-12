function SNR_val = computeSNR_windowed(signal, windowSize)
    % computeSNR_windowed computes the SNR by dividing the signal into windows,
    % calculating (mean^2)/(std^2) in each window, converting to dB, and then averaging.
    if nargin < 2, windowSize = 50; end
    N = length(signal);
    nWindows = floor(N / windowSize);
    snr_db = zeros(nWindows, 1);
    for i = 1:nWindows
        idx_start = (i-1)*windowSize + 1;
        idx_end = i*windowSize;
        window = signal(idx_start:idx_end);
        mu = mean(window);
        sigma = std(window);
        if sigma == 0
            snr_linear = Inf;
        else
            snr_linear = (mu^2)/(sigma^2);
        end
        snr_db(i) = 10*log10(snr_linear + eps);
    end
    SNR_val = mean(snr_db);
end
