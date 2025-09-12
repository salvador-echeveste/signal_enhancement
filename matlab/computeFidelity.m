function ssim_index = computeFidelity(x, y, windowSize, K, L)
    % computeFidelity calculates a fidelity metric between two signals using an SSIM?like approach.
    if nargin < 3, windowSize = 11; end
    if nargin < 4, K = [0.01, 0.03]; end
    if nargin < 5
        L = max(x) - min(x);
        if L == 0, L = 1; end
    end
    C1 = (K(1)*L)^2;
    C2 = (K(2)*L)^2;
    
    x = x(:); y = y(:);
    if length(x) ~= length(y)
        error('Signals x and y must have the same length.');
    end
    
    N = length(x);
    halfWindow = floor(windowSize/2);
    ssim_map = zeros(N,1);
    
    for i = 1:N
        startIdx = max(1, i-halfWindow);
        endIdx = min(N, i+halfWindow);
        window_x = x(startIdx:endIdx);
        window_y = y(startIdx:endIdx);
        mu_x = mean(window_x);
        mu_y = mean(window_y);
        sigma_x_sq = var(window_x, 1);
        sigma_y_sq = var(window_y, 1);
        sigma_xy = mean((window_x - mu_x).*(window_y - mu_y));
        
        numerator = (2*mu_x*mu_y + C1)*(2*sigma_xy + C2);
        denominator = (mu_x^2 + mu_y^2 + C1)*(sigma_x_sq + sigma_y_sq + C2);
        ssim_map(i) = numerator / denominator;
    end
    
    ssim_index = mean(ssim_map);
end
