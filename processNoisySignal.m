function [avgSignal, t_out, bestParams] = processNoisySignal(noisySignal, fs)
% processNoisySignal Processes a noisy signal using a nested Bayesian
% optimization framework to tune HAVOK reconstruction parameters.
%
%   [avgSignal, t_out, bestParams] = processNoisySignal(noisySignal, fs)
%
% Inputs:
%   noisySignal - vector containing the noisy signal.
%   fs          - sampling frequency.
%
% Outputs:
%   avgSignal   - processed (averaged reconstructed) signal.
%   t_out       - time vector corresponding to avgSignal.
%   bestParams  - best tuning parameters [embeddingDimension, r, sigma2, tau2, weight].
%
% This function uses a custom nested Bayesian optimization framework. It
% evaluates an initial design using Latin Hypercube Sampling (LHS) for 5
% parameters, then iteratively fits Gaussian Process surrogates on two
% objectives (SNR and an SSIM-based fidelity metric) and uses a custom EHVI
% acquisition function to select new candidates. Finally, the best candidate
% is chosen by combining normalized objective scores, and the final averaged
% reconstructed signal is computed.
%
% Example:
%   [processedSignal, t, params] = processNoisySignal(noisyEMG, 2000);

    rng(1);  % for reproducibility
    t = (0:1/fs:(length(noisySignal)-1)/fs)';  % create time vector

    %% 1. Define Parameter Space for HAVOK and Signal Fusion
    % HAVOK parameters:
    %   embeddingDimension: integer between 50 and 150
    %   r: integer between 3 and 10
    embeddingDimensionRange = [50, 150];
    rRange = [3, 10];

    % Bayesian A Estimator parameters:
    %   sigma2: continuous between 1e-4 and 1e-2
    %   tau2: continuous between 0.1 and 10
    sigma2Range = [1e-4, 1e-2];
    tau2Range = [0.1, 10];

    % Signal fusion parameter:
    %   weight: continuous between 0 and 1 (for averaging the reconstructed and predicted signals)
    weightRange = [0, 1];

    nInit = 4;  % number of initial samples

    % Use Latin Hypercube Sampling (LHS) for 5 parameters
    lhs_samples = lhsdesign(nInit, 5);
    paramHistory = zeros(nInit, 5);
    paramHistory(:,1) = round( embeddingDimensionRange(1) + (embeddingDimensionRange(2)-embeddingDimensionRange(1)) * lhs_samples(:,1) );
    paramHistory(:,2) = round( rRange(1) + (rRange(2)-rRange(1)) * lhs_samples(:,2) );
    paramHistory(:,3) = sigma2Range(1) + (sigma2Range(2)-sigma2Range(1)) * lhs_samples(:,3);
    paramHistory(:,4) = tau2Range(1) + (tau2Range(2)-tau2Range(1)) * lhs_samples(:,4);
    paramHistory(:,5) = weightRange(1) + (weightRange(2)-weightRange(1)) * lhs_samples(:,5);

    % Preallocate objective histories
    SNR_history = zeros(nInit,1);
    fidelity_history = zeros(nInit,1);

    %% 2. Evaluate the Initial Design
    for i = 1:nInit
        params.embeddingDimension = paramHistory(i,1);
        params.r = paramHistory(i,2);
        params.sigma2 = paramHistory(i,3);
        params.tau2 = paramHistory(i,4);
        params.weight = paramHistory(i,5);
        try
            [reconSignal, ~, A_full] = havokReconstructionPipeline(params, noisySignal, t);
            % Generate predicted signal using the estimated system dynamics
            predSignal = predictSignalFromA(A_full, reconSignal);
            % Average the reconstructed and predicted signals
            avgSignal_tmp = params.weight * reconSignal + (1-params.weight) * predSignal;
        catch ME
            warning('Evaluation failed for initial sample %d: %s', i, ME.message);
            SNR_history(i) = -Inf;
            fidelity_history(i) = -Inf;
            continue;
        end
        SNR_history(i) = computeSNR_windowed(avgSignal_tmp);
        fidelity_history(i) = computeFidelity(avgSignal_tmp, noisySignal);
        fprintf('Initial sample %d: Params = [%d, %d, %.4f, %.4f, %.4f], SNR = %.2f, Fidelity = %.4f\n', ...
            i, params.embeddingDimension, params.r, params.sigma2, params.tau2, params.weight, SNR_history(i), fidelity_history(i));
    end

    %% 3. Outer Bayesian Optimization Loop (Nested BO)
    nIterations = 10;
    for iter = 1:nIterations
        % Fit GP surrogates for each objective
        gpSNR = fitrgp(paramHistory, SNR_history, 'BasisFunction','constant',...
            'KernelFunction','squaredexponential','Sigma',1e-3);
        gpFid = fitrgp(paramHistory, fidelity_history, 'BasisFunction','constant',...
            'KernelFunction','squaredexponential','Sigma',1e-3);
        
        % Create candidate grid (here, a random grid is used)
        nGrid = 100;
        candidateParams = zeros(nGrid,5);
        candidateParams(:,1) = round(embeddingDimensionRange(1) + (embeddingDimensionRange(2)-embeddingDimensionRange(1))*rand(nGrid,1));
        candidateParams(:,2) = round(rRange(1) + (rRange(2)-rRange(1))*rand(nGrid,1));
        candidateParams(:,3) = sigma2Range(1) + (sigma2Range(2)-sigma2Range(1))*rand(nGrid,1);
        candidateParams(:,4) = tau2Range(1) + (tau2Range(2)-tau2Range(1))*rand(nGrid,1);
        candidateParams(:,5) = weightRange(1) + (weightRange(2)-weightRange(1))*rand(nGrid,1);
        
        % Define a reference point (slightly below the worst observed performance)
        refPoint = [min(SNR_history)-1, min(fidelity_history)-0.1];
        
        % Compute current Pareto front from history (using SNR and fidelity only)
        [paretoIdx, currentPareto] = paretofront([SNR_history, fidelity_history]);
        
        % Evaluate the custom EHVI acquisition function on the candidate grid
        acqValues = zeros(nGrid,1);
        for j = 1:nGrid
             [muSNR, sigmaSNR] = predict(gpSNR, candidateParams(j,:));
             [muFid, sigmaFid] = predict(gpFid, candidateParams(j,:));
             acqValues(j) = computeEHVI(muSNR, sigmaSNR, muFid, sigmaFid, currentPareto, refPoint);
        end
        
        % Select candidate with maximum acquisition function value
        [~, bestIdx] = max(acqValues);
        newParams.embeddingDimension = candidateParams(bestIdx, 1);
        newParams.r = candidateParams(bestIdx, 2);
        newParams.sigma2 = candidateParams(bestIdx, 3);
        newParams.tau2 = candidateParams(bestIdx, 4);
        newParams.weight = candidateParams(bestIdx, 5);
        
        % Evaluate the new candidate
        try
            [reconSignal, ~, A_full] = havokReconstructionPipeline(newParams, noisySignal, t);
            predSignal = predictSignalFromA(A_full, reconSignal);
            avgSignal_tmp = newParams.weight * reconSignal + (1-newParams.weight) * predSignal;
            newSNR = computeSNR_windowed(avgSignal_tmp);
            newFid = computeFidelity(avgSignal_tmp, noisySignal);
        catch ME
            warning('Evaluation failed at iteration %d: %s', iter, ME.message);
            newSNR = -Inf;
            newFid = -Inf;
        end
        
        % Update history
        paramHistory = [paramHistory; [newParams.embeddingDimension, newParams.r, newParams.sigma2, newParams.tau2, newParams.weight]];
        SNR_history = [SNR_history; newSNR];
        fidelity_history = [fidelity_history; newFid];
        
        fprintf('Iteration %d: Params = [%d, %d, %.4f, %.4f, %.4f], SNR = %.2f, Fidelity = %.4f\n', ...
            iter, newParams.embeddingDimension, newParams.r, newParams.sigma2, newParams.tau2, newParams.weight, newSNR, newFid);
    end

    %% 4. Final Pareto Front and Best Parameter Selection
    [paretoIdx, ~] = paretofront([SNR_history, fidelity_history]);
    finalPareto = [paramHistory(paretoIdx,:), SNR_history(paretoIdx), fidelity_history(paretoIdx)];
    disp('Final Pareto-optimal parameters and objective values:');
    disp(' [embeddingDimension, r, sigma2, tau2, weight, SNR, Fidelity]');
    disp(finalPareto);
    
    % Normalize the SNR and Fidelity columns, then combine them.
    SNR_col = finalPareto(:,6);
    Fid_col = finalPareto(:,7);
    SNR_norm = (SNR_col - min(SNR_col)) / (max(SNR_col) - min(SNR_col));
    Fid_norm = (Fid_col - min(Fid_col)) / (max(Fid_col) - min(Fid_col));
    combinedScore = SNR_norm + Fid_norm;
    
    % Select the best candidate based on the combined score.
    [~, bestIdx] = max(combinedScore);
    bestParams = finalPareto(bestIdx, 1:5);
    fprintf('Best parameters selected: embeddingDimension = %d, r = %d, sigma2 = %.4f, tau2 = %.4f, weight = %.4f\n', ...
        bestParams(1), bestParams(2), bestParams(3), bestParams(4), bestParams(5));
    
    %% 5. Reconstruct the Signal using the Best Parameters
    params.embeddingDimension = bestParams(1);
    params.r = bestParams(2);
    params.sigma2 = bestParams(3);
    params.tau2 = bestParams(4);
    params.weight = bestParams(5);
    [reconSignal, t_out, A_full] = havokReconstructionPipeline(params, noisySignal, t);
    predSignal = predictSignalFromA(A_full, reconSignal);
    avgSignal = params.weight * reconSignal + (1-params.weight) * predSignal;
    
end

%% --- Subfunctions ---
function ehvi = computeEHVI(mu1, sigma1, mu2, sigma2, currentPareto, refPoint)
    nSamples = 1000;  % Increase for higher accuracy if needed
    samples_obj1 = mu1 + sigma1 * randn(nSamples, 1);
    samples_obj2 = mu2 + sigma2 * randn(nSamples, 1);
    
    improvements = zeros(nSamples,1);
    for i = 1:nSamples
         candidate = [samples_obj1(i), samples_obj2(i)];
         improvements(i) = hypervolumeImprovement(candidate, currentPareto, refPoint);
    end
    ehvi = mean(improvements);
end

function hvImp = hypervolumeImprovement(candidate, paretoFront, ref)
    hvCandidate = max(0, candidate(1) - ref(1)) * max(0, candidate(2) - ref(2));
    dominated = false;
    for i = 1:size(paretoFront,1)
        if all(paretoFront(i,:) >= candidate) && any(paretoFront(i,:) > candidate)
            dominated = true;
            break;
        end
    end
    if dominated
         hvImp = 0;
    else
         hvImp = hvCandidate;
    end
end

function [paretoIdx, paretoSet] = paretofront(objectives)
    % Normalize each objective column to [0,1]
    normalizedObjectives = rescale(objectives);
    
    n = size(normalizedObjectives,1);
    isDominated = false(n,1);
    for i = 1:n
       for j = 1:n
           if all(normalizedObjectives(j,:) >= normalizedObjectives(i,:)) && any(normalizedObjectives(j,:) > normalizedObjectives(i,:))
              isDominated(i) = true;
              break;
           end
       end
    end
    paretoIdx = find(~isDominated);
    paretoSet = objectives(paretoIdx,:);
end

function ssim_index = computeFidelity(x, y, windowSize, K, L)
    if nargin < 3, windowSize = 11; end
    if nargin < 4, K = [0.01, 0.03]; end
    if nargin < 5
        L = max(x) - min(x);
        if L == 0, L = 1; end
    end
 
    C1 = (K(1)*L)^2;
    C2 = (K(2)*L)^2;
 
    x = x(:);
    y = y(:);
 
    if length(x) ~= length(y)
        error('Signals x and y must have the same length.');
    end
 
    N = length(x);
    halfWindow = floor(windowSize/2);
    ssim_map = zeros(N,1);
 
    for i = 1:N
        startIdx = max(1, i - halfWindow);
        endIdx   = min(N, i + halfWindow);
        window_x = x(startIdx:endIdx);
        window_y = y(startIdx:endIdx);
 
        mu_x = mean(window_x);
        mu_y = mean(window_y);
        sigma_x_sq = var(window_x, 1);
        sigma_y_sq = var(window_y, 1);
        sigma_xy = mean((window_x - mu_x) .* (window_y - mu_y));
 
        numerator   = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2);
        denominator = (mu_x^2 + mu_y^2 + C1) * (sigma_x_sq + sigma_y_sq + C2);
        ssim_map(i) = numerator / denominator;
    end
 
    ssim_index = mean(ssim_map);
end

function SNR_val = computeSNR_windowed(signal, windowSize)
    if nargin < 2
        windowSize = 50; 
    end

    N = length(signal);
    nWindows = floor(N / windowSize);
    
    % Preallocate array for SNR in dB for each window.
    snr_db = zeros(nWindows, 1);
    
    for i = 1:nWindows
        idx_start = (i - 1) * windowSize + 1;
        idx_end = i * windowSize;
        window = signal(idx_start:idx_end);
        
        % Compute the mean and standard deviation of the current window.
        mu = mean(window);
        sigma = std(window);
        
        % Prevent division by zero (if sigma equals zero, assign SNR as Inf).
        if sigma == 0
            snr_linear = Inf;
        else
            % Compute the power ratio SNR: (mean^2)/(std^2)
            snr_linear = (mu^2) / (sigma^2);
        end
        
        % Convert the SNR from linear scale to dB (using 10*log10 for power ratios).
        snr_db(i) = 10 * log10(snr_linear + eps);
    end
    
    % Average the decibel SNR values over all windows.
    SNR_val = mean(snr_db);
end


function [reconSignal, t_out, A_full] = havokReconstructionPipeline(params, signal, t)
    embeddingDimension = params.embeddingDimension;
    r = params.r;
    N = length(signal);
    if N < embeddingDimension
        error('Signal too short for the chosen embedding dimension.');
    end
    if r > embeddingDimension
        error('Rank r must be less than or equal to the embedding dimension.');
    end
    
    numColumns = N - embeddingDimension + 1;
    H = zeros(embeddingDimension, numColumns);
    for i = 1:embeddingDimension
        H(i, :) = signal(i:(i+numColumns-1));
    end
    
    [U, S, V] = svd(H, 'econ');
    U_r = U(:, 1:r);
    S_r = S(1:r, 1:r);
    V_r = V(:, 1:r);
    H_filtered = U_r * S_r * V_r';
    
    reconSignal = zeros(N, 1);
    counts = zeros(N, 1);
    for i = 1:embeddingDimension
        for j = 1:numColumns
            k = i + j - 1;
            reconSignal(k) = reconSignal(k) + H_filtered(i, j);
            counts(k) = counts(k) + 1;
        end
    end
    reconSignal = reconSignal ./ counts;
    t_out = t;
    
    % Construct two Hankel matrices for Bayesian estimation
    H1 = H(:, 1:end-1);
    H2 = H(:, 2:end);
    A_full = bayesianAEstimator(H1, H2, params.sigma2, params.tau2);
end

function A_full = bayesianAEstimator(H1, H2, sigma2, tau2)
    if nargin < 3, sigma2 = 1e-3; end
    if nargin < 4, tau2 = 1; end
    X = H1';
    regTerm = (sigma2/tau2) * eye(size(X,2));
    invTerm = (X'*X + regTerm) \ eye(size(X,2));
    A_full = ((invTerm * (X'*H2')))';
end

function predSignal = predictSignalFromA(A_full, reconSignal)
    % A simple placeholder: shift the reconstructed signal by one time step.
    predSignal = [reconSignal(2:end); reconSignal(end)];
end
