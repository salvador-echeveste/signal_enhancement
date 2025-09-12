function smoothedSignal = bayesOptSmoothing(signal)
    % bayesOptSmoothingExample - Smooth a signal using makima interpolation
    %   This function divides the input signal into non-overlapping windows,
    %   computes the median of each window, interpolates these medians using
    %   makima interpolation, and uses Bayesian optimization to select the
    %   best window size based on a cost function of squared derivatives.
    %
    % Inputs:
    %   signal - a one-dimensional array containing the signal data.
    %
    % Example:
    %   t = linspace(0, 4*pi, 1000);
    %   signal = sin(t) + 0.2*randn(size(t));
    %   bayesOptSmoothingExample(signal);

    % Define the optimization variable (window size)
    optVar = optimizableVariable('windowSize', [25, 500], 'Type', 'integer');

    % Define the objective function handle; the function costFunction
    % returns the cost for a given window size and signal.
    fun = @(x) costFunction(x, signal);

    % Configure and run Bayesian optimization with a limited number of evaluations
    results = bayesopt(fun, optVar, ...
                       'IsObjectiveDeterministic', true, ...
                       'AcquisitionFunctionName', 'expected-improvement-plus', ...
                       'MaxObjectiveEvaluations', 30, ... % adjust as needed
                       'Verbose', 1, ...
                       'PlotFcn', []);  % disable plots if not needed

    % Extract the optimal window size from the optimization results
    bestWindowSize = results.XAtMinObjective.windowSize;
    fprintf('Optimal window size found by Bayesian Optimization: %d samples\n', bestWindowSize);

    % Smooth the signal using the best window size
    smoothedSignal = smoothSignal(signal, bestWindowSize);

    % Plot the original and the smoothed signals for comparison
    figure;
    plot(signal, 'b-', 'LineWidth', 1.5); hold on;
    plot(smoothedSignal, 'r--', 'LineWidth', 1.5);
    legend('Original Signal', 'Smoothed Signal');
    xlabel('Sample Index'); ylabel('Signal Amplitude');
    title('Signal Smoothing with Makima Interpolation');
    grid on;
end

function cost = costFunction(x, signal)
    % costFunction - Compute cost based on derivatives of the smoothed signal.
    %
    % The cost function is defined as the ratio of the sum of squared
    % first derivatives to the sum of squared second derivatives of the
    % interpolated (smoothed) signal. A small constant is added to the
    % denominator to avoid division by zero.
    %
    % Inputs:
    %   x      - structure containing the current windowSize from bayesopt.
    %   signal - the input one-dimensional signal.
    %
    % Output:
    %   cost   - computed cost for the given window size.
    
    % Retrieve the current window size
    w = x.windowSize;
    
    % Smooth the signal with the current window size using median values
    smoothed = smoothSignal(signal, w);
    
    % Compute the first and second derivatives using numerical gradients
    firstDeriv  = gradient(smoothed);
    secondDeriv = gradient(firstDeriv);
    
    % Define the cost as the ratio of squared derivatives.
    cost = sum(firstDeriv.^2) / (sum(secondDeriv.^2) + eps);
end

function smoothed = smoothSignal(signal, windowSize)
    % smoothSignal - Smooths the input signal using makima interpolation.
    %
    % For a given window size, the input signal is divided into complete,
    % non-overlapping windows. For each window, the median value is computed,
    % and its corresponding x-coordinate is taken as the midpoint of the window.
    % Makima interpolation is then applied to produce the smoothed signal.
    %
    % Inputs:
    %   signal     - the 1D input signal.
    %   windowSize - the size of each non-overlapping window (in samples).
    %
    % Output:
    %   smoothed   - the smoothed version of the input signal.
    
    % Total number of samples in the signal
    N = length(signal);
    
    % Determine the number of complete windows
    numWindows = floor(N / windowSize);
    
    % Preallocate arrays for median values and window center positions
    medians       = zeros(numWindows, 1);
    windowCenters = zeros(numWindows, 1);
    
    % Compute median for each window and the midpoint of each window
    for k = 1:numWindows
        idxStart = (k - 1) * windowSize + 1;
        idxEnd   = k * windowSize;
        segment  = signal(idxStart:idxEnd);
        medians(k) = median(segment);
        windowCenters(k) = round((idxStart + idxEnd) / 2);
    end
    
    % Perform makima interpolation using the computed median values.
    % 'extrap' is specified to handle the endpoints if needed.
    smoothed = interp1(windowCenters, medians, 1:N, 'makima', 'extrap');
end
