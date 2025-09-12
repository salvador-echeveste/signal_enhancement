clc; clear; close all;

%% Define processing parameters
fs = 2000;  % Sampling frequency (adjust if necessary)

% Base folder that contains subject folders (e.g., 'AB01', 'AB02', etc.)
base_folder = 'Processed_Data';

% Create a separate folder for the per?muscle metrics and summary files if it doesn't exist
metrics_folder = fullfile(base_folder, 'Metrics');
if ~exist(metrics_folder, 'dir')
    mkdir(metrics_folder);
end

% Subjects 1 to 10 (folders 'AB01', 'AB02', ..., 'AB10')
subjects = 1:10;

% Define activities corresponding to file name prefixes in each subject folder
activities = {'normal_walk_1','squats_1'};

% Initialize an empty results table for aggregated (average) metrics across all subjects.
% Columns: Subject, Activity, Raw_SNR, Experimental_SNR, Control_SNR, Experimental_Fidelity, Control_Fidelity
resultsTable = table('Size', [0 7], ...
    'VariableTypes', {'string', 'string', 'double', 'double', 'double', 'double', 'double'}, ...
    'VariableNames', {'Subject','Activity','Raw_SNR','Exp_SNR','Control_SNR','Exp_Fidelity','Control_Fidelity'});

%% Loop over subjects and activities
totalSubjects = numel(subjects);
totalActivities = numel(activities);

for s = subjects
    % Construct subject folder name, e.g., 'AB01'
    subject_folder = sprintf('AB%02d', s);
    subject_path = fullfile(base_folder, subject_folder);
    
    % Create a subject summary table (one file per subject) for saving summary data.
    % The columns are: Subject number, Activity number, Experimental SNR,
    % Experimental fidelity, Control SNR, and Control fidelity.
    subjectSummary = table('Size', [0 6], 'VariableTypes', {'double','double','double','double','double','double'}, ...
        'VariableNames', {'Subject','Activity','Exp_SNR','Exp_Fidelity','Control_SNR','Control_Fidelity'});
    
    % Initialize per?subject tables for per?muscle metrics.
    % Each table will have: Subject, Activity, Muscle, SNR, Fidelity.
    subjectExpTable = table('Size',[0,5], ...
        'VariableTypes', {'string','string','double','double','double'}, ...
        'VariableNames', {'Subject','Activity','Muscle','SNR','Fidelity'});
    subjectControlTable = table('Size',[0,5], ...
        'VariableTypes', {'string','string','double','double','double'}, ...
        'VariableNames', {'Subject','Activity','Muscle','SNR','Fidelity'});
    
    for k = 1:totalActivities
        activity = activities{k};
        
        % Display progress update for subject and activity
        fprintf('Processing subject %d/%d, activity %d/%d...\n', s, totalSubjects, k, totalActivities);
        
        % Construct the full file path to the raw processed EMG data file.
        % Expected filename: '<activity>_EMG_data.csv'
        input_file = fullfile(subject_path, sprintf('%s_EMG_data.csv', activity));
        if ~isfile(input_file)
            warning('File %s does not exist. Skipping.', input_file);
            continue;
        end
        
        % Read the EMG data (assume the first column is time)
        data = readmatrix(input_file);
        time = data(:,1);
        
        % Determine the number of EMG channels (excluding the time column)
        numEMGchannels = size(data,2) - 1;  % e.g., should be 8
        
        % Define even-numbered trial indices out of the available channels (e.g., channels 2,4,6,8)
        evenTrials = 2:2:numEMGchannels;  
        nEven = length(evenTrials);
        
        % Preallocate arrays for metrics from each even-numbered channel.
        rawSNR_values    = zeros(1, nEven);
        SNR_valuesExp    = zeros(1, nEven);
        SNR_valuesStd    = zeros(1, nEven);
        fidelity_valuesExp = zeros(1, nEven);
        fidelity_valuesStd = zeros(1, nEven);
        
        % Preallocate matrices for processed signals.
        % We start with the original data and will later replace only the even channel columns.
        processedDataExp = data;
        processedDataStd = data;
        
        % Compute raw SNR only for even-numbered channels.
        for idx = 1:nEven
            channel = evenTrials(idx);
            currentCol = channel + 1; % because the first column is time
            rawSignal = data(:, currentCol);
            rawSNR_values(idx) = computeSNR_windowed(rawSignal);
        end
        
        % Process only the even-numbered channels.
        for idx = 1:nEven
            channel = evenTrials(idx);
            currentCol = channel + 1;  % Data column corresponding to this trial
            
            % Display progress update for muscle processing
            fprintf('  Processing muscle %d/%d (channel %d)...\n', idx, nEven, channel);
            
            rawSignal = data(:, currentCol);
            
            % Experimental processing
%             [processedSignalExp, ~, ~] = processNoisySignal(rawSignal, fs);
%             processedSignalExp = bayesOptSmoothing(processedSignalExp);
%             tmpExpSNR     = computeSNR_windowed(processedSignalExp);
%             tmpFidelityExp= computeFidelity(rawSignal, processedSignalExp);
            
            % Processed: experimental branch
[procRawExp, ~, ~] = processNoisySignal(rawSignal, fs);
procSmoothExp = bayesOptSmoothing(procRawExp);

%% Publication?ready figure
hFig = figure('Units','inches','Position',[1 1 6 8]);

% First subplot: raw vs processed (pre?smoothing)
hAx1 = subplot(2,1,1);
plot(time, abs(rawSignal),   'LineWidth',1.2); hold on;
plot(time, abs(procRawExp),  'LineWidth',1.2);
legend({'Raw','After processNoisySignal'}, 'Location','northeast', 'FontSize',12);
title('Raw vs. Processed (Pre?Smoothing)');
xlabel('Time (s)'); ylabel('Amplitude (mV)');
set(hAx1, 'FontName','Arial','FontSize',12,'LineWidth',1);
grid(hAx1, 'on');

% Second subplot: pre vs post bayesOptSmoothing
hAx2 = subplot(2,1,2);
plot(time, abs(procRawExp),  'LineWidth',1.2); hold on;
plot(time, abs(procSmoothExp),'LineWidth',1.2);
legend({'After processNoisySignal','After bayesOptSmoothing'}, 'Location','northeast', 'FontSize',12);
title('Effect of bayesOptSmoothing');
xlabel('Time (s)'); ylabel('Amplitude (mV)');
set(hAx2, 'FontName','Arial','FontSize',12,'LineWidth',1);
grid(hAx2, 'on');

% Adjust overall figure properties for publication
set(hFig, 'Color','w', 'PaperPositionMode','auto');

% Save the figure
print(hFig, 'EMG_Processing_Comparison','-dpng','-r300');
            % Standard (control) processing
            processedSignalStd = processStandardSignal(rawSignal, fs);
            tmpStdSNR     = computeSNR_windowed(processedSignalStd);
            tmpFidelityStd= computeFidelity(rawSignal, processedSignalStd);
            
            % Save computed values into the preallocated arrays.
            SNR_valuesExp(idx)     = tmpExpSNR;
            fidelity_valuesExp(idx)  = tmpFidelityExp;
            SNR_valuesStd(idx)     = tmpStdSNR;
            fidelity_valuesStd(idx)  = tmpFidelityStd;
            
            % Replace only the corresponding even-numbered channel columns in the processed matrices.
            processedDataExp(:, currentCol) = processedSignalExp;
            processedDataStd(:, currentCol) = processedSignalStd;
        end
        
        % Compute average metrics across only the processed even-numbered channels
        avgRawSNR     = mean(rawSNR_values);
        avgExpSNR     = mean(SNR_valuesExp);
        avgControlSNR = mean(SNR_valuesStd);
        avgExpFid     = mean(fidelity_valuesExp);
        avgControlFid = mean(fidelity_valuesStd);
        
        % Append a new row with the computed average metrics to the aggregated results table.
        newRow = {subject_folder, activity, avgRawSNR, avgExpSNR, avgControlSNR, avgExpFid, avgControlFid};
        resultsTable = [resultsTable; newRow];
        
        % Append a new row to the subject summary table.
        % Here, we use 's' as the subject number and 'k' as the activity number.
        newSummaryRow = {s, k, avgExpSNR, avgExpFid, avgControlSNR, avgControlFid};
        subjectSummary = [subjectSummary; newSummaryRow];
        
        % Create final processed signal matrices that include the time column and only the even channels.
        % The even channels are stored in columns (evenTrials+1) because column 1 is time.
        finalExpData = [data(:, 1), processedDataExp(:, evenTrials+1)];
        finalStdData = [data(:, 1), processedDataStd(:, evenTrials+1)];
        
        % Save the processed signals if desired (optional)
        exp_data_filename = sprintf('Experimental_%s_EMG_data.csv', activity);
        writematrix(finalExpData, fullfile(subject_path, exp_data_filename));
        
        std_data_filename = sprintf('Control_%s_EMG_data.csv', activity);
        writematrix(finalStdData, fullfile(subject_path, std_data_filename));
        
        % Build up per?muscle tables for each even-numbered channel for both methods.
        for idx = 1:nEven
            channel = evenTrials(idx);
            % Experimental per?muscle metrics row
            newRowExp = {subject_folder, activity, channel, SNR_valuesExp(idx), fidelity_valuesExp(idx)};
            subjectExpTable = [subjectExpTable; newRowExp];
            % Control per?muscle metrics row
            newRowControl = {subject_folder, activity, channel, SNR_valuesStd(idx), fidelity_valuesStd(idx)};
            subjectControlTable = [subjectControlTable; newRowControl];
        end
        
    end % end activities loop
    
    % Save per?muscle metrics tables for this subject into CSV files within the metrics folder.
    exp_file = fullfile(metrics_folder, sprintf('%s_Experimental_Metrics.csv', subject_folder));
    writetable(subjectExpTable, exp_file);
    
    control_file = fullfile(metrics_folder, sprintf('%s_Control_Metrics.csv', subject_folder));
    writetable(subjectControlTable, control_file);
    
    % Save subject summary data as a text file (tab-delimited) in the metrics folder.
    summaryFileName = fullfile(metrics_folder, sprintf('%s_Summary.txt', subject_folder));
    writetable(subjectSummary, summaryFileName, 'Delimiter', '\t');
    
end % end subjects loop

%% --- Function Definitions ---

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
