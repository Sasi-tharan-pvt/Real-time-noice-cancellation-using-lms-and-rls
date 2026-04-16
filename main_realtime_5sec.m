clc;
clear;
close all;

%% ================= PARAMETERS =================
fs = 8000;
bits = 16;
channels = 1;
duration = 5;

noise_level = 0.02;   % small artificial noise
M = 16;
mu = 0.001;
lambda = 0.999;

%% ================= RECORD =================
recObj = audiorecorder(fs,bits,channels);
disp('Record in a quiet place...');
disp('Speak clearly for 5 seconds...');
recordblocking(recObj,duration);
disp('Recording completed.');

speech = getaudiodata(recObj);
speech = speech(:);

%% ================= PREPROCESS ORIGINAL SPEECH =================
speech = speech - mean(speech);   % remove DC

% Bandpass filter for speech (approx. 300 Hz to 3400 Hz)
[b,a] = butter(4,[300 3400]/(fs/2),'bandpass');
speech = filter(b,a,speech);

% Normalize
speech = speech / (max(abs(speech)) + eps);

%% ================= ADD NOISE =================
noise = randn(size(speech));
noisy = speech + noise_level * noise;
noisy = noisy / (max(abs(noisy)) + eps);

%% ================= LMS =================
N = length(noisy);
w_lms = zeros(M,1);
lms_out = zeros(N,1);
x_pad = [zeros(M-1,1); noisy];

for n = 1:N
    x_vec = x_pad(n+M-1:-1:n);
    lms_out(n) = w_lms' * x_vec;
    err = speech(n) - lms_out(n);
    w_lms = w_lms + mu * err * x_vec;
end

lms_out = lms_out / (max(abs(lms_out)) + eps);

%% ================= RLS =================
w_rls = zeros(M,1);
rls_out = zeros(N,1);
P = 1000 * eye(M);

for n = 1:N
    x_vec = x_pad(n+M-1:-1:n);
    k = (P*x_vec) / (lambda + x_vec'*P*x_vec);
    rls_out(n) = w_rls' * x_vec;
    err = speech(n) - rls_out(n);
    w_rls = w_rls + k * err;
    P = (P - k*x_vec'*P) / lambda;
end

rls_out = rls_out / (max(abs(rls_out)) + eps);

%% ================= METRICS =================
input_snr = 10*log10(sum(speech.^2) / (sum((speech-noisy).^2) + eps));
lms_snr   = 10*log10(sum(speech.^2) / (sum((speech-lms_out).^2) + eps));
rls_snr   = 10*log10(sum(speech.^2) / (sum((speech-rls_out).^2) + eps));

mse_lms = mean((speech-lms_out).^2);
mse_rls = mean((speech-rls_out).^2);

fprintf('\n========== RESULTS ==========\n');
fprintf('Input SNR      : %.4f dB\n', input_snr);
fprintf('LMS Output SNR : %.4f dB\n', lms_snr);
fprintf('RLS Output SNR : %.4f dB\n', rls_snr);
fprintf('LMS MSE        : %.6f\n', mse_lms);
fprintf('RLS MSE        : %.6f\n', mse_rls);

if lms_snr > rls_snr
    fprintf('Better Output  : LMS\n');
else
    fprintf('Better Output  : RLS\n');
end

%% ================= PLOTS =================
t = (0:N-1)/fs;

figure;
subplot(4,1,1); plot(t,speech); title('Filtered Original Speech'); xlabel('Time (s)'); ylabel('Amp'); grid on;
subplot(4,1,2); plot(t,noisy); title('Noisy Speech'); xlabel('Time (s)'); ylabel('Amp'); grid on;
subplot(4,1,3); plot(t,lms_out); title('LMS Output'); xlabel('Time (s)'); ylabel('Amp'); grid on;
subplot(4,1,4); plot(t,rls_out); title('RLS Output'); xlabel('Time (s)'); ylabel('Amp'); grid on;

%% ================= PLAY AUDIO =================
disp('Playing filtered original speech...');
sound(speech,fs);
pause(duration+1);

disp('Playing noisy speech...');
sound(noisy,fs);
pause(duration+1);

disp('Playing LMS output...');
sound(lms_out,fs);
pause(duration+1);

disp('Playing RLS output...');
sound(rls_out,fs);
pause(duration+1);

disp('Playback completed.');