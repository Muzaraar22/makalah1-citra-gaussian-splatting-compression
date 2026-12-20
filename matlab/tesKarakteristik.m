% Tes hitungFitur & klasifikasiCitra untuk satu citra:
% tampilkan citra asli, histogram (dengan rata-rata & persentil), dan peta gradien

clear; clc; close all;

root   = fullfile(fileparts(mfilename('fullpath')), '..');
folder = fullfile(root, 'data', 'processed');
files  = dir(fullfile(folder, '*.png'));
if isempty(files), error('Tidak ada citra di %s', folder); end

namaFile = files(1).name;   % ganti ke nama citra yang mau dicek
img = imread(fullfile(folder, namaFile));

ambang.gelap = 60; ambang.rentangRendah = 100; ambang.stdTinggi = 70;
ambang.gradienRendah = 0.10;
ambang.entropiTinggi = 7.3; ambang.gradienTinggi = 0.30;

f = hitungFitur(img);
[tonal, spasial] = klasifikasiCitra(f, ambang);

gray = im2uint8(rgb2gray(img));
h = imhist(gray, 256);
cdf = cumsum(h) / sum(h);
p5 = find(cdf >= 0.05, 1) - 1;
p95 = find(cdf >= 0.95, 1) - 1;

figure('Name', namaFile, 'Position', [100 100 1300 400]);

subplot(1, 3, 1);
imshow(img);
title({strrep(namaFile, '_', '\_'), sprintf('tonal: %s | spasial: %s', ...
    strrep(tonal, '_', ' '), spasial)});

subplot(1, 3, 2);
bar(0:255, h, 'BarWidth', 1, 'FaceColor', [0.4 0.4 0.4], 'EdgeColor', 'none');
hold on;
xline(f.rataRata, 'r', 'LineWidth', 1.5);
xline(p5, '--b'); xline(p95, '--b');
hold off; xlim([0 255]);
title(sprintf('Histogram | mean %.1f, std %.1f, rentang %d, entropi %.2f', ...
    f.rataRata, f.stdDev, f.rentang, f.entropi));

subplot(1, 3, 3);
imshow(imgradient(im2double(gray), 'sobel'), []);
title({sprintf('Magnitudo gradien Sobel | rata-rata %.3f', f.gradien), ...
    sprintf('pembanding (kontras dinormalisasi): gradien %.3f, entropi %.2f', ...
    f.gradienNorm, f.entropiNorm)});
