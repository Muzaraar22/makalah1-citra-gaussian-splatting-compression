% Hitung karakteristik semua citra di data/processed, tentuin kategorinya,
% lalu simpan ke results/karakteristik.csv (dibaca 03_evaluate.py)
% Ambang batas di bawah ditala setelah lihat scatter & tabel yang muncul

clear; clc; close all;

root    = fullfile(fileparts(mfilename('fullpath')), '..');
folder  = fullfile(root, 'data', 'processed');
outFile = fullfile(root, 'results', 'karakteristik.csv');

% ambang batas kategori (HARUS sama dengan common/karakteristik.py)
ambang.gelap         = 60;    % rata-rata < ini -> gelap
ambang.rentangRendah = 100;   % rentang p5-p95 < ini -> kontras rendah
ambang.stdTinggi     = 70;    % std > ini -> kontras tinggi
ambang.gradienRendah = 0.10;  % sewarna: gradien < ini (gradien saja)
ambang.entropiTinggi = 7.3;   % bervariasi: entropi > ini DAN gradien > gradienTinggi
ambang.gradienTinggi = 0.30;

files = dir(fullfile(folder, '*.png'));
n = numel(files);
if n == 0
    error('Tidak ada citra di %s. Jalankan scripts/00_prepare_data.py dulu.', folder);
end

nama = cell(n, 1); tonal = cell(n, 1); spasial = cell(n, 1);
rataRata = zeros(n, 1); stdDev = zeros(n, 1); rentang = zeros(n, 1);
entropi = zeros(n, 1); gradien = zeros(n, 1);
entropiNorm = zeros(n, 1); gradienNorm = zeros(n, 1);

for i = 1:n
    img = imread(fullfile(folder, files(i).name));
    f = hitungFitur(img);
    [tonal{i}, spasial{i}] = klasifikasiCitra(f, ambang);
    [~, nama{i}] = fileparts(files(i).name);
    rataRata(i) = f.rataRata;
    stdDev(i)   = f.stdDev;
    rentang(i)  = f.rentang;
    entropi(i)  = f.entropi;
    gradien(i)  = f.gradien;
    entropiNorm(i) = f.entropiNorm;
    gradienNorm(i) = f.gradienNorm;
end

T = table(nama, rataRata, stdDev, rentang, entropi, gradien, entropiNorm, gradienNorm, ...
    tonal, spasial, ...
    'VariableNames', {'image', 'rataRata', 'stdDev', 'rentang', 'entropi', ...
                      'gradien', 'entropiNorm', 'gradienNorm', 'tonal', 'spasial'});
if ~exist(fullfile(root, 'results'), 'dir'), mkdir(fullfile(root, 'results')); end
writetable(T, outFile);
disp(T);
fprintf('Disimpan ke %s\n\n', outFile);

% ringkasan jumlah citra per kategori (cek dulu tiap kategori cukup isinya)
[u, ~, idx] = unique(tonal);
fprintf('Sumbu tonal:\n');
for k = 1:numel(u), fprintf('  %-15s %d citra\n', u{k}, sum(idx == k)); end
[u, ~, idx] = unique(spasial);
fprintf('Sumbu spasial:\n');
for k = 1:numel(u), fprintf('  %-15s %d citra\n', u{k}, sum(idx == k)); end

% scatter buat nala ambang spasial
figure('Name', 'Sebaran kompleksitas spasial');
hold on;
kat = {'sewarna', 'sedang', 'bervariasi'};
warna = [0.2 0.5 0.9; 0.6 0.6 0.6; 0.9 0.3 0.2];
for k = 1:numel(kat)
    m = strcmp(spasial, kat{k});
    scatter(entropi(m), gradien(m), 40, warna(k, :), 'filled', 'DisplayName', kat{k});
end
xline(ambang.entropiTinggi, '--r', 'HandleVisibility', 'off');
yline(ambang.gradienRendah, '--b', 'HandleVisibility', 'off');
yline(ambang.gradienTinggi, '--r', 'HandleVisibility', 'off');
xlabel('Entropi (bit)'); ylabel('Rata-rata gradien Sobel');
title('Kategori spasial'); legend('Location', 'best'); grid on; hold off;

% scatter buat nala ambang tonal
figure('Name', 'Sebaran karakteristik tonal');
hold on;
kat = {'gelap', 'kontras_rendah', 'normal', 'kontras_tinggi'};
warna = [0.1 0.1 0.1; 0.5 0.7 0.3; 0.6 0.6 0.6; 0.9 0.5 0.1];
for k = 1:numel(kat)
    m = strcmp(tonal, kat{k});
    scatter(rataRata(m), stdDev(m), 40, warna(k, :), 'filled', ...
        'DisplayName', strrep(kat{k}, '_', ' '));
end
xline(ambang.gelap, '--k', 'HandleVisibility', 'off');
yline(ambang.stdTinggi, '--', 'HandleVisibility', 'off');
xlabel('Rata-rata intensitas'); ylabel('Simpangan baku');
title('Kategori tonal'); legend('Location', 'best'); grid on; hold off;
