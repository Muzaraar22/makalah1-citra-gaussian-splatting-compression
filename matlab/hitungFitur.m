function fitur = hitungFitur(img)
% Hitung fitur karakteristik citra buat nentuin kategori tonal & spasial
%
% INPUT:
%   img   - citra RGB atau grayscale (uint8)
%
% OUTPUT:
%   fitur - struct berisi:
%           rataRata - rata-rata intensitas (0-255)
%           stdDev   - simpangan baku intensitas (0-255)
%           rentang  - jarak persentil 5% ke 95% dari histogram (0-255)
%           entropi  - entropi histogram (bit)
%           gradien  - rata-rata magnitudo gradien Sobel (citra skala 0-1)

    if size(img, 3) == 3
        gray = rgb2gray(img);
    else
        gray = img;
    end
    gray = im2uint8(gray);
    x = double(gray(:));

    fitur.rataRata = mean(x);
    fitur.stdDev   = std(x, 1);   % std populasi, biar sama dengan versi Python

    % histogram -> persentil & entropi (imhist boleh diganti Histogram.m buatan sendiri)
    h   = imhist(gray, 256);
    p   = h / sum(h);
    cdf = cumsum(p);
    p5  = find(cdf >= 0.05, 1) - 1;   % -1 karena indeks MATLAB mulai dari 1
    p95 = find(cdf >= 0.95, 1) - 1;
    fitur.rentang = p95 - p5;

    pNol = p(p > 0);
    fitur.entropi = -sum(pNol .* log2(pNol));

    % energi gradien pakai Sobel
    gmag = imgradient(im2double(gray), 'sobel');
    fitur.gradien = mean(gmag(:));
end
