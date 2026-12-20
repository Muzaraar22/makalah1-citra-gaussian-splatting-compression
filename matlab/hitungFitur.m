function fitur = hitungFitur(img)
% Hitung fitur karakteristik citra buat nentuin kategori tonal & spasial
% Semua fitur untuk klasifikasi dari citra keabuan apa adanya (PSNR/MSE juga di nilai
% piksel asli). Versi ternormalisasi kontras (stretch persentil 1-99) hanya pembanding:
% normalisasi memperkuat noise di citra berentang sempit (kabut, tembok)
%
% INPUT:
%   img   - citra RGB atau grayscale (uint8)
%
% OUTPUT:
%   fitur - struct berisi:
%           rataRata    - rata-rata intensitas (0-255)
%           stdDev      - simpangan baku intensitas (0-255)
%           rentang     - jarak persentil 5% ke 95% dari histogram (0-255)
%           entropi     - entropi histogram (bit)
%           gradien     - rata-rata magnitudo gradien Sobel (citra skala 0-1)
%           entropiNorm - entropi citra ternormalisasi kontras (pembanding)
%           gradienNorm - gradien citra ternormalisasi kontras (pembanding)

    img = im2uint8(img);
    if size(img, 3) == 3
        gf = rgb2gray(im2double(img)) * 255;   % keabuan float, belum dibulatkan
    else
        gf = double(img);
    end
    gray = uint8(gf);                          % uint8() membulatkan, sama dengan rgb2gray uint8
    x = double(gray(:));
    % bulatkan ke 6 desimal: piksel abu murni (R=G=B) jatuh tepat di x.5 setelah stretch,
    % dan error 1e-16 dari urutan operasi beda antara MATLAB & Python menentukan arah
    % pembulatannya. Setelah ini semua operasi deterministik -> hasil identik dengan Python
    gf = round(gf * 1e6) / 1e6;

    fitur.rataRata = mean(x);
    fitur.stdDev   = std(x, 1);   % std populasi, biar sama dengan versi Python

    % histogram -> persentil (imhist boleh diganti Histogram.m buatan sendiri)
    h   = imhist(gray, 256);
    cdf = cumsum(h / sum(h));
    p1  = find(cdf >= 0.01, 1) - 1;   % -1 karena indeks MATLAB mulai dari 1
    p5  = find(cdf >= 0.05, 1) - 1;
    p95 = find(cdf >= 0.95, 1) - 1;
    p99 = find(cdf >= 0.99, 1) - 1;
    fitur.rentang = p95 - p5;

    % contrast stretching pada keabuan float (kalau pada uint8, entropi tidak berubah
    % karena level cuma dipetakan ulang satu-satu)
    gs = min(max((gf - p1) / max(p99 - p1, 1), 0), 1);

    fitur.entropi     = entropiHist(gray);
    fitur.gradien     = mean(imgradient(im2double(gray), 'sobel'), 'all');
    fitur.entropiNorm = entropiHist(uint8(gs * 255));
    fitur.gradienNorm = mean(imgradient(gs, 'sobel'), 'all');
end


function e = entropiHist(g)
% Entropi histogram 256 bin
%
% INPUT:
%   g - citra uint8
%
% OUTPUT:
%   e - entropi (bit)

    p = imhist(g, 256);
    p = p / sum(p);
    p = p(p > 0);
    e = -sum(p .* log2(p));
end
