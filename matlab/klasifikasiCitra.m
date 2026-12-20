function [tonal, spasial] = klasifikasiCitra(fitur, ambang)
% Tentuin kategori citra di dua sumbu: tonal (terang/kontras) & spasial (kompleksitas)
%
% INPUT:
%   fitur  - struct hasil hitungFitur
%   ambang - struct ambang batas (diset di main_karakteristik.m)
%
% OUTPUT:
%   tonal   - 'gelap' / 'kontras_rendah' / 'kontras_tinggi' / 'normal'
%   spasial - 'sewarna' / 'bervariasi' / 'sedang'

    % sumbu tonal (gelap dicek duluan, karena citra gelap biasanya juga kontras rendah)
    if fitur.rataRata < ambang.gelap
        tonal = 'gelap';
    elseif fitur.rentang < ambang.rentangRendah
        tonal = 'kontras_rendah';
    elseif fitur.stdDev > ambang.stdTinggi
        tonal = 'kontras_tinggi';
    else
        tonal = 'normal';
    end

    % sumbu spasial (entropi DAN gradien harus sama-sama setuju)
    if fitur.entropi < ambang.entropiRendah && fitur.gradien < ambang.gradienRendah
        spasial = 'sewarna';
    elseif fitur.entropi > ambang.entropiTinggi && fitur.gradien > ambang.gradienTinggi
        spasial = 'bervariasi';
    else
        spasial = 'sedang';
    end
end
