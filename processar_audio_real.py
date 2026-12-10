from pathlib import Path
import json
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from etapa1.filtro_fir import projetar_filtro_passa_faixa_ls, aplicar_filtro_fir
from etapa2.estimador_pitch import estimar_pitch_sinal
from etapa3.segmentador_viterbi import algoritmo_viterbi, agrupar_eventos_notas
from etapa4.exportador_midi import quantizar_ritmo, criar_ficheiro_midi_puro_python

def transcrever_audio_real(caminho_wav):
    fs_orig, sinal = wavfile.read(caminho_wav)
    if len(sinal.shape) > 1: 
        sinal = np.mean(sinal, axis=1)
    sinal = sinal.astype(np.float32)
    if np.max(np.abs(sinal)) > 0:
        sinal /= np.max(np.abs(sinal))
        
    if fs_orig != 16000:
        from math import gcd
        g = gcd(fs_orig, 16000)
        sinal = resample_poly(sinal, 16000 // g, fs_orig // g)
        
    fs = 16000
    coefs = projetar_filtro_passa_faixa_ls(fs=fs, f_pass_low=150, f_pass_high=3000)
    sinal_filtrado = aplicar_filtro_fir(sinal, coefs)
    
    tempos, f0_est, _ = estimar_pitch_sinal(sinal_filtrado, fs, metodo_otimizacao='BFGS')
    seq_estados = algoritmo_viterbi(tempos, f0_est, penalidade_transicao=20.0)
    notas_seg = agrupar_eventos_notas(tempos, seq_estados)
    notas_q = quantizar_ritmo(notas_seg, bpm=96)
    
    criar_ficheiro_midi_puro_python(notas_q, caminho_saida="audio_real_transcrito.mid")
    with open("notas_audio_real.json", "w", encoding="utf-8") as f:
        json.dump(notas_q, f, indent=4)
        
    print("✓ Gravação real transcrita com sucesso em 'audio_real_transcrito.mid'!")

if __name__ == "__main__":
    if Path("minha_gravacao.wav").exists():
        transcrever_audio_real("minha_gravacao.wav")
    else:
        print("Coloque o seu arquivo como 'minha_gravacao.wav' na raiz para testar com áudio real.")
