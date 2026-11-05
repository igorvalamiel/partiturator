import numpy as np
from scipy.io import wavfile
from scipy.signal import firls, filtfilt, freqz
import json

def projetar_filtro_passa_faixa_ls(fs=16000, f_pass_low=200, f_pass_high=2500, numtaps=101):
    """
    Projeta um filtro FIR Passa-Faixa usando o método de Mínimos Quadrados (Least Squares).
    
    Parâmetros:
      fs: taxa de amostragem em Hz
      f_pass_low: frequência de corte inferior da faixa de passagem (Hz)
      f_pass_high: frequência de corte superior da faixa de passagem (Hz)
      numtaps: ordem do filtro (deve ser ímpar para fase linear Tipo I)
    """
    nyq = fs / 2.0
    
    # Bandas de frequência: [Stop1_low, Stop1_high, Pass_low, Pass_high, Stop2_low, Stop2_high]
    # Transição suave de 50 Hz nas bordas
    f_stop_low = max(0, f_pass_low - 50)
    f_stop_high = min(nyq - 50, f_pass_high + 300)
    
    bands = [0, f_stop_low, f_pass_low, f_pass_high, f_stop_high, nyq]
    desired = [0, 0, 1, 1, 0, 0]  # Ganho 0 nas faixas de rejeição, 1 na faixa de passagem
    
    # Mínimos Quadrados (scipy.signal.firls resolve a minimização quadrática)
    coeficientes = firls(numtaps, bands, desired, fs=fs)
    return coeficientes

def aplicar_filtro_fir(sinal, coeficientes):
    """
    Aplica o filtro FIR utilizando filtragem bidirecional (filtfilt)
    para garantir FASE ZERO e evitar atraso temporal no sinal.
    """
    sinal_filtrado = filtfilt(coeficientes, 1.0, sinal)
    return sinal_filtrado

# ==============================================================================
# EXECUÇÃO DA ETAPA 1
# ==============================================================================
if __name__ == "__main__":
    nome_audio_ruidoso = "etapa0/lugias_song_15dB.wav"
    
    try:
        fs, sinal_ruidoso = wavfile.read(nome_audio_ruidoso)
        # Converter para float no intervalo [-1, 1]
        sinal_ruidoso = sinal_ruidoso.astype(np.float32) / 32767.0
    except FileNotFoundError:
        print(f"Erro: Ficheiro '{nome_audio_ruidoso}' não encontrado. Corre a Etapa 0 primeiro!")
        exit()
        
    # 1. Projetar Filtro via Mínimos Quadrados (Otimização COS360)
    NUMTAPS = 101  # Ordem do filtro
    coeficientes = projetar_filtro_passa_faixa_ls(fs=fs, f_pass_low=200, f_pass_high=2500, numtaps=NUMTAPS)
    
    # 2. Aplicar Filtragem no Áudio Ruidoso
    sinal_filtrado = aplicar_filtro_fir(sinal_ruidoso, coeficientes)
    
    # Normalização de segurança
    max_amp = np.max(np.abs(sinal_filtrado))
    if max_amp > 0:
        sinal_filtrado = sinal_filtrado / max_amp

    # 3. Guardar Áudio Filtrado
    nome_saida = "lugias_song_filtrado.wav"
    wavfile.write(nome_saida, fs, (sinal_filtrado * 32767).astype(np.int16))
    
    print(f"✓ Etapa 1 Concluída com Sucesso!")
    print(f"  - Filtro FIR (Mínimos Quadrados) de Ordem {NUMTAPS}")
    print(f"  - Faixa de Passagem: 200 Hz a 2500 Hz (Cobre as notas do Si4 ao Si5 e harmónicos)")
    print(f"  - Ficheiro guardado: '{nome_saida}'")
