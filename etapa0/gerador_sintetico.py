import numpy as np
from scipy.io import wavfile
import json

melodia_teste = [
    # Compasso 1
    (76, 1.00),  # E5
    (79, 1.00),  # G5
    (78, 1.50),  # F#5
    (74, 0.50),  # D5

    # Compasso 2
    (76, 1.00),  # E5
    (71, 3.00),  # B4

    # Compasso 3
    (76, 1.00),  # E5
    (79, 1.00),  # G5
    (78, 1.50),  # F#5
    (71, 0.50),  # B4

    # Compasso 4
    (76, 0.50),  # E5 — Colcheia
    (79, 0.50),  # G5 — Colcheia
    (83, 3.00),  # B5 — Mínima pontuada
]

def midi_para_hz(nota_midi):
    """
    Converte o número da nota MIDI para frequência em Hertz (Hz).
    Fórmula: f = 440 * 2^((m - 69) / 12)
    """
    if nota_midi is None or nota_midi == 0:
        return 0.0  # Silêncio
    return 440.0 * (2.0 ** ((nota_midi - 69) / 12.0))

def sintetizar_nota(f0, duracao, fs=16000, harmonicos=[1.0, 0.5, 0.25, 0.1]):
    """
    Sintetiza uma única nota usando a soma de harmônicos com envelope de amplitude.
    x[n] = sum(a_h * cos(2*pi*h*f0*t + phi_h))
    """
    t = np.linspace(0, duracao, int(fs * duracao), endpoint=False)
    
    if f0 == 0.0:
        return np.zeros_like(t)
    
    sinal = np.zeros_like(t)
    
    # Soma de harmônicos (f0, 2*f0, 3*f0, ...)
    for h_idx, a_h in enumerate(harmonicos, start=1):
        freq_h = h_idx * f0
        # Evita aliasing: harmônicos acima de Nyquist (fs / 2) são ignorados
        if freq_h < fs / 2:
            fase = np.random.uniform(0, 2 * np.pi)  # Fase aleatória phi_h
            sinal += a_h * np.sin(2 * np.pi * freq_h * t + fase)
            
    # Aplica envelope suave (rampa de subida e descida) para evitar cliques
    n_samples = len(sinal)
    rampa = int(0.01 * fs)  # 10 ms de rampa
    if n_samples > 2 * rampa:
        envelope = np.ones(n_samples)
        envelope[:rampa] = np.linspace(0, 1, rampa)
        envelope[-rampa:] = np.linspace(1, 0, rampa)
        sinal *= envelope
        
    return sinal

def adicionar_ruido_awgn(sinal, snr_db):
    """
    Adiciona Ruído Branco Gaussiano (AWGN) ajustado pela SNR em dB.
    SNR_dB = 10 * log10(P_sinal / P_ruido)
    """
    # Potência do sinal
    p_sinal = np.mean(sinal ** 2)
    
    if p_sinal == 0:
        return sinal
    
    # Potência necessária do ruído
    p_ruido = p_sinal / (10.0 ** (snr_db / 10.0))
    
    # Desvio padrão do ruído gaussiano (sigma = sqrt(P_ruido))
    sigma = np.sqrt(p_ruido)
    ruido = np.random.normal(0, sigma, len(sinal))
    
    return sinal + ruido

def gerar_melodia_sintetica(lista_notas, fs=16000, snr_db=20.0):
    """
    Gera o áudio completo (limpo e ruidoso) e o gabarito.
    lista_notas: lista de tuplas (nota_midi, duracao_segundos)
    """
    sinal_limpo_list = []
    gabarito = []
    tempo_atual = 0.0
    
    for nota_midi, duracao in lista_notas:
        f0 = midi_para_hz(nota_midi)
        segmento = sintetizar_nota(f0, duracao, fs=fs)
        sinal_limpo_list.append(segmento)
        
        # Registra no gabarito
        gabarito.append({
            "nota_midi": nota_midi,
            "f0_hz": round(f0, 2),
            "t_inicio": round(tempo_atual, 3),
            "t_fim": round(tempo_atual + duracao, 3),
            "duracao": round(duracao, 3)
        })
        tempo_atual += duracao
        
    sinal_limpo = np.concatenate(sinal_limpo_list)
    sinal_ruidoso = adicionar_ruido_awgn(sinal_limpo, snr_db)
    
    # Normalização de amplitude para [-1, 1] antes de salvar
    max_amp = np.max(np.abs(sinal_ruidoso))
    if max_amp > 0:
        sinal_limpo = sinal_limpo / max_amp
        sinal_ruidoso = sinal_ruidoso / max_amp
        
    return sinal_limpo, sinal_ruidoso, gabarito, fs

# ==============================================================================
# EXECUÇÃO DE TESTE
# ==============================================================================
if __name__ == "__main__":
    # Formato: (nota_midi, duracao_em_segundos)
    melodia_teste = melodia = [
    # Compasso 1
    (76, 1.00),  # E5
    (79, 1.00),  # G5
    (78, 1.50),  # F#5
    (74, 0.50),  # D5

    # Compasso 2
    (76, 1.00),  # E5
    (71, 3.00),  # B4

    # Compasso 3
    (76, 1.00),  # E5
    (79, 1.00),  # G5
    (78, 1.50),  # F#5
    (71, 0.50),  # B4

    # Compasso 4
    (76, 0.50),  # E5 — Colcheia
    (79, 0.50),  # G5 — Colcheia
    (83, 3.00),  # B5 — Mínima pontuada
]
    
    FS = 16000       # Taxa de amostragem (16 kHz)
    SNR_TESTE = 15.0 # SNR em dB (ex: 15 dB = ruído moderado)
    
    sinal_limpo, sinal_ruidoso, gabarito, fs = gerar_melodia_sintetica(
        melodia_teste, fs=FS, snr_db=SNR_TESTE
    )
    
    # Salva os arquivos de áudio (.wav de 16 bits)
    wavfile.write("audio_limpo.wav", fs, (sinal_limpo * 32767).astype(np.int16))
    wavfile.write(f"audio_ruidoso_{int(SNR_TESTE)}dB.wav", fs, (sinal_ruidoso * 32767).astype(np.int16))
    
    # Salva o gabarito em JSON
    with open("gabarito_lugias_song.json", "w", encoding="utf-8") as f:
        json.dump(gabarito, f, indent=4, ensure_ascii=False)
        
    print(f"Áudios e gabarito gerados com sucesso!")
    print(f"  - Taxa de Amostragem: {fs} Hz")
    print(f"  - SNR configurada: {SNR_TESTE} dB")
    print(f"  - Duração total: {gabarito[-1]['t_fim']} segundos")
    print(f"  - Ficheiros salvos: 'audio_limpo.wav', 'audio_ruidoso_{int(SNR_TESTE)}dB.wav' e 'gabarito.json'")
