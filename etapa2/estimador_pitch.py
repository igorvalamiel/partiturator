import numpy as np
from scipy.io import wavfile
from scipy.optimize import minimize
import json
import time

def estimar_chute_inicial_autocorrelacao(janela, fs, fmin=80, fmax=2000):
    """
    Estima um chute inicial f0^(0) usando a Autocorrelação no domínio do tempo.
    """
    # Se a energia do frame for muito baixa, considera silêncio (0 Hz)
    energia = np.sum(janela ** 2)
    if energia < 1e-4:
        return 0.0
    
    # Autocorrelação
    r = np.correlate(janela, janela, mode='full')
    r = r[len(janela)-1:]
    
    min_lag = int(fs / fmax)
    max_lag = int(fs / fmin)
    
    if max_lag >= len(r):
        max_lag = len(r) - 1
        
    pico_lag = min_lag + np.argmax(r[min_lag:max_lag])
    
    if r[pico_lag] <= 0:
        return 0.0
        
    return fs / pico_lag

def funcao_custo_pitch(f0, mag_espectro, freqs, fs, lambda_penalidade=100.0):
    """
    Função de custo J(f0) a ser minimizada pelos solvers.
    Calcula a diferença entre o espectro real e um modelo harmónico sintético.
    """
    freq_val = f0[0]
    
    # Penalidade de limite (f_min = 80 Hz, f_max = 2000 Hz)
    penalidade = 0.0
    if freq_val < 80.0:
        penalidade += (80.0 - freq_val) ** 2
    elif freq_val > 2000.0:
        penalidade += (freq_val - 2000.0) ** 2
        
    if freq_val <= 0:
        return 1e6 + lambda_penalidade * penalidade

    # Modelo de Espectro Sintético com harmónicos em f0, 2f0, 3f0...
    espectro_modelo = np.zeros_like(mag_espectro)
    for h in range(1, 5):
        freq_h = h * freq_val
        if freq_h < fs / 2:
            # Aproximação por gaussiana centrada nas frequências harmónicas
            espectro_modelo += (1.0 / h) * np.exp(-0.5 * ((freqs - freq_h) / 10.0) ** 2)
            
    # Normalização
    if np.max(espectro_modelo) > 0:
        espectro_modelo /= np.max(espectro_modelo)
        
    erro_quadratico = np.mean((mag_espectro - espectro_modelo) ** 2)
    return erro_quadratico + lambda_penalidade * penalidade

def estimar_pitch_sinal(sinal, fs, tamanho_janela_ms=40, salto_ms=10, metodo_otimizacao='BFGS'):
    """
    Processa o sinal em janelas deslizantes e aplica o solver de otimização escolhido.
    Métodos suportados: 'BFGS', 'CG' (Gradiente Conjugado), 'Nelder-Mead' / 'GD'
    """
    tam_janela = int(fs * (tamanho_janela_ms / 1000.0))
    tam_salto = int(fs * (salto_ms / 1000.0))
    n_amostras = len(sinal)
    
    estimativas_f0 = []
    tempos = []
    
    freqs = np.fft.rfftfreq(tam_janela, d=1.0/fs)
    
    t_inicio_total = time.time()
    
    for idx in range(0, n_amostras - tam_janela, tam_salto):
        janela = sinal[idx : idx + tam_janela]
        t_atual = idx / fs
        
        # 1. Chute inicial via Autocorrelação
        f0_inicial = estimar_chute_inicial_autocorrelacao(janela, fs)
        
        if f0_inicial == 0.0:
            estimativas_f0.append(0.0)
            tempos.append(round(t_atual, 3))
            continue
            
        # TFFT da janela para a função de custo espectral
        espectro_janela = np.abs(np.fft.rfft(janela * np.hanning(tam_janela)))
        max_sp = np.max(espectro_janela)
        if max_sp > 0:
            espectro_janela /= max_sp
            
        # 2. Refinamento Iterativo via Otimização
        res = minimize(
            funcao_custo_pitch,
            x0=[f0_inicial],
            args=(espectro_janela, freqs, fs),
            method=metodo_otimizacao,
            options={'maxiter': 30, 'disp': False}
        )
        
        f0_otimizado = res.x[0] if res.success else f0_inicial
        estimativas_f0.append(float(np.clip(f0_otimizado, 0, 2000)))
        tempos.append(round(t_atual, 3))
        
    tempo_execucao = time.time() - t_inicio_total
    return np.array(tempos), np.array(estimativas_f0), tempo_execucao

# ==============================================================================
# EXECUÇÃO DA ETAPA 2
# ==============================================================================
if __name__ == "__main__":
    nome_audio_filtrado = "etapa1/lugias_song_filtrado.wav"
    
    try:
        fs, sinal = wavfile.read(nome_audio_filtrado)
        sinal = sinal.astype(np.float32) / 32767.0
    except FileNotFoundError:
        print(f"Erro: Ficheiro '{nome_audio_filtrado}' não encontrado. Corre a Etapa 1 primeiro!")
        exit()
        
    print("Iniciando a comparação dos Solvers de Otimização...")
    
    # Testar e comparar os métodos de otimização exigidos no trabalho
    metodos = ['BFGS', 'CG', 'Nelder-Mead']
    resultados = {}
    
    for metodo in metodos:
        tempos, f0_est, t_exec = estimar_pitch_sinal(sinal, fs, metodo_otimizacao=metodo)
        resultados[metodo] = {
            "tempo_execucao_s": round(t_exec, 3),
            "f0_estimado": [round(val, 2) for val in f0_est.tolist()]
        }
        print(f"  ✓ Método {metodo:12s} concluído em {t_exec:.3f} segundos.")

    # Guardar os contornos de pitch estimados em JSON
    dados_saida = {
        "tempos": [round(t, 3) for t in tempos.tolist()],
        "resultados_solvers": resultados
    }
    
    with open("estimativas_pitch.json", "w", encoding="utf-8") as f:
        json.dump(dados_saida, f, indent=4)
        
    print("\n✓ Etapa 2 Concluída com Sucesso!")
    print("  - Ficheiro salvo: 'estimativas_pitch.json'")
