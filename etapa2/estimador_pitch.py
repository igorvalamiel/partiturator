from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.optimize import minimize
import json
import time

DIR_ETAPA1 = Path(__file__).resolve().parent.parent / "etapa1"
DIR_ETAPA2 = Path(__file__).resolve().parent

def estimar_chute_inicial_autocorrelacao(janela, fs, fmin=80, fmax=2000):
    energia = np.sum(janela ** 2)
    if energia < 1e-4:
        return 0.0
    r = np.correlate(janela, janela, mode='full')[len(janela)-1:]
    min_lag = int(fs / fmax)
    max_lag = min(int(fs / fmin), len(r) - 1)
    
    if max_lag <= min_lag:
        return 0.0
        
    pico_lag = min_lag + np.argmax(r[min_lag:max_lag])
    return fs / pico_lag if r[pico_lag] > 0 else 0.0

def funcao_custo_pitch(f0, mag_espectro, freqs, fs, lambda_penalidade=10.0):
    freq_val = float(f0[0]) if isinstance(f0, (list, np.ndarray)) else float(f0)
    
    if freq_val <= 0:
        return 1e6

    # Penalidade quadrática contínua fora da faixa [80, 2000] Hz
    penalidade = 0.0
    if freq_val < 80.0:
        penalidade = (80.0 - freq_val) ** 2
    elif freq_val > 2000.0:
        penalidade = (freq_val - 2000.0) ** 2

    # Modelo harmônico sintético
    espectro_modelo = np.zeros_like(mag_espectro)
    for h in range(1, 5):
        freq_h = h * freq_val
        if freq_h < fs / 2:
            espectro_modelo += (1.0 / h) * np.exp(-0.5 * ((freqs - freq_h) / 10.0) ** 2)
            
    max_mod = np.max(espectro_modelo)
    if max_mod > 0:
        espectro_modelo /= max_mod
        
    erro = np.mean((mag_espectro - espectro_modelo) ** 2)
    return erro + lambda_penalidade * penalidade

def estimar_pitch_sinal(sinal, fs, tamanho_janela_ms=40, salto_ms=10, metodo_otimizacao='BFGS'):
    tam_janela = int(fs * (tamanho_janela_ms / 1000.0))
    tam_salto = int(fs * (salto_ms / 1000.0))
    n_amostras = len(sinal)
    
    estimativas_f0, tempos = [], []
    freqs = np.fft.rfftfreq(tam_janela, d=1.0/fs)
    t_inicio_total = time.time()
    
    # Opções ajustadas para evitar travamento na busca de linha (line search)
    options_dict = {'maxiter': 25, 'disp': False}
    if metodo_otimizacao in ['BFGS', 'CG']:
        options_dict.update({'eps': 1.0, 'gtol': 1e-2})
    
    for idx in range(0, n_amostras - tam_janela, tam_salto):
        janela = sinal[idx : idx + tam_janela]
        t_atual = idx / fs
        f0_inicial = estimar_chute_inicial_autocorrelacao(janela, fs)
        
        if f0_inicial == 0.0:
            estimativas_f0.append(0.0)
            tempos.append(round(t_atual, 3))
            continue
            
        espectro_janela = np.abs(np.fft.rfft(janela * np.hanning(tam_janela)))
        max_sp = np.max(espectro_janela)
        if max_sp > 0:
            espectro_janela /= max_sp
            
        try:
            res = minimize(
                funcao_custo_pitch, x0=[f0_inicial],
                args=(espectro_janela, freqs, fs), method=metodo_otimizacao,
                options=options_dict
            )
            f0_otimizado = res.x[0] if (res.success and np.isfinite(res.x[0])) else f0_inicial
        except Exception:
            f0_otimizado = f0_inicial
            
        estimativas_f0.append(float(np.clip(f0_otimizado, 0, 2000)))
        tempos.append(round(t_atual, 3))
        
    return np.array(tempos), np.array(estimativas_f0), time.time() - t_inicio_total

if __name__ == "__main__":
    caminho_filtrado = DIR_ETAPA1 / "lugias_song_filtrado.wav"
    try:
        fs, sinal = wavfile.read(caminho_filtrado)
        sinal = sinal.astype(np.float32) / 32767.0
    except FileNotFoundError:
        print(f"Erro: Ficheiro '{caminho_filtrado}' não encontrado. Execute a Etapa 1 primeiro!")
        exit()
        
    resultados = {}
    for metodo in ['BFGS', 'CG', 'Nelder-Mead']:
        tempos, f0_est, t_exec = estimar_pitch_sinal(sinal, fs, metodo_otimizacao=metodo)
        resultados[metodo] = {
            "tempo_execucao_s": round(t_exec, 3),
            "f0_estimado": [round(val, 2) for val in f0_est.tolist()]
        }
        print(f"  ✓ Solver {metodo:12s} concluído em {t_exec:.2f}s")
        
    with open(DIR_ETAPA2 / "estimativas_pitch.json", "w", encoding="utf-8") as f:
        json.dump({"tempos": [round(t, 3) for t in tempos.tolist()], "resultados_solvers": resultados}, f, indent=4)
        
    print(f"\n✓ Etapa 2 concluída: 'estimativas_pitch.json' salvo em {DIR_ETAPA2}")
    