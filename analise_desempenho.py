from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from etapa0.gerador_sintetico import gerar_melodia_sintetica, melodia_teste
from etapa1.filtro_fir import projetar_filtro_passa_faixa_ls, aplicar_filtro_fir
from etapa2.estimador_pitch import estimar_pitch_sinal
from etapa3.segmentador_viterbi import algoritmo_viterbi, agrupar_eventos_notas
from etapa4.exportador_midi import quantizar_ritmo

DIR_ETAPA0 = Path(__file__).resolve().parent / "etapa0" 
DIR_ETAPA2 = Path(__file__).resolve().parent / "etapa2"

def executar_benchmark_snr():
    snr_valores = [0, 5, 10, 15, 20, 25, 30]
    solvers = ['BFGS', 'CG', 'Nelder-Mead']
    resultados_acerto = {s: [] for s in solvers}
    tempos_execucao = {s: [] for s in solvers}
    
    fs = 16000
    coefs = projetar_filtro_passa_faixa_ls(fs=fs)
    
    with open(DIR_ETAPA0 / "gabarito_lugias_song.json", "r", encoding="utf-8") as f:
        gabarito = json.load(f)

    for snr in snr_valores:
        _, sinal_ruidoso, _, _ = gerar_melodia_sintetica(melodia_teste, fs=fs, snr_db=snr)
        sinal_filtrado = aplicar_filtro_fir(sinal_ruidoso, coefs)
        
        for solver in solvers:
            tempos, f0_est, t_exec = estimar_pitch_sinal(sinal_filtrado, fs, metodo_otimizacao=solver)
            seq_estados = algoritmo_viterbi(tempos, f0_est, penalidade_transicao=25.0)
            notas_seg = agrupar_eventos_notas(tempos, seq_estados)
            notas_q = quantizar_ritmo(notas_seg, bpm=96)
            
            acertos = 0
            for g in gabarito:
                t_mid = (g["t_inicio"] + g["t_fim"]) / 2.0
                nota_trans = 0
                for n in notas_q:
                    if n["t_inicio"] <= t_mid <= n["t_fim"]:
                        nota_trans = n["nota_midi"]
                        break
                if nota_trans == g["nota_midi"]:
                    acertos += 1
                    
            resultados_acerto[solver].append((acertos / len(gabarito)) * 100.0)
            tempos_execucao[solver].append(t_exec)

    plt.figure(figsize=(9, 5))
    for solver in solvers:
        plt.plot(snr_valores, resultados_acerto[solver], marker='o', linewidth=2, label=f'Solver: {solver}')
    plt.title("Taxa de Acerto vs. SNR (dB)")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Taxa de Acerto (%)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("grafico_acerto_vs_snr.png", dpi=300)
    plt.show()

def gerar_grafico_espectrograma_pitch():
    fs, sinal_ruidoso = wavfile.read(DIR_ETAPA0 / "lugias_song_15dB.wav")
    sinal_ruidoso = sinal_ruidoso.astype(np.float32) / 32767.0
    
    with open(DIR_ETAPA2 / "estimativas_pitch.json", "r") as f:
        dados = json.load(f)
        
    plt.figure(figsize=(12, 6))
    plt.specgram(sinal_ruidoso, NFFT=1024, Fs=fs, noverlap=512, cmap='magma')
    plt.plot(dados["tempos"], dados["resultados_solvers"]["BFGS"]["f0_estimado"], color='cyan', linewidth=2, label='Pitch f0(t)')
    plt.ylim(0, 1500)
    plt.title("Espectrograma e Pitch Estimado")
    plt.legend()
    plt.tight_layout()
    plt.savefig("espectrograma_pitch_tracking.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    gerar_grafico_espectrograma_pitch()
    executar_benchmark_snr()
