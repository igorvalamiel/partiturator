import json
import numpy as np

def midi_para_hz(nota_midi):
    if nota_midi == 0:
        return 0.0
    return 440.0 * (2.0 ** ((nota_midi - 69) / 12.0))

def algoritmo_viterbi(tempos, estimativas_f0, pauta_midi=range(55, 89), penalidade_transicao=20.0):
    """
    Aplica o Algoritmo de Viterbi para encontrar a sequência ótima de notas MIDI.
    
    Parâmetros:
      tempos: array de timestamps dos frames
      estimativas_f0: array de frequências fundamentais estimadas na Etapa 2
      pauta_midi: alcance de notas a considerar (ex: G3 a F6)
      penalidade_transicao: custo aplicado quando há mudança de nota entre frames
    """
    estados = [0] + list(pauta_midi)  # Estado 0 = Silêncio/Pausa
    n_estados = len(estados)
    n_frames = len(estimativas_f0)
    
    freqs_estados = np.array([midi_para_hz(m) for m in estados])
    
    # Matrizes de Programação Dinâmica
    custo_acumulado = np.full((n_frames, n_estados), np.inf)
    caminho = np.zeros((n_frames, n_estados), dtype=int)
    
    # Condição Inicial (Frame 0)
    f0_0 = estimativas_f0[0]
    for s_idx, s in enumerate(estados):
        if s == 0:
            custo_acumulado[0, s_idx] = 0.0 if f0_0 < 50 else 15.0
        else:
            custo_acumulado[0, s_idx] = (f0_0 - freqs_estados[s_idx])**2 / 100.0 if f0_0 > 50 else 50.0

    # Iteração no Tempo (Passo à frente do Viterbi)
    for t in range(1, n_frames):
        f0_t = estimativas_f0[t]
        
        for s_idx, s in enumerate(estados):
            # Custo de emissão
            if s == 0:
                custo_emissao = 0.0 if f0_t < 50 else 15.0
            else:
                if f0_t > 50:
                    custo_emissao = ((f0_t - freqs_estados[s_idx]) ** 2) / 100.0
                else:
                    custo_emissao = 50.0
            
            # Penalidade de transição de estado (mudança de nota)
            custos_trans = np.full(n_estados, penalidade_transicao)
            custos_trans[s_idx] = 0.0  # Manter a mesma nota não tem penalidade
            
            custos_totais = custo_acumulado[t-1, :] + custos_trans + custo_emissao
            min_idx = np.argmin(custos_totais)
            
            custo_acumulado[t, s_idx] = custos_totais[min_idx]
            caminho[t, s_idx] = min_idx

    # Backtracking (Recuperação da Trajetória Ótima)
    melhor_caminho_idx = np.zeros(n_frames, dtype=int)
    melhor_caminho_idx[-1] = np.argmin(custo_acumulado[-1, :])
    
    for t in range(n_frames - 2, -1, -1):
        melhor_caminho_idx[t] = caminho[t+1, melhor_caminho_idx[t+1]]
        
    sequencia_estados = [estados[idx] for idx in melhor_caminho_idx]
    return sequencia_estados

def agrupar_eventos_notas(tempos, sequencia_estados):
    """
    Converte a sequência de estados frame-a-frame numa lista de eventos de notas com (nota_midi, t_inicio, t_fim).
    """
    eventos = []
    if len(sequencia_estados) == 0:
        return eventos
        
    dt = tempos[1] - tempos[0] if len(tempos) > 1 else 0.01
    estado_atual = sequencia_estados[0]
    t_inicio = tempos[0]
    
    for i in range(1, len(sequencia_estados)):
        if sequencia_estados[i] != estado_atual:
            t_fim = tempos[i]
            duracao = t_fim - t_inicio
            if duracao >= 0.08:  # Descarta instabilidades menores que 80 ms
                eventos.append({
                    "nota_midi": int(estado_atual),
                    "f0_hz": round(midi_para_hz(estado_atual), 2),
                    "t_inicio": round(t_inicio, 3),
                    "t_fim": round(t_fim, 3),
                    "duracao": round(duracao, 3)
                })
            estado_atual = sequencia_estados[i]
            t_inicio = tempos[i]
            
    # Último evento
    t_fim = tempos[-1] + dt
    eventos.append({
        "nota_midi": int(estado_atual),
        "f0_hz": round(midi_para_hz(estado_atual), 2),
        "t_inicio": round(t_inicio, 3),
        "t_fim": round(t_fim, 3),
        "duracao": round(t_fim - t_inicio, 3)
    })
    
    return eventos

# ==============================================================================
# EXECUÇÃO DA ETAPA 3
# ==============================================================================
if __name__ == "__main__":
    nome_ficheiro_pitch = "etapa2/estimativas_pitch.json"
    
    try:
        with open(nome_ficheiro_pitch, "r", encoding="utf-8") as f:
            dados = json.load(f)
    except FileNotFoundError:
        print(f"Erro: Ficheiro '{nome_ficheiro_pitch}' não encontrado. Corre a Etapa 2 primeiro!")
        exit()
        
    tempos = dados["tempos"]
    # Utiliza as estimativas do solver BFGS por padrão
    f0_estimados = dados["resultados_solvers"]["BFGS"]["f0_estimado"]
    
    print("Aplicando o Algoritmo de Viterbi para segmentação de notas...")
    
    # 1. Obter sequência ótima de estados por Viterbi
    sequencia_estados = algoritmo_viterbi(tempos, f0_estimados, penalidade_transicao=25.0)
    
    # 2. Agrupar em eventos discretos de notas
    notas_segmentadas = agrupar_eventos_notas(tempos, sequencia_estados)
    
    # 3. Guardar o resultado
    with open("notas_segmentadas.json", "w", encoding="utf-8") as f:
        json.dump(notas_segmentadas, f, indent=4, ensure_ascii=False)
        
    print(f"✓ Etapa 3 Concluída com Sucesso!")
    print(f"  - Total de eventos de notas/pausas identificados: {len(notas_segmentadas)}")
    print(f"  - Ficheiro guardado: 'notas_segmentadas.json'")
