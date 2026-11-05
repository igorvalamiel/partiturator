import json
import struct
import numpy as np

def quantizar_ritmo(notas_segmentadas, bpm=96, divisao_subdivisao=4):
    """
    Aplica a quantização rítmica por Mínimos Quadrados / Ajuste de Grade.
    Alinha os instantes de início e fim aos pulso de tempo discretos mais próximos.
    """
    duracao_semibreve = 60.0 / bpm  # Tempo de 1 semínima em segundos
    grade_tempo = duracao_semibreve / (divisao_subdivisao / 4.0)  # Subdivisão (ex: semicolcheia)
    
    notas_quantizadas = []
    for nota in notas_segmentadas:
        if nota["nota_midi"] == 0:
            continue  # Descarta pausas na exportação de notas ativas do MIDI
            
        t_in = nota["t_inicio"]
        t_fim = nota["t_fim"]
        
        # Alinhamento à grade discreta mais próxima
        t_in_q = round(t_in / grade_tempo) * grade_tempo
        t_fim_q = round(t_fim / grade_tempo) * grade_tempo
        
        if t_fim_q <= t_in_q:
            t_fim_q = t_in_q + grade_tempo  # Duração mínima de 1 pulso
            
        notas_quantizadas.append({
            "nota_midi": int(nota["nota_midi"]),
            "t_inicio": round(t_in_q, 3),
            "t_fim": round(t_fim_q, 3),
            "duracao": round(t_fim_q - t_in_q, 3)
        })
        
    return notas_quantizadas

def criar_ficheiro_midi_puro_python(notas, caminho_saida="transcricao_lugia.mid", bpm=96):
    """
    Gera um ficheiro MIDI padrão (Format 0) sem necessidade de bibliotecas externas.
    """
    ticks_per_beat = 480
    tempo_us_per_beat = int(60_000_000 / bpm)
    
    def encode_varlen(val):
        buf = bytearray()
        while True:
            tobyte = val & 0x7F
            val >>= 7
            if val > 0:
                buf.append(tobyte | 0x80)
            else:
                buf.append(tobyte)
                break
        return bytes(reversed(buf))

    # Eventos do MIDI
    eventos = []
    for n in notas:
        pitch = n["nota_midi"]
        tick_on = int((n["t_inicio"] / (60.0 / bpm)) * ticks_per_beat)
        tick_off = int((n["t_fim"] / (60.0 / bpm)) * ticks_per_beat)
        
        eventos.append((tick_on, 'on', pitch))
        eventos.append((tick_off, 'off', pitch))
        
    # Ordena eventos pelo tempo absoluto em ticks
    eventos.sort(key=lambda x: (x[0], 0 if x[1] == 'off' else 1))
    
    track_data = bytearray()
    
    # Meta Evento: Tempo/BPM
    track_data.extend(b'\x00\xFF\x51\x03' + struct.pack('>I', tempo_us_per_beat)[1:])
    
    last_tick = 0
    for tick, tipo, pitch in eventos:
        delta_tick = tick - last_tick
        last_tick = tick
        
        track_data.extend(encode_varlen(delta_tick))
        if tipo == 'on':
            track_data.extend(bytes([0x90, pitch, 100]))  # Note On (Velocity 100)
        else:
            track_data.extend(bytes([0x80, pitch, 0]))    # Note Off
            
    # Meta Evento: End of Track
    track_data.extend(b'\x00\xFF\x2F\x00')
    
    # Construção dos cabeçalhos MIDI
    header_chunk = b'MThd' + struct.pack('>IHHH', 6, 0, 1, ticks_per_beat)
    track_chunk = b'MTrk' + struct.pack('>I', len(track_data)) + track_data
    
    with open(caminho_saida, 'wb') as f:
        f.write(header_chunk + track_chunk)

def avaliar_precisao_transcricao(notas_transcritas, gabarito_original):
    """
    Compara a transcrição obtida com o gabarito original (Etapa 0)
    e calcula a Taxa de Acerto (%) e a Matriz de Erros.
    """
    acertos = 0
    total_gabarito = len(gabarito_original)
    
    print("\n--- RELATÓRIO DE AVALIAÇÃO DE PRECISÃO ---")
    print(f"{'Nota Real':<12} | {'Nota Transcrita':<16} | {'Status':<10}")
    print("-" * 45)
    
    for i, g in enumerate(gabarito_original):
        nota_real = g["nota_midi"]
        t_mid = (g["t_inicio"] + g["t_fim"]) / 2.0
        
        # Encontra qual nota foi transcrita no instante central da nota do gabarito
        nota_encontrada = 0
        for t in notas_transcritas:
            if t["t_inicio"] <= t_mid <= t["t_fim"]:
                nota_encontrada = t["nota_midi"]
                break
                
        status = "OK" if nota_encontrada == nota_real else "ERRO"
        if status == "OK":
            acertos += 1
            
        str_real = f"MIDI {nota_real}" if nota_real > 0 else "Pausa"
        str_trans = f"MIDI {nota_encontrada}" if nota_encontrada > 0 else "Pausa"
        print(f"{str_real:<12} | {str_trans:<16} | {status:<10}")
        
    taxa_acerto = (acertos / total_gabarito) * 100.0 if total_gabarito > 0 else 0.0
    print("-" * 45)
    print(f"Taxa Global de Acerto de Notas: {taxa_acerto:.2f}% ({acertos}/{total_gabarito})")
    return taxa_acerto

# ==============================================================================
# EXECUÇÃO DA ETAPA 4
# ==============================================================================
if __name__ == "__main__":
    try:
        with open("etapa3/notas_segmentadas.json", "r", encoding="utf-8") as f:
            notas_segmentadas = json.load(f)
        with open("etapa0/gabarito_lugias_song.json", "r", encoding="utf-8") as f:
            gabarito = json.load(f)
    except FileNotFoundError as e:
        print(f"Erro ao carregar ficheiros de entrada: {e}")
        print("Certifica-te de que executaste as Etapas 0, 1, 2 e 3 antes!")
        exit()

    # 1. Aplicar Quantização Rítmica
    notas_quantizadas = quantizar_ritmo(notas_segmentadas, bpm=96)

    # 2. Exportar para Ficheiro MIDI
    nome_midi = "lugia_song_transcrito.mid"
    criar_ficheiro_midi_puro_python(notas_quantizadas, caminho_saida=nome_midi, bpm=96)
    
    # 3. Avaliar Desempenho e Gerar Métricas
    taxa_acerto = avaliar_precisao_transcricao(notas_quantizadas, gabarito)

    print(f"\n✓ Etapa 4 Concluída com Sucesso!")
    print(f"  - Ficheiro MIDI exportado: '{nome_midi}'")
    print(f"  - Ficheiro pronto para ser aberto num software de partitura (ex: MuseScore, GarageBand) ou DAW.")
