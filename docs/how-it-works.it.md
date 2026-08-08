# Come funziona davvero la pipeline

Questa pagina racconta il lavoro tecnico senza nascondere i compromessi. Il
risultato importante non è «due GPU diventano magicamente una GPU da 48 GB».
Il risultato osservato è più preciso: abbiamo costruito un percorso H3 che
assegna esplicitamente dati e calcolo alle due schede fisiche, evita la
materializzazione completa dei checkpoint in normali tensori CPU e cambia
componente residente tra le fasi.

## Flusso completo

```text
checkpoint FL2VA INT8 ConvRot
            |
            | sharding offline, senza dequantizzazione
            v
      rank 0          rank 1
     11.33 GB         9.73 GB
        |                |
        v                v
      GPU 0 <--- P2P ---> GPU 1
          DiT tensor-parallel
                 |
                 v
        latenti video + audio
                 |
          +------+------+
          |             |
     video VAE      audio VAE
       GPU 0          GPU 1
          |             |
          +------+------+
                 v
      H3 1344x768 / 124 frame
                 |
       SeedVR2, finestre temporali
                 |
                 v
      2560x1440 HEVC Main 10
```

L'encoder del prompt precede questo flusso: viene caricato su GPU 0, produce il
conditioning necessario e viene rilasciato prima di pubblicare la coppia DiT.

## 1. Perché due GPU

Il solo checkpoint DiT originale pesa 20,970,379,616 byte. In teoria è meno dei
24 GB nominali di una RX 7900 XTX, ma il file non è l'intero costo di runtime:
servono anche allocazioni del modello, attivazioni, latenti, workspace dei
kernel e margine per il driver. Inoltre l'encoder pesa circa 15.7 GB e il video
VAE circa 5.2 GB.

Una strategia single-GPU potrebbe usare offload aggressivo o continue
ricariche, ma sarebbe contraria all'obiettivo sperimentale di tenere dati e
calcolo sul dispositivo. La coppia dà margine di capacità e permette di
dividere il DiT. Non abbiamo ancora misurato un'accelerazione rispetto a una
baseline single-GPU equivalente, quindi «due GPU» qui significa capacità e
placement esplicito, non raddoppio dimostrato delle prestazioni.

## 2. Sharding del checkpoint

Lo sharder lavora offline sul file FL2VA pruned INT8 tensorwise ConvRot-256.
Non dequantizza e non requantizza i pesi:

- Q, K, V e le proiezioni FFN-up vengono separate lungo le righe e conservate
  nell'ordine locale necessario a ciascun rank;
- attention-out e FFN-down vengono divise lungo le colonne;
- lo stato per blocco che serve a entrambi i rank viene replicato;
- header, offset, dimensioni e hash vengono verificati prima della pubblicazione;
- l'output usa creazione no-overwrite e pubblicazione atomica.

Il risultato osservato è:

| Artefatto | Dimensione | SHA-256 |
| --- | ---: | --- |
| rank 0 | 11,331,569,704 byte | `9d55809c53bcf88abdc35a3662746e33a0d3badee913bffc2756c5f7c5bd5a41` |
| rank 1 | 9,729,256,848 byte | `b559045bc180d72eddcfd4f9ac213e169a9d956b14197cb69b2c70b73a3157a7` |
| manifest TP2 | 1,470 byte | `a24e1889639201f5864e77502c68eb81980812ea300079f82366fa0f245c5bbe` |

Gli shard sono artefatti derivati del modello e **non** vengono distribuiti.

## 3. Caricamento con RAM host contenuta

Il percorso ordinario di molti loader è concettualmente:

```text
file -> oggetto/tensore CPU completo -> copia in VRAM
```

Per checkpoint di decine di gigabyte questo può riempire la RAM prima ancora
che la GPU inizi a lavorare. Il nostro percorso apre il file in modo
controllato, valida descrittori e intervalli e usa l'operatore nativo
`torch.ops.kilo48.read_file_exact_many_` per riempire allocazioni con owner
fisico determinato. In questo modo non nasce un normale state-dict completo in
RAM.

Questa frase va interpretata con precisione: «non materializziamo il checkpoint
completo come tensore CPU» non significa «zero byte passano mai dalla RAM».
Page cache, buffer del filesystem, staging del driver e strutture Python
esistono ancora. Per poter dire “direct-to-VRAM” o “zero-copy” servirebbero
tracce I/O e memoria più forti di quelle raccolte finora.

Il backend nativo oggi contiene anche molte funzioni KILO48 non necessarie al
solo H3. È stato congelato come sorgente di riferimento per riprodurre il run;
la release pulita dovrebbe estrarre il solo seam AIS in un'estensione piccola,
revisionabile e testabile separatamente.

## 4. Encoder come fase

Il text encoder Qwen3-VL 32B NVFP4/AWQ pesa 15,687,142,551 byte. Nel run
osservato viene caricato direttamente su GPU 0, produce i conditioning video e
audio e viene poi distrutto. Le radici Python, gli owner e gli eventi vengono
trattenuti fino all'acknowledgement della fase, così una cancellazione non può
liberare memoria ancora in uso asincrono.

Questa scelta è essenziale: encoder + DiT rank 0 + video VAE superano da soli
la capacità fisica della GPU 0, prima ancora dei workspace.

## 5. DiT tensor-parallel

MiniMax H3 usa 50 blocchi nel percorso testato. Ogni blocco possiede due
istanze locali, una per rank. Il flusso ristretto implementato è:

1. lo stato d'ingresso, il time embedding e RoPE partono sulla root GPU 0;
2. una peer copy li rende disponibili sulla GPU 1;
3. ogni rank calcola localmente la propria porzione di attention;
4. il risultato del rank 1 viene copiato sulla root e sommato in-place al rank
   0;
5. lo stato aggiornato viene trasmesso alla GPU 1;
6. lo stesso schema si ripete per l'MLP;
7. il risultato del blocco diventa l'ingresso del successivo.

Non è un `all_reduce` generico: è un seam a due rank, root-oriented, che usa
peer access, copie esplicite, eventi e stream predefiniti. Ogni tensore viene
controllato per device e ownership. Le due GPU devono essere distinte, visibili
e P2P-capable.

Il vantaggio di questa semplicità è che la semantica è leggibile. Il costo è
che la root e le copie possono diventare il collo di bottiglia. Scheduler,
stream multipli, overlap comunicazione/calcolo e collettive ottimizzate sono
ipotesi future: non fanno parte del risultato validato.

## 6. Lifecycle e fail-closed

Il problema più difficile non è solo moltiplicare matrici: è sapere quando una
memoria può essere distrutta. Kernel e copie HIP sono asincroni. Se un owner
sparisce mentre una coda lo usa, il risultato può essere corruzione silenziosa,
crash del processo o fault della GPU.

Per questo la build introduce:

- transazioni di pubblicazione della coppia di owner;
- lease che restano vivi durante la generazione;
- eventi di completamento e acknowledgement;
- rollback che ripristina l'esatto stato precedente;
- quarantena quando non è possibile dimostrare un cleanup corretto;
- rifiuto esplicito di stream, device, shape o versione non supportati.

La via pubblica è ancora chiusa. Il canary riuscito ha chiamato una funzione
privata `_unpublished`; questo è accettabile come prova di ricerca, non come
interfaccia community.

## 7. Decode video e audio

Dopo il sampling la coppia DiT viene rilasciata. Il video VAE FP16 viene
assegnato a GPU 0 e l'audio VAE FP32 a GPU 1. Il risultato restituito dal run
aveva video su `cuda:0` e audio su `cuda:1`. Questo dimostra il placement degli
output osservati, non calcolo simultaneo perfetto né scaling generale.

Il clip nativo verificato contiene 124 frame a 24 fps, cioè 5.1667 secondi, a
1344x768 con audio stereo 32 kHz.

## 8. SeedVR2 in memoria limitata

L'upscale usa finestre esterne di 9 frame (`4n+1`): due frame di contesto a
sinistra, cinque frame posseduti, due a destra. L'ultima finestra possiede
quattro frame. Venticinque finestre coprono ogni indice da 0 a 123 una sola
volta nell'output.

Questo limita la forma temporale inviata a ComfyUI, ma ha un costo:

- 25 x 9 = 225 frame-slot inferiti per produrre 124 frame, circa `1.81x`;
- includendo warm-up e preflight il lavoro sale a circa `2.07x`;
- le finestre esterne vengono unite con tagli netti ogni cinque frame;
- l'overlap Hann del nodo SeedVR2 riguarda gli eventuali chunk latenti interni,
  non fonde questi 24 confini esterni.

Nel singolo clip i confini sospetti sono stati ispezionati e non mostravano un
taglio evidente, ma questo non prova assenza di seam su altri contenuti. Il
runner v0 conserva quindi il contratto esatto validato e dichiara il limite,
invece di nasconderlo.

## 9. Encoding finale e incidente RAM

Il master è stato codificato con `libx265`, preset slow, CRF 12, HEVC Main 10,
BT.709 limited range. Il processo finale ha usato fino a 71 thread e si è
sovrapposto al servizio ComfyUI residente e a circa 1.67 GB di PNG intermedi.

I cgroup del runner e di ComfyUI hanno entrambi riportato `0 B` di swap peak,
ma lo `SwapFree` globale è sceso di circa 2.46 GiB. L'evento è iniziato prima
dello stop di ComfyUI; quindi non possiamo attribuirlo al teardown. La causa
plausibile è pressione combinata di servizio, page cache e x265, ma resta
un'ipotesi da verificare con A/B controllati.

Conseguenza corretta: il video è un candidato tecnico riuscito, mentre il gate
di promozione memoria è fallito.

## 10. Tempi osservati

| Lavoro riuscito | Tempo wall |
| --- | ---: |
| H3 nativo, 20 step | 1,438.238 s, circa 23m58s |
| SeedVR2 + encode finale | 64m11s |
| Percorso neurale riuscito | circa 1h28m |
| Campagna completa incluse preparazione e revisioni | circa 2h17m |

È un solo campione. Non sono benchmark, medie né previsioni universali.

## 11. Cosa significa “persistente” nel prossimo design

Non possiamo tenere simultaneamente tutti i componenti su GPU 0. Possiamo però
evitare di ripetere inutilmente i caricamenti tra più shot:

```text
encoder: carica una volta -> condiziona N shot -> rilascia
DiT pair: carica una volta -> campiona N shot in sequenza -> rilascia
VAE pair: carica una volta -> decodifica N shot -> rilascia
```

Questa è persistenza **per fase**, non “modello intero sempre residente”. Il
primo esperimento sensato è `N=2`, con rollback se uno shot fallisce. Non è
ancora implementato.

## 12. Le lezioni più importanti

1. capacità multi-GPU e velocità multi-GPU sono problemi diversi;
2. eliminare un grande tensore CPU è utile, ma non elimina page cache e staging;
3. ownership, eventi e rollback sono parte dell'algoritmo, non accessori;
4. una pipeline può produrre un buon artefatto e fallire comunque un gate di
   sistema;
5. il modo corretto di aiutare la community è pubblicare hash, fallimenti e
   limiti insieme al codice.

## Riferimenti primari

- [Workflow ufficiali MiniMax H3 in ComfyUI](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)
- [ComfyUI al commit usato](https://github.com/comfyanonymous/ComfyUI/tree/344b43989e8c56b5bb4a66cf028c834192ab59dd)
- [SeedVR2 ufficiale](https://github.com/ByteDance-Seed/SeedVR)
- [Documentazione Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)
- [Documentazione x265](https://x265.readthedocs.io/en/3.2.1/cli.html)
