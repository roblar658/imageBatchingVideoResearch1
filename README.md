# Delta-Canonical Huffman (DCH) — Bilde-Batch-Eksperimenter (8, 16, 32 og 64 bit)

<img width="959" height="563" alt="image" src="https://github.com/user-attachments/assets/bfa63c9b-b10d-4c53-a77a-978c05db978c" />

## IEEE Raport

> **IEEE Teknisk Rapport (engelsk, 2 kolonner, 16 sider):** [dch_batch_ieee_paper.pdf](dch_batch_ieee_paper.pdf) | LaTeX-kilde: [dch_batch_ieee_paper.tex](dch_batch_ieee_paper.tex) — forfatter *Gemini, AI made by Google*, med 6 teoremer, 2 lemmaer, komplette bevis, og alle 8 tabeller + 6 figurer etter referansene.

Dette frittstående eksperimentprosjektet utvider Delta-Canonical Huffman-strømmekodeken fra `C:\dev\delta_huffman_video_natur` (som ligger helt urørt) ved å pakke $`k = W / 8`$ påfølgende 8-bits videobilder inn i ett felles $`W`$-bits heltall per piksel-kanal, for $`W \in \{8, 16, 32, 64\}`$.

Selve DCH-arkitekturen er identisk med originalen — temporal differanse modulo 256, eksponentiell glidende gjennomsnitt (EMA) med `stability = 0.35`, lengdebegrenset kanonisk Huffman med eksakt heltalls Kraft-budsjett, 3-veis kostnadsdrevet modusvalg (`KEEP_PREV`, `DELTA_UPDATE`, `FULL_TABLE`), ekte lokal TCP-strømming (`127.0.0.1`, `TCP_NODELAY`), CRC32-verifisering per batch og anomalideteksjon — bortsett fra at symbolene nå er bit-pakkede bilde-batches.

---

## 1. Bit-pakking og matematisk modell

For $`k = W / 8`$ påfølgende bilder $`F_0, F_1, \dots, F_{k-1}`$ (hvert med $`N = 128 \times 96 \times 3 = 36\,864`$ bytes), legges bilde $`j`$ i byte-felt $`j`$ av det samme heltallet ved posisjon $`i \in \{0, \dots, N - 1\}`$:

```math
w_i = \sum_{j=0}^{k-1} \left( F_j[i] \ll 8j \right), \qquad w_i \in \{0, 1, \dots, 2^{8k} - 1\}
```

| Ordbredde $`W`$ | Bilder/batch $`k`$ | Bit-plassering (little-endian byte-lanes) | Maks alfabetstørrelse | Huffman-gulv $`1/k`$ (bit/byte) | Lengdegrense $`L_{\max}`$ |
|---:|---:|---|---:|---:|---:|
| **8-bit** | 1 | `F0[i]` | $`2^8 = 256`$ | `1.000` | 15 (4-bit lengde) |
| **16-bit** | 2 | `F0[i] \| (F1[i] << 8)` | $`2^{16} = 65\,536`$ | `0.500` | 20 (5-bit lengde) |
| **32-bit** | 4 | `F0[i] \| (F1[i]<<8) \| (F2[i]<<16) \| (F3[i]<<24)` | $`2^{32}`$ | `0.250` | 20 (5-bit lengde) |
| **64-bit** | 8 | `sum(Fj[i] << (8*j) for j in 0..7)` | $`2^{64}`$ | `0.125` | 20 (5-bit lengde) |

Delvise slutt-batches (når antall bilder ikke er delelig på $`k`$) null-paddes i øvre byte-lanes og dekodes eksakt ved hjelp av `frame_count` i 32-byte `DHVB`-headeren (`>4sIHHBBBBIIII`, med `uint32` tabell-lengde for store 32/64-bits kodebøker).

### Hvorfor $`L_{\max}`$ må økes fra 15 til 20 for $`W \ge 16`$

Et bilde på $`128 \times 96 \times 3`$ har $`N = 36\,864`$ symbolposisjoner per batch, mens $`2^{15} = 32\,768 < 36\,864`$. En prefikskode begrenset til 15 bit kan maksimalt kode $`32\,768`$ unike symboler uten å bryte Kraft-ulikheten $`\sum_s 2^{-l_s} \le 1`$. I eksperimentene overskrides denne grensen faktisk på `stress`-videoen:

- `pure_tdiff` (`stress`): maks unike symboler = **33 193** (32-bit) og **36 648** (64-bit).
- `pure_raw` (`stress`): maks unike symboler = **34 634** (32-bit) og **36 701** (64-bit).

Med $`L_{\max} = 20`$ ($`2^{20} = 1\,048\,576`$) for 16-, 32- og 64-bit oppnås eksakt Kraft-sum $`K = 1.000000`$ i **alle 72 kjøringer**.

---

## 2. Eksperimentoppsett og varianter

- **Videoer:** Alle 6 presets følger nå med **frittstående** i repoet via `video/generator.py` og `videos/*.dhclip` (`natur_nordlys`, `natur_fossefall`, `natur_solnedgang`, `dynamisk`, `rolig`, `stress`; valgfri overstyring via `DH_VIDEO_SOURCE_REPO`). Du kan også åpne egne `.dhclip`/`.mp4`/`.gif`-filer i GUI-et.
- **Lengde:** **88 bilder** per kjøring ($`3\,244\,032`$ bytes = `3.09 MiB` rådata) — eksakt delelig med $`1, 2, 4, 8`$ (`88, 44, 22, 11` fulle batches). I tillegg kjøres en 90-bilders kontroll (`tail_check_90`) på `natur_solnedgang` for delvise slutt-batches.
- **EMA-stabilitet:** `stability = 0.35`.
- **Tre varianter (totalt $`3 \times 6 \times 4 = 72`$ TCP-kjøringer):**
  1. `pure_tdiff` — Ren Batch-DCH med temporal differanse (`(F[t] - F[t-1]) mod 256`) før pakking. Alle unike ord legges i kodeboken.
  2. `escape_tdiff` — Hybrid Escape-DCH med temporal differanse, der sjeldne singletons (`count < 2`) sendes via et `ESCAPE`-kodeord etterfulgt av en rå $`W`$-bits literal.
  3. `pure_raw` — Ren Batch-DCH **uten** temporal differanse (rå piksler pakkes direkte i $`W`$-bits ord).
- **Verifisering:** Alle 72 kjøringer + 4 slutt-batch-kjøringer fullførte på **251,6 s** (Python `3.13.14`, Windows 11) med **0 CRC32-feil** og $`K_{\min} = K_{\max} = 1.000000`$.

---

## 3. Hovedfunn i korte trekk

1. **Batching slår 8-bit på total TCP-wire for alle 6 videoer.** Selv etter kodebok- og header-overhead vinner $`W \ge 16`$ over $`W = 8`$ på samtlige klipp.
2. **Rolige/syntetiske scener bryter 1 bit/byte-gulvet og når 16,6× ved 64-bit:**
   - `rolig`: `6.68×` (8b, `1.198 b/B`) → `10.77×` (16b) → `14.70×` (32b) → **`16.60×`** (64b, `0.482 b/B`, `20.29×` kun payload, **172,0 FPS**).
   - `dynamisk`: `5.45×` (8b) → `8.00×` (16b) → `10.48×` (32b) → **`12.08×`** ren / **`12.19×`** escape (64b, `0.656 b/B`, **162,4 FPS**).
3. **Naturvideo og støy har et tydelig optimum på 16- eller 32-bit** før dimensjonalitetens forbannelse og singleton-eksplosjon tar over:
   - `natur_nordlys`: topp ved **16-bit** (`2.38×` ren / **`2.43×`** escape vs. `2.13×` ved 8b). Ved 64-bit er **91,3 %** av de 21 165,6 unike ordene singletons, og tabellen utgjør **65,9 %** av TCP-strømmen (`1.83×` total wire, til tross for `5.36×` payload-only).
   - `natur_fossefall`: topp ved **32-bit** (`2.67×` ren / **`2.70×`** escape vs. `2.40×` ved 8b).
   - `natur_solnedgang`: topp ved **16-bit** (`2.30×` ren / **`2.42×`** escape vs. `2.20×` ved 8b).
   - `stress`: topp ved **16-bit** (`2.66×` ren / **`2.75×`** escape vs. `2.41×` ved 8b).
4. **Hvorfor `escape_tdiff` vinner stort ved 16-bit, men taper mot `pure_tdiff` ved 64-bit på naturvideo:**
   - Ved **16-bit** vinner `escape_tdiff` på **alle 6 videoer** fordi filtrering av flyktige singletons gjør at enkoderen kan gjenbruke forrige kodebok (`KEEP_PREV` hopper fra `0/44` til **`35/44`** på `natur_nordlys` og **`38/44`** på `natur_solnedgang`, som senker tabellandelen fra `6.55 %` / `11.45 %` ned til **`0.80 %`**).
   - Ved **64-bit** på naturvideo komprimerer den sorterte varint-gap-tabellen i `pure_tdiff` de små tidsdifferansene til kun **`5.02–5.25 B/symbol`** (`40.2–42.0 bit/symbol`), pluss ~15 bit kodeord ≈ **~55–57 bit per singleton**, som er mindre enn `len(ESCAPE) + 64` (**~65–66 bit**) i `escape_tdiff`. På `stress` (uniforme støyutbrudd) øker gapene til **`6.86 B/symbol`** (`54.9 bit/symbol` + ~15 bit ≈ **70 bit**), slik at `escape_tdiff` igjen vinner (`2.36×` vs. `2.21×`). I tillegg er `escape_tdiff` **~1,7–2,5× raskere** i FPS ved 32/64-bit på komplekse scener.
5. **Uten temporal diff (`pure_raw`) fanger batching tids-korrelasjon direkte:** På `rolig` stiger kompresjonsraten fra `1.87×` (8b) til **`9.71×`** (64b), og på `natur_fossefall` fra `1.14×` (8b) til **`1.76×`** (32b).
6. **Tidsoppløsning for anomalideteksjon svekkes proporsjonalt med $`k`$:** En 1-bildes hendelse smøres ut over $`k`$ bilder, og topp/median-kontrasten faller:
   - `dynamisk` sceneskift `f=30` (`pure_tdiff`): `3.81×` (8b, `[30]`) → `3.11×` (16b, `[30..31]`) → `2.12×` (32b, `[28..31]`) → `1.64×` (64b, `[24..31]`).
   - `dynamisk` sceneskift `f=60` (`pure_tdiff`): `3.50×` (8b, `[60]`) → `2.87×` (16b, `[60..61]`) → `2.08×` (32b, `[60..63]`) → `1.60×` (64b, `[56..63]`).
   - `natur_solnedgang` lynblink `f=54` (`escape_tdiff`): `1.60×` (8b, `[54]`) → `1.42×` (16b, `[54..55]`) → `1.31×` (32b, `[52..55]`) → `1.14×` (64b, `[48..55]`).

---

## 4. Diagrammer

### 4.1 Total TCP-kompresjonsrate vs. payload-only
![Kompresjonsrate 8/16/32/64-bit](results/charts/01_compression_ratio_8_16_32_64.png)

### 4.2 Alfabeteksplosjon, singleton-andel og wire-fordeling
![Alfabeteksplosjon og overhead](results/charts/02_alphabet_explosion_and_overhead.png)

### 4.3 $`1/k`$-gulvet, hybrid escape og rå piksel-batches
![Shannon-gulv, escape og rå piksler](results/charts/03_shannon_floor_and_entropy.png)

### 4.4 Effektiv TCP-gjennomstrømming (FPS) og anomalideteksjon
![FPS og anomalideteksjon](results/charts/04_throughput_and_anomaly_resolution.png)

---

## 5. Komplette måletabeller (88 bilder, 3 244 032 B rå, 0 CRC-feil)

### 5.1 `pure_tdiff` — Ren Batch-DCH med temporal differanse

| Preset | Bit | $`k`$ | $`H`$ (b/B) | $`\bar{L}/k`$ (b/B) | Wire (b/B) | Total rate | Payload rate | Snitt unike | Maks unike | Sing. % | Tabell % | K / D / F | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `natur_nordlys` | 8 | 1 | 3.671 | 3.732 | 3.760 | 2.13× | 2.14× | 127.5 | 250 | 30.9 % | 0.54 % | 0/84/4 | 37.4 |
| `natur_nordlys` | **16** | **2** | 3.121 | 3.140 | **3.364** | **2.38×** | 2.55× | 1 758.8 | 4 463 | 44.8 % | 6.55 % | 0/0/44 | 33.9 |
| `natur_nordlys` | 32 | 4 | 2.382 | 2.393 | 3.575 | 2.24× | 3.34× | 10 384.1 | 16 132 | 79.0 % | 32.99 % | 0/0/22 | 15.1 |
| `natur_nordlys` | 64 | 8 | 1.487 | 1.493 | 4.377 | 1.83× | 5.36× | 21 165.6 | 23 890 | 91.3 % | 65.86 % | 0/0/11 | 11.8 |
| `natur_fossefall` | 8 | 1 | 3.252 | 3.304 | 3.335 | 2.40× | 2.42× | 171.8 | 232 | 24.6 % | 0.72 % | 0/64/24 | 34.7 |
| `natur_fossefall` | 16 | 2 | 2.783 | 2.820 | 3.069 | 2.61× | 2.84× | 1 821.9 | 3 998 | 62.3 % | 7.97 % | 0/0/44 | 34.2 |
| `natur_fossefall` | **32** | **4** | 2.027 | 2.059 | **2.991** | **2.67×** | 3.89× | 7 431.9 | 13 129 | 71.5 % | 31.10 % | 0/0/22 | 21.0 |
| `natur_fossefall` | 64 | 8 | 1.308 | 1.329 | 3.262 | 2.45× | 6.02× | 13 980.5 | 21 476 | 77.8 % | 59.24 % | 0/0/11 | 17.4 |
| `natur_solnedgang` | 8 | 1 | 3.586 | 3.619 | 3.643 | 2.20× | 2.21× | 245.9 | 254 | 9.3 % | 0.48 % | 0/82/6 | 34.5 |
| `natur_solnedgang` | **16** | **2** | 3.037 | 3.070 | **3.471** | **2.30×** | 2.61× | 2 904.7 | 5 019 | 67.5 % | 11.45 % | 0/0/44 | 25.1 |
| `natur_solnedgang` | 32 | 4 | 2.240 | 2.253 | 3.525 | 2.27× | 3.55× | 9 715.6 | 17 111 | 75.9 % | 36.02 % | 0/0/22 | 15.7 |
| `natur_solnedgang` | 64 | 8 | 1.443 | 1.448 | 4.228 | 1.89× | 5.53× | 19 522.8 | 25 676 | 91.0 % | 65.74 % | 0/0/11 | 11.6 |
| `dynamisk` | 8 | 1 | 0.850 | 1.455 | 1.467 | 5.45× | 5.50× | 31.2 | 45 | 0.5 % | 0.31 % | 2/86/0 | 45.6 |
| `dynamisk` | 16 | 2 | 0.747 | 0.980 | 1.000 | 8.00× | 8.17× | 76.9 | 140 | 2.3 % | 1.66 % | 0/32/12 | 76.4 |
| `dynamisk` | 32 | 4 | 0.647 | 0.720 | 0.763 | 10.48× | 11.10× | 207.5 | 350 | 4.4 % | 5.36 % | 0/4/18 | 131.5 |
| `dynamisk` | **64** | **8** | 0.540 | 0.563 | **0.662** | **12.08×** | 14.21× | 586.0 | 945 | 8.2 % | 14.88 % | 0/0/11 | 142.3 |
| `rolig` | 8 | 1 | 0.438 | 1.188 | 1.198 | 6.68× | 6.73× | 24.8 | 34 | 1.5 % | 0.26 % | 19/69/0 | 47.7 |
| `rolig` | 16 | 2 | 0.429 | 0.728 | 0.743 | 10.77× | 10.99× | 63.4 | 85 | 6.5 % | 1.54 % | 0/40/4 | 80.1 |
| `rolig` | 32 | 4 | 0.410 | 0.510 | 0.544 | 14.70× | 15.69× | 185.8 | 237 | 13.8 % | 5.98 % | 0/5/17 | 140.2 |
| `rolig` | **64** | **8** | 0.368 | 0.394 | **0.482** | **16.60×** | 20.29× | 621.0 | 730 | 22.5 % | 18.00 % | 0/0/11 | 172.0 |
| `stress` | 8 | 1 | 2.886 | 3.312 | 3.325 | 2.41× | 2.42× | 88.3 | 256 | 0.6 % | 0.20 % | 23/57/8 | 38.8 |
| `stress` | **16** | **2** | 2.513 | 2.686 | **3.011** | **2.66×** | 2.98× | 2 641.6 | 8 453 | 19.0 % | 10.69 % | 1/20/23 | 26.8 |
| `stress` | 32 | 4 | 1.800 | 1.866 | 3.196 | 2.50× | 4.29× | 9 235.2 | 33 193 | 34.3 % | 41.55 % | 0/2/20 | 16.2 |
| `stress` | 64 | 8 | 1.136 | 1.160 | 3.616 | 2.21× | 6.90× | 13 192.3 | 36 648 | 43.3 % | 67.90 % | 0/0/11 | 15.7 |

### 5.2 `escape_tdiff` — Hybrid Escape-DCH med temporal differanse

| Preset | Bit | Wire (b/B) | Total rate | Payload rate | Tabell % | K / D / F | FPS | Δ vs. `pure_tdiff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `natur_nordlys` | 8 | 3.750 | 2.13× | 2.14× | 0.11 % | 62/22/4 | 36.6 | +0.01× |
| `natur_nordlys` | **16** | **3.293** | **2.43×** | 2.45× | 0.80 % | 35/7/2 | 35.8 | **+0.05×** |
| `natur_nordlys` | 32 | 3.624 | 2.21× | 2.35× | 6.11 % | 0/8/14 | 27.0 | −0.03× |
| `natur_nordlys` | 64 | 4.901 | 1.63× | 1.70× | 4.05 % | 0/0/11 | 27.1 | −0.20× |
| `natur_fossefall` | 8 | 3.329 | 2.40× | 2.42× | 0.34 % | 41/36/11 | 35.3 | +0.00× |
| `natur_fossefall` | 16 | 2.991 | 2.67× | 2.75× | 2.59 % | 6/34/4 | 39.1 | **+0.07×** |
| `natur_fossefall` | **32** | **2.968** | **2.70×** | 2.93× | 8.05 % | 0/0/22 | 31.9 | **+0.02×** |
| `natur_fossefall` | 64 | 3.553 | 2.25× | 2.52× | 10.76 % | 0/0/11 | 29.5 | −0.20× |
| `natur_solnedgang` | 8 | 3.641 | 2.20× | 2.20× | 0.10 % | 75/7/6 | 34.4 | +0.00× |
| `natur_solnedgang` | **16** | **3.303** | **2.42×** | 2.44× | 0.80 % | 38/0/6 | 34.5 | **+0.12×** |
| `natur_solnedgang` | 32 | 3.405 | 2.35× | 2.51× | 6.26 % | 2/14/6 | 29.8 | **+0.08×** |
| `natur_solnedgang` | 64 | 4.634 | 1.73× | 1.81× | 4.76 % | 0/0/11 | 29.5 | −0.17× |
| `dynamisk` | 8 | 1.467 | 5.45× | 5.50× | 0.30 % | 2/86/0 | 47.8 | +0.00× |
| `dynamisk` | 16 | 0.998 | 8.02× | 8.17× | 1.50 % | 0/35/9 | 76.8 | +0.01× |
| `dynamisk` | 32 | 0.759 | 10.54× | 11.09× | 4.71 % | 0/6/16 | 142.7 | +0.06× |
| `dynamisk` | **64** | **0.656** | **12.19×** | 13.97× | 12.56 % | 0/0/11 | 162.4 | **+0.11×** |
| `rolig` | 8 | 1.198 | 6.68× | 6.73× | 0.27 % | 18/70/0 | 48.5 | −0.00× |
| `rolig` | 16 | 0.742 | 10.78× | 10.98× | 1.29 % | 5/36/3 | 82.4 | +0.01× |
| `rolig` | 32 | 0.543 | 14.73× | 15.57× | 5.11 % | 0/7/15 | 144.9 | +0.03× |
| `rolig` | **64** | **0.489** | **16.36×** | 19.09× | 14.09 % | 0/0/11 | 166.6 | −0.23× |
| `stress` | 8 | 3.322 | 2.41× | 2.42× | 0.19 % | 21/59/8 | 37.0 | +0.00× |
| `stress` | **16** | **2.906** | **2.75×** | 2.80× | 1.70 % | 11/16/17 | 32.9 | **+0.10×** |
| `stress` | 32 | 2.990 | 2.68× | 2.92× | 8.17 % | 0/2/20 | 30.2 | **+0.17×** |
| `stress` | 64 | 3.389 | 2.36× | 2.57× | 8.05 % | 0/0/11 | 36.9 | **+0.15×** |

### 5.3 `pure_raw` — Ren Batch-DCH uten temporal differanse (rå piksler)

| Preset | 8-bit rate | 16-bit rate | 32-bit rate | 64-bit rate | Beste |
|---|---:|---:|---:|---:|---|
| `natur_nordlys` | 1.16× | 1.45× | **1.50×** | 1.41× | 32-bit |
| `natur_fossefall` | 1.14× | 1.54× | **1.76×** | 1.69× | 32-bit |
| `natur_solnedgang` | 1.13× | 1.40× | **1.49×** | 1.39× | 32-bit |
| `dynamisk` | 2.23× | 4.01× | 6.60× | **9.59×** | 64-bit |
| `rolig` | 1.87× | 3.51× | 6.21× | **9.71×** | 64-bit |
| `stress` | 1.67× | 2.05× | **2.07×** | 2.00× | 32-bit |

### 5.4 Kontroll av delvis slutt-batch (`tail_check_90`, `natur_solnedgang`, 90 bilder)

| Bit-bredde | Antall batches | Bilder i siste batch | Total wire-rate | CRC32-feil |
|---:|---:|---:|---:|---:|
| 8-bit | 90 | 1 | 2.20× | **0** |
| 16-bit | 45 | 2 | 2.31× | **0** |
| 32-bit | 23 | 2 | 2.27× | **0** |
| 64-bit | 12 | 2 | 1.90× | **0** |

---

## 6. Mappestruktur og kjøring

```text
C:\dev\delta_huffman_video_batch\
├── main.py                   # Kjørbart hovedprogram (Tkinter GUI + CLI --no-gui / --compare)
├── gui/
│   ├── __init__.py
│   └── app.py                # To-fase mørkt Tkinter GUI (live video -> oppsummering + 4-veis cmp)
├── codec/
│   ├── __init__.py
│   ├── batch_huffman.py      # Bit-pakking, sparse kanonisk Huffman (L_max=15/20), varint-gap/delta, escape
│   └── protocol.py           # 32-byte DHVB TCP-header, temporal diff, CRC32
├── network/
│   ├── __init__.py
│   └── stream_nodes.py       # Lokal TCP server/klient, telemetri og anomalideteksjon
├── video/
│   ├── __init__.py
│   ├── generator.py          # Videokilder (innebygde .dhclip, testscener, egne filer, PPM/diff)
│   └── loader.py             # Frittstående preset-laster (valgfri DH_VIDEO_SOURCE_REPO)
├── videos/
│   ├── 01_nordlys_fjord.dhclip
│   ├── 02_fossefall_skog.dhclip
│   └── 03_solnedgang_hav.dhclip
├── results/
│   ├── experiment_results.json
│   ├── summary.csv
│   ├── charts/               # Norske diagrammer (README)
│   │   ├── 01_compression_ratio_8_16_32_64.png
│   │   ├── 02_alphabet_explosion_and_overhead.png
│   │   ├── 03_shannon_floor_and_entropy.png
│   │   └── 04_throughput_and_anomaly_resolution.png
│   └── charts_en/            # 6 engelske IEEE-figurer (210 DPI)
├── dch_batch_ieee_paper.pdf  # 16-siders 2-kolonners IEEE-rapport
├── dch_batch_ieee_paper.tex  # LaTeX-kilde (kompileres med Tectonic)
├── test_batch_codec.py       # Enhets- og TCP-roundtrip-tester (inkl. del-batches)
├── run_experiments.py        # Kjører alle 72 eksperimenter + tail_check_90
├── plot_results.py           # Genererer de 4 norske diagrammene
├── plot_results_en.py        # Genererer de 6 engelske IEEE-figurene
└── README.md
```

### Kjør selv (PowerShell)

```powershell
# 1. Start kjørbart Tkinter GUI (Fase 1: ren live TCP-video -> Fase 2: oppsummering, byte-lanes & grafer)
python main.py
python main.py --preset natur_solnedgang --bits 16 --escape
python main.py --preset rolig --bits 64

# 2. Kjør rett i terminal (uten GUI) eller sammenlign 8/16/32/64 bit side om side
python main.py --no-gui --preset natur_nordlys --bits 16 --escape
python main.py --no-gui --preset natur_solnedgang --compare

# 3. Kjør enhets- og TCP-roundtrip-tester (8/16/32/64-bit + delvise batches)
python test_batch_codec.py

# 4. Kjør full eksperimentsuite (88 bilder, 72 TCP-kjøringer + 90-bilders hale-sjekk)
python -u run_experiments.py --frames 88

# 5. Regenerer diagrammer (norsk og engelsk)
python plot_results.py
python plot_results_en.py
```

GUI-et har samme to-fase flyt som originalprosjektet (`Fase 1`: kun video under ekte TCP-strømming; `Fase 2`: 6 KPI-kort, oppsummeringssøyler, Server vs. Klient bildevisning med piksel-diff, `Topp:`-rullegardin og 3 klikkbare highlight-grafer), utvidet med:
- **Batch-bredde-velger (`8 / 16 / 32 / 64 bit`)** og **`Escape singletons (count < 2)`**
- **Klikkbar byte-lane-stripe** (`F0..Fk-1`, inkl. `0x00`-padding på delvise slutt-batches)
- **Live 4-veis sammenligningsvindu (`⚡ Sammenlign 8/16/32/64`)** med tabell, søylediagram og 1-klikk start av valgt bit-bredde

Alle råtall ligger i `results/summary.csv` og `results/experiment_results.json`.
