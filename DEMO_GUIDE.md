# Canopy · four-minute demo

In PowerShell on the prepared PC

```powershell
cd D:\OotyHacks\Canopy-System
.\start.ps1
```

Open the URL printed by the script. The current [final dashboard](http://127.0.0.1:8001/) runs on port 8001 because an earlier session occupies 8000. If that dashboard is running, use it directly. Warm up **Audio Analysis → Local examples → Coyote → Analyse Audio** once before presenting. Switching encoders loads the next CPU worker. Keep the models, data, cache and results directories in place. No live Adaption login is needed.

### 0:00–0:50 · Recognition

Replay Coyote. Point to the spectrogram, five-second window evidence, separate native and local rankings and the local decision. The coyote recording scored 0.547 cosine against a 0.444 threshold. Switch the example to **Steller’s jay** and analyse again. The local gallery flags it as unfamiliar while native Perch proposes *Cyanocitta stelleri*. The species exists outside the local class set. If asked about noise, the washing-machine control returns environmental activity.

### 0:50–1:30 · Image and cross-modal review

Select **Image Analysis → Plains zebra → Analyse Image**. The animal is localized and locally unfamiliar. SpeciesNet proposes *Equus quagga*. Toggle the original frame. Scroll to **Compare observations** and open **Demo · synthetic pairing of real model outputs**. The common place and time are simulated. The first pair agrees on coyote even though its source image is labelled domestic dog. The second pair disagrees. The last pair has two coyote labels. Agreement alone is insufficient to confirm an identity.

### 1:30–2:05 · Unknown discovery

Open **Unknown discovery**. Switch from audio to image. Show the representative, PCA points, orange outliers and review priority. These queues contain precomputed evaluation examples. Each modality formed one broad group. The negative adjusted Rand scores warn against calling these groups distinct species. Show the offline Adaption guidance on checking duplicates and background conditions.

### 2:05–3:15 · Ghost Population

Open **Ghost Population → Apparent decline**. SITE-026 / SP02 is a BLIND example. Observed reporting fell from 50.0% to 11.1%, but sensor sensitivity also halved. W3 presence is estimated at 98.6%. Joint loss is only 1.4%.

Choose **Probable loss**. SITE-088 / SP03 has similar estimated sensitivity at both endpoints and zero W3 reports. Estimated joint loss is 99.4%. Point to the bootstrap range, entropy and Adaption field advice. A model estimate warrants a site visit. It does not prove extinction.

Reset filters, choose NORTH, BLIND and W3, then inspect the heatmap and a cell. Explain that probabilities use the organizer's synthetic observations and all four waves. On held-out CAL sites temporal Brier score was 0.0635 versus 0.255 for any detection. There are no BLIND accuracy claims.

### 3:15–4:00 · Spend the field budget

Open **Field verification**. The optimizer selects 25 sites, spends 30/30 units and covers NORTH 11, CENTRAL 6 and SOUTH 8. SITE-114 is a high-utility, one-unit BLIND visit. Show the reason and distinguish loss risk from uncertainty. The feasible greedy strategy tied the optimum.

Close with the decision to verify changes in the field before interpreting lower detection rates as wildlife disappearance. For a shorter demo, skip live image switching and open the image discovery gallery instead.
