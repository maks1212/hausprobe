# Autopilot Flächenerkennung

Ziel: Dach, Wand, Fenster und Tür auf echten Straßenfotos zuverlässig und mit scharfen Kanten erkennen.
Der Nutzer will erst Bescheid bekommen, wenn die Erkennung gut ist (oder wenn etwas kaputt ist).

## Kreislauf (läuft von selbst)
1. **Fotos sammeln** – Server, Auftrag 006 (`ml/server/mapillary_fetch.py`, Mapillary CC BY-SA): neue Pakete auf Branch `daten`, `pakete/paket-NNN.zip`.
2. **Markieren** – GitHub Actions `lehrer.yml` prüft alle 6 h, ob unmarkierte Pakete da sind, und lässt sie von
   Grounding DINO + SAM (Apache 2.0) markieren → Branch `lehrer-ergebnis`, `ergebnis/<lauf>/lehrer-paket-NNN.zip`.
   Repo ist seit 2026-11-26 öffentlich: Action-Minuten unbegrenzt, 6 Rechner parallel (etwa 1 Minute je Foto).
3. **Trainieren** – Server, cron 01:23 (`ml/server/auto_train.sh`): bei mindestens 3 neuen Lehrer-Paketen
   Training mit `LEHRER=1` → Branch `modell-flaechen-<zeit>`, `ml/ergebnis/hausprobe_flaechen.onnx` + `bericht.txt`.
   Protokoll: Branch `server`, `results/autopilot.log`.
   Seit 2026-11-30 zuerst auf einer gemieteten Runpod-Grafikkarte (`ml/server/gpu_train.sh` → `pod_train.sh`, etwa 1 $ je Lauf,
   Prepaid-Guthaben 20 €, Grafikkarte wird danach immer gelöscht, Notbremse nach 3,5 h, Abbruch wenn Training > 2 h dauern würde).
   Jetzt möglich: größere Köpfe, mehr Durchgänge, höhere Auflösung – das ist der nächste Hebel, mehr Fotos bringen kaum noch etwas. Klappt das nicht (z. B. Guthaben leer),
   trainiert der Server wie bisher selbst (~16 h). Abschalten auf dem Server: `touch /root/.kein_gpu`.
   Runpod-Anmeldung liegt nur auf dem Server (`~/.runpod/config.toml`, CLI in `/root/runpod-venv`).
4. **Prüfen und übernehmen** – tägliche Claude-Aufgabe (siehe unten).

## Tägliche Prüfung (Claude)
- Neuester Branch `modell-flaechen-*`, der jünger ist als der letzte Eintrag unten im Protokoll.
- `bericht.txt`: Zeile „IoU nur Mapillary“ mit „IoU bisheriges Modell, nur Mapillary“ vergleichen (dieselben festen Prüffotos).
- Sichtprüfung: altes und neues Modell auf den Testhäusern (Houses-Dataset, nur zum Testen) nebeneinander.
- Fair ist der Vergleich nur, wenn das bisherige Modell eine Trainingsliste hat (`models/hausprobe_flaechen.train.txt`).
  Steht im Bericht „ACHTUNG … ohne Trainingsliste“, zählen die Zahlen des bisherigen Modells nicht (es kennt Prüffotos), dann entscheidet die Sichtprüfung.
- Übernehmen nur wenn besser: Modell nach `models/hausprobe_flaechen.onnx` und `hausprobe_flaechen.train.txt` nach `models/`, in `segment.js` die Versionsnummer in
  `SURF="models/hausprobe_flaechen.onnx?v=N"` erhöhen, Eintrag unten ergänzen, auf `main` pushen (Vercel baut nur `main`).
- Modell mit Encoder-Zweig (Branch enthält `ml/ergebnis/hausprobe_zweig.onnx`, ab Auftrag 026): Übernehmen heißt Datei nach `models/hausprobe_zweig.onnx`
  und `hausprobe_zweig.train.txt` nach `models/`, in `segment.js` `ENC` auf `models/hausprobe_zweig.onnx?v=N` stellen und `SIZES[ENC]` auf die Dateigröße.
  Das Modell liefert `image_embeddings` (Antippen, unverändert) und `classes` (Flächen) in einem Lauf; `hausprobe_flaechen.onnx` wird dann nicht mehr geladen.
- Hängt etwas (Sammlung steht, Actions schlagen fehl, Server meldet sich nicht), den Nutzer benachrichtigen.

## Prüfsatz (handkorrigiert, ab 2026-12-06)
60 feste Mapillary-Hausfotos (`daten`: `pruefsatz/pruefsatz-1.zip`), vom Nutzer auf der Label-Seite („Prüfsatz korrigieren“) von Hand korrigiert. Stand 2026-12-12: auf Wunsch des Nutzers von Claude korrigiert (`korrigiert-1.zip`, Foto für Foto angesehen, mit SAM-Klicks/Vielecken; Notiz je Foto im manifest).
Der Export des Nutzers kommt nach `daten`: `pruefsatz/korrigiert-1.zip` (nur ergänzen, nichts umschreiben). `pruefsatz_prep.py` packt ihn fürs Training aus,
die Fotos kommen nie ins Training. Berichtszeilen „IoU Prüfsatz“ (neu) und „IoU bisheriges Modell, Prüfsatz“. Sobald vorhanden, zählt der Prüfsatz
mehr als die Lehrer-Prüffotos; die Zielwerte werden dann auf den Prüfsatz übertragen (erst Stand von v8 messen, dann Ziele festlegen).

## Lehrer Version 2 (ab 2026-12-06)
`ml/lehrer/lehrer.py` mit `LEHRER_V=2` (Workflow `lehrer2.yml` → Branch `lehrer2-ergebnis`): getrennte Suchen für Gebäude/Dach und Fenster/Tür,
Dachflächen aus Laub oder Himmel, ohne Kontakt zum Haus, unter dem Haus oder über die ganze Hauswand werden 255 („unbekannt“, zählt im Training nicht).
Training damit: `LEHRER_BRANCH=lehrer2-ergebnis` (Auftrag 027). Ob Lehrer 2 besser ist, entscheidet der Prüfsatz.

## Zielwerte (ab 2026-12-17 angehoben, Nutzer: „Ziel erhöhen, da es nicht funktioniert“)
Auf dem handkorrigierten Prüfsatz, Berichtszeile „IoU Prüfsatz“ (in Klammern Stand v8):
Wand ≥ 0,88 (0,83) · Dach ≥ 0,75 (0,65) · Fenster ≥ 0,80 (0,73) · Tür ≥ 0,55 (0,39).
Zusätzlich je Foto, gemessen mit der echten App (`ml/pruefen/`), Anteil Fotos mit IoU unter 0,5:
Dach ≤ 10 % · Fenster ≤ 5 % · Tür ≤ 30 %. Der Gesamtwert allein verdeckt Fotos, auf denen eine Tür oder ein Dach ganz fehlt.
Und auf den Testhäusern sichtbar sauber (alle Fenster erfasst, gerade Kanten, keine verschmolzenen Nachbarfenster).
Erst wenn alles erfüllt ist UND der Nutzer zustimmt, gilt die Erkennung als gut. Die alten Ziele (0,75/0,55/0,65/0,35) gelten nicht mehr.

## Spezialisten (ab v9, 2026-12-20, Idee des Nutzers)
`models/hausprobe_flaechen.onnx` enthält drei Köpfe auf denselben Bildmerkmalen (`ml/spezialisten.py`): Dach aus 20261206-2352, Wand aus 20261203-0949 (v8),
Fenster und Tür aus 20261203-0133, Hintergrund als Mittel. Ein neues Modell muss nicht insgesamt besser sein: auf dem Prüfsatz je Klasse vergleichen und nur den
Spezialisten tauschen, der verliert. `train_zweig.py` startet von v8 (`ml/start/hausprobe_flaechen_v8.onnx`) und nennt v8 im Bericht „bisheriges Modell“, nicht v9.
Ein Zweig-Modell ersetzt in der App alle Spezialisten, darum gegen v9 mit `ml/pruefen/` vergleichen. Für den Dachvorsprung gibt es noch keinen Spezialisten (keine Markierungen).

## Feinmodell 512 (Auftrag 029, ab 2026-12-31, Nutzer: „Überleg dir, wie wir zu 0,90 kommen bei allen“)
Befund: Auf dem 128er-Raster der App erreichen selbst fehlerfreie Markierungen nur Dach .89 / Wand .93 / Fenster .83 / Tür .88 (Prüfsatz verkleinert und
wieder vergrößert); auf 256: .94/.96/.91/.94, auf 512: .97/.98/.95/.97. 0,90 braucht also ein feineres Raster.
`ml/server/train_fein.py`: v9 bleibt fest und liefert die groben Flächen, ein kleines Feinmodell sieht zusätzlich das Foto auf 512 × 512 und korrigiert sie
(Start = genau v9). Ergebnis `ml/ergebnis/hausprobe_fein.onnx` = v9 + Feinmodell in einer Datei, Eingänge `image_embeddings` und `image` [1,3,512,512]
(RGB/255, gestreckt), Ausgang `classes` [1,5,512,512]. `segment.js` erkennt den Eingang `image` von selbst.
Übernehmen: mit `ml/pruefen/` (echte App) gegen v9 messen; nur wenn besser, Datei nach `models/hausprobe_flaechen.onnx`, `hausprobe_fein.train.txt` nach
`models/hausprobe_flaechen.train.txt`, `SURF` ?v=N erhöhen. Nächste Schritte danach: handkorrigierte Lernfotos (Nutzer: ja), Fenster/Tür als Vierecke, Prüfsatz auf 200.

## Lernfotos von Hand und Prüfsatz 2 (ab 2027-01-01, Nutzer: „mach alles“)
`daten`: `pruefsatz/korrigiert-2.zip` = 139 weitere feste Prüffotos (aus crc%5==0, nie im Training), von Claude Foto für Foto korrigiert; zusammen mit
Prüfsatz 1 sind es 199 Prüffotos (`pruefsatz_prep.py` liest alle `korrigiert-*.zip`). `lernfotos/lernfotos-1.zip` = 225 Trainingsfotos mit von Claude
korrigierter Lehrer-Markierung; `lehrer_prep.py` ersetzt damit den Lehrer (split `hand`), `train_fein.py` nimmt sie mit `hand_x=N` zusätzlich N-mal.
Stand v10+Vierecke auf allen 199 Prüffotos (echte App) siehe Protokoll. Ein fünfter Satz von 75 Lernfotos (l1) blieb unkorrigiert.

## Flächen-Dienst (ab 2027-01-01, Nutzer: Weg 1 „großes Modell auf dem Server“)
Der Lehrer (Version 2, Grounding DINO + SAM) rechnet als Runpod-Serverless-Arbeiter (`ml/dienst/handler.py`, Container
`ghcr.io/maks1212/hausprobe-dienst`, gebaut von `.github/workflows/dienst.yml`; Endpunkt `1nmks4wazcx3iy`, höchstens 1 Arbeiter, 0 wenn unbenutzt).
Die App schickt das Foto (längste Seite 1024) an `/api/flaechen` (Vercel-Funktion, `RUNPOD_API_KEY` nur als Vercel-Umgebungsvariable,
`RUNPOD_ENDPOINT`); Antwort = Flächenkarte, danach Vierecke für Fenster/Tür. Ohne Netz, ohne Dienst oder ohne erkanntes Haus rechnet das Gerät wie bisher.
Erwartung laut Prüfsatz: etwa Lehrer-Niveau (Dach ~.74, Wand ~.93, Fenster ~.92, Tür ~.69, geschönt, siehe Protokoll).

## Regeln
- Street View nie zum Training. Houses-Dataset und Nutzer-Screenshots nur zum Testen.
- Keine Zugangsdaten ins Repo oder in den Chat. Mapillary-Token liegt nur auf dem Server (`~/.mapillary_token`).
- Nur frei lizenzierte Lehrer-Modelle (kein ADE20K).

## Protokoll
| Datum | Modell | Mapillary IoU Dach/Wand/Fenster/Tür | bisher | übernommen |
|---|---|---|---|---|
| 2026-11-18 | modell-flaechen-20261118-1423 | .36/.68/.48/.20 | .34/.60/.23/.12 | ja (v3) |
| 2026-11-18 | App: Guided-Filter-Kanten (512 px) + Schattenregel | – | – | ja |
| 2026-11-18 | App: Dachrand aus Blech (Traufe mit Rinne, Ortgang) entlang des echten Dachumrisses | – | – | ja |
| 2026-11-19 | modell-flaechen-20261119-0247 (nur 192 Lehrer-Fotos, neue Pakete kamen erst danach) | .14/.71/.40/.37 | Vergleich unfair (v3 kannte Prüffotos) | nein |
| 2026-11-19 | modell-flaechen-20261119-1217 (2419 Fotos, davon ~640 Lehrer) | .34/.66/.48/.30 | Vergleich unfair; Sichtprüfung: gleichauf, teils schwächer (Fenster) | nein |
| 2026-11-21 | modell-flaechen-20261121-0542 (4033 Fotos, ~1500 Mapillary) | .34/.68/.52/.24 | .36/.64/.43/.25 (unfair, v3 kannte Prüffotos); Sichtprüfung: deutlich weniger Fehlflächen auf Straße/Wiese, Fenster und Dach besser | ja (v4) |
| 2026-11-22 | modell-flaechen-20261122-0547 (4528 Fotos) | .34/.67/.53/.24 | .34/.68/.52/.24 (fair); Sichtprüfung: gemischt – weniger Himmel als Dach, dafür Bäume als Wand | nein |
| 2026-11-23 | modell-flaechen-20261123-0626 (5209 Fotos) | .39/.70/.55/.24 | .36/.69/.53/.25 (fair, mit Trainingsliste); Sichtprüfung: Dach deutlich sauberer und vollständiger, Wand/Fenster gleichauf | ja (v5) |
| 2026-11-26 | Ziel Fenster von 0,55 auf 0,65 angehoben (Nutzer: Fenster gut, aber nicht perfekt) | – | – | – |
| 2026-11-26 | Repo öffentlich (Action-Minuten unbegrenzt), Lehrer 6 Rechner parallel, Server-Auftrag 014 sammelt bis 3000 Fotos | – | – | – |
| 2026-11-27 | Ziel 10.000 Fotos: 36 Gegenden, Server-Auftrag 015 (Schritte zu 250), Lehrer 12 Rechner parallel; danach entscheiden, ob mehr Fotos noch helfen | – | – | – |
| 2026-11-28 | modell-flaechen-20261128-1544 (12850 Fotos, 108 Lehrer-Pakete) | .43/.71/.60/.33 | .40/.69/.56/.27 (fair, mit Trainingsliste); Sichtprüfung: weniger Bäume als Wand, Dächer vollständiger, Fenster gleichauf bis besser | ja (v6) |
| 2026-11-29 | Dachvorsprung: Lehrer findet ihn nicht (DINO-Wörter eaves/soffit/fascia/gutter und SAM entlang der Dach-Unterkante getestet, Branch dachvorsprung-test). Stattdessen App: „+ Dachvorsprung“ und „+ Rinne/Fallrohr“ zum Antippen, Glattblech/Siding-Untersicht | – | – | ja |
| 2026-11-30 | modell-flaechen-20261129-1707 (15808 Fotos, 133 Lehrer-Pakete) | .42/.71/.60/.33 | .42/.70/.60/.33 (fair) – praktisch gleich, mehr Fotos bringen kaum noch etwas | nein |
| 2026-12-01 | Runpod-Grafikkarte eingerichtet (Nutzer: 20 € Guthaben). Testlauf modell-flaechen-20261201-0019: RTX 4090 secure, 55 min gesamt (Training selbst 12 min), 0,89 $/h ≈ 0,80 $ je Lauf. Lehrgeld der Fehlversuche (falsches Abbild, Rechner ohne Container-Start, CUDA-13-onnxruntime, 96 Threads) etwa 2–3 $ | .44/.71/.61/.34 | .42/.71/.61/.34 (fair) – gleiches Modell wie auf dem Server, nur schneller | nein (Sichtprüfung offen, tägliche Prüfung) |
| 2026-12-01 | modell-flaechen-20261201-0640 (Grafikkarte, 3 Varianten; gewählt ch=192, tiefe=6, 60 Durchgänge, gespiegelte Fotos; 8,4 MB statt 1,2 MB) | .42/.73/.64/.39 | .42/.71/.61/.33 (fair, 1737 Prüffotos) – Sichtprüfung Testhäuser: deutlich weniger Sprenkel auf Wand/Himmel/Bäumen, mehr Fenster erfasst, Garagentore teils fleckig. Dach unverändert. Nächtliches Training nutzt jetzt diese Einstellung | ja (v7) |
| 2026-12-02 | modell-flaechen-20261202-0206 (Grafikkarte, nur Variante ch=96/tiefe=3/30 Durchgänge – die v7-Einstellung griff nicht, vermutlich weil auto_train.sh während des Laufs per git pull ersetzt wurde; ab dem nächsten Lauf aktiv) | .43/.71/.62/.34 | .42/.73/.64/.39 (fair, v7) – Wand, Fenster, Tür schwächer | nein |
| 2026-12-02 | modell-flaechen-20261202-1407 (Auftrag 023, Grafikkarte ~2,6 $: Kopf mit Bildzusammenhang ppm/att + Regularisierung; gewählt ch=192, tiefe=6, ppm=1; Variante mit 2× att wegen Zeit übersprungen. Auch auto_train.sh gegen Ersetzen im Lauf geschützt) | .44/.72/.64/.39 | .43/.73/.64/.39 (fair, v7, 1888 Prüffotos) – praktisch gleich. Kopf-Bauart ist nicht der Engpass: alle Varianten landen bei Dach ~.43. Nächste Hebel: Lehrer-Markierung (Dach) prüfen oder feineres Merkmalsgitter | nein |
| 2026-12-02 | Nutzer zu v7: „Fenster ist schon deutlich besser“ | – | – | – |
| 2026-12-02 | Stichprobe Lehrer-Markierung (Paket 200): Markierungen ordentlich, aber Dächer auf Mapillary meist nur ein dünner Streifen (Median ~0,2 % des Bildes) – darum klebt Dach bei ~.43. Auf Fotos mit groß sichtbarem Haus erreicht v7 schon deutlich mehr. Neu: Berichtszeile „Hausfotos“ und Option haus=N. Auftrag 024 (v7-Einstellung, Hausfotos 2×/5× öfter) | – | – | siehe nächste Zeile |
| 2026-12-03 | modell-flaechen-20261203-0133 (Auftrag 024, Grafikkarte ~2,8 $; gewählt haus=2) | .43/.73/.63/.38; Hausfotos (422) .50/.73/.65/.38 | .43/.73/.64/.39; Hausfotos .50/.74/.67/.40 (fair, v7) – gleichauf, Fenster minimal schwächer. Fazit: mit festem 64×64-Merkmalsgitter ist der Kopf ausgereizt (5 Versuche, alle ±0,01). v7 auf Hausfotos: Fenster und Tür über Ziel, Wand knapp darunter, Dach .50. Weitere Schritte brauchen eine Änderung in der App (feineres Gitter, z. B. Ausschnitte getrennt durch den Encoder) – Nutzer entscheidet | nein |
| 2026-12-03 | Nutzer: feinere Erkennung umbauen. Vorab-Test (312 Prüffotos, CPU): v7 mit 2×2 Ausschnitten ohne Nachtraining bringt nichts (Dach .49→.47, Fenster .62→.64), Modell kennt die Vergrößerung nicht. Darum Auftrag 025: Training mit Ausschnitten (kachel=1). App-Teil vorbereitet auf Branch app-kacheln (ganzes Foto + 4 Ausschnitte auf 256er-Gitter, kostet 4 weitere Encoder-Läufe) | – | – | siehe nächste Zeile |
| 2026-12-03 | modell-flaechen-20261203-0949 (Auftrag 025, Grafikkarte ~2,5 $; ch=192, tiefe=6, 40 Durchgänge, gespiegelt, mit 2×2 Ausschnitten gelernt) | .44/.72/.64/.38; Hausfotos (422) .53/.74/.67/.41 | .43/.73/.64/.39; Hausfotos .50/.74/.67/.40 (fair, v7). Fein (256 px, 144 Hausfotos): Dach .52 statt .48, Tür .40 statt .31. Kacheln in der App: Fenster +.03, aber Dach −.02 und viermal langsamer → nicht eingeschaltet (Branch app-kacheln bleibt liegen). Sichtprüfung: Dächer teils vollständiger, vereinzelt Balkon als Tür. Nächtliches Training nutzt jetzt diese Einstellung | ja (v8) |
| 2026-12-04 | modell-flaechen-20261204-0249 (Grafikkarte, 85 min; lief noch mit v7-Einstellung ep=60, kachel=0, weil auto_train.sh vor dem git pull eingelesen wird – neue Einstellung greift immer erst eine Nacht später, ab 2026-12-05 mit kachel=1) | .43/.72/.63/.38; Hausfotos (422) .51/.73/.66/.39 | .44/.72/.64/.38; Hausfotos .53/.74/.67/.41 (fair, v8) – schwächer, keine Sichtprüfung nötig | nein |
| 2026-12-06 | Kopf auf festen Merkmalen ausgereizt, darum nächster Hebel: Encoder selbst nachtrainieren. Neu `train_zweig.py`: letzte 6 von 12 Encoder-Blöcken als eigener Zweig (Start = v8), Fotos zufällig gespiegelt/ausgeschnitten, Antippen bleibt exakt gleich (geprüft: Abweichung 2e-7). App kann Zweig-Modell schon lesen (`segment.js`, ohne Zweig-Datei unverändert). Auftrag 026 auf der Grafikkarte | – | – | siehe nächste Zeile |
| 2026-12-06 | modell-flaechen-20261205-2345 (Auftrag 026, Encoder-Zweig n=6, 15 Durchgänge, 42 min ≈ 0,65 $) | .43/.72/.64/.40; Hausfotos (422) .51/.74/.67/.44 | .44/.72/.64/.38; Hausfotos .53/.74/.67/.41 (fair, v8) – gleichauf, Dach schwächer | nein |
| 2026-12-06 | Befund: sechster Ansatz (jetzt sogar mit nachtrainiertem Encoder) landet wieder bei ±0,01. Stichprobe 154 Prüffotos gegen Lehrer: beim Dach stecken 50 % der Fehler in 10 Fotos, dort liegt oft der Lehrer falsch (Baum als Dach, echtes Dach nicht markiert, Glasfassade als Wand, Tür fehlt) und das Modell richtig. Die Zielwerte messen damit vor allem die Übereinstimmung mit einem fehlerhaften Lehrer; die Decke liegt bei den Markierungen, nicht beim Modell. Nächster Hebel: sauberer Prüfsatz (handkorrigiert) und/oder besserer Lehrer – Nutzer entscheidet | – | – | – |
| 2026-12-06 | Nutzer: beides. Prüfsatz 1 (60 Hausfotos) auf `daten` und Knopf auf der Label-Seite; Lehrer 2 an Prüfsatz-Fotos probiert (Sichtprüfung: weniger Himmel/Baum als Dach, Giebelwand nicht mehr als Dach; erste Fassung mit niedrigeren Schwellen gab Autos als Tür, verworfen) und läuft auf allen Paketen; Auftrag 027 trainiert danach | – | – | – |
| 2026-12-07 | modell-flaechen-20261206-2352 (Auftrag 027, Lehrer-2-Markierungen, v8-Einstellung, 140 min ≈ 2,1 $) | gegen Lehrer 2: .44/.71/.62/.37; Hausfotos (390) .55/.72/.65/.39 | v8 gegen Lehrer 2: .42/.71/.62/.33; Hausfotos .49/.71/.65/.33 – Vorsprung bei Dach/Tür, aber gemessen an den eigenen Lehrer-2-Markierungen (nicht fair). Sichtprüfung 60 Prüfsatz-Fotos: gleichauf, vereinzelt Dachkante an Flachdächern. Entscheidung, sobald der handkorrigierte Prüfsatz da ist (Vorhersagen beider Modelle liegen bereit) | offen |
| 2026-12-11 | Stillstand seit 2026-12-07: keine neuen Pakete (Ziel 10.000 erreicht), kein Training, Entscheidung zu modell-flaechen-20261206-2352 wartet auf den handkorrigierten Prüfsatz. Nutzer einmal erinnert (nicht täglich wiederholen). Vercel-Fehler an 884e469 nur Bau-Ratenlimit, betrifft nur diese Textänderung, Seite läuft unverändert | – | – | – |
| 2026-12-12 | Prüfsatz 1 von Claude korrigiert (Nutzer: „Das musst du korrigieren“), 60 Fotos, im Mittel 3,4 % der Pixel geändert (Himmel/Baum als Dach, Giebel als Dach, Schaufenster als Tür, fehlende Dächer und Häuser). Nach `daten`: `pruefsatz/korrigiert-1.zip` | Prüfsatz: modell-flaechen-20261206-2352 .65/.83/.71/.32 | v8 auf dem Prüfsatz: .65/.83/.73/.39 (gegen Lehrer-1-Vormarkierung: .59/.81/.74/.47) – Lehrer-2-Modell nicht besser, Tür schwächer. v8 liegt auf dem Prüfsatz über allen bisherigen Zielwerten; neue Prüfsatz-Ziele noch festzulegen (Nutzer) | nein |
| 2026-12-13 | Nutzer: bisherige Zielwerte gelten auf dem Prüfsatz. v8 auf dem Prüfsatz .65/.83/.73/.39 – alle Ziele erreicht (Dach ≥ .55, Wand ≥ .75, Fenster ≥ .65, Tür ≥ .35). Sichtprüfung 4 Prüfsatz-Fotos: Dächer, Wände, Fenster sauber; Schwächen: Tür am knappsten, vereinzelt Autoscheibe als Fenster. „Erkennung ist gut“ gemeldet, Beenden der täglichen Prüfung vorgeschlagen | Prüfsatz: v8 .65/.83/.73/.39 | – | Ziel erreicht |
| 2026-12-14 | App: Dachvorsprung (Stirnbrett/Untersicht) wurde als Fassade erkannt (Nutzer). Neu `eaveToRoof` in `segment.js`: Wandpunkte mit Dach-Wahrscheinlichkeit ≥ 0,1 in einem schmalen Saum (≤ 6 % Bildhöhe) unter der Oberkante der Wand werden Dach. Sichtprüfung 18 Testhäuser: Vorsprünge und Giebelbretter jetzt Dach, Giebeldreiecke bleiben Wand; Flachdach-Vorsprünge ohne Dach-Signal (Testhaus 20) unverändert, vereinzelt fällt ein abgetrenntes Wandstück weg (Testhaus 10) | – | – | ja |
| 2026-12-17 | Nutzer: „Ziel erhöhen, da es nicht funktioniert“ – Ziele angehoben (siehe oben). Befund v8 je Foto (60 Prüffotos): Tür auf 62 % der Fotos mit Tür unter 0,5 (übersehen, Schaufenster oder Stromkasten als Tür), Dach auf 29 % (dunkle oder flache Dächer als Wand), Fenster oft rund oder fleckig. Die App-Regeln machten es schlechter: Dach .638 (nur Modell) → .599 (Schatten) → .571 (Schatten + Vorsprung). Schattenregel jetzt nur bei Wand-Wahrscheinlichkeit ≥ 0,4 (App-Dach jetzt 0.588). Vorsprungregel unverändert (Wunsch vom 14.12.); strenger mit EAVE_P .3 wäre Dach etwa .625, echte Vorsprünge dann teils wieder Wand – Nutzer entscheidet | – | v8 | App ja |
| 2026-12-17 | Fehler gefunden: In Auftrag 026 waren die Encoder-Blöcke versehentlich eingefroren (`requires_grad` mitkopiert), nur der Kopf lernte. Das Modell vom 2026-12-05 enthält keine neuen Encoder-Gewichte; der Befund vom 2026-12-06 („sogar mit nachtrainiertem Encoder ±0,01“, Decke liegt bei den Markierungen) gilt so nicht. Nachgemessen auf dem Prüfsatz (Dach/Wand/Fenster/Tür): Lehrer 1 .77/.91/.88/.53 (bevorzugt, weil der Prüfsatz von seiner Vormarkierung ausging), Lehrer 2 .72/.88/.83/.33, Modelle nur ~.65/.83/.73/.39 – Luft nach oben. Behoben in `train_zweig.py`, Probelauf mit Platzhalter-Gewichten läuft durch. Auftrag 028: Encoder-Zweig n=6 wirklich nachtrainieren, Lehrer 1. Modelldatei etwa 47 MB statt 33 MB, ein Durchlauf etwa ein Drittel langsamer. Server meldet sich seit 2026-12-16 01:23 UTC nicht, Auftrag startet erst danach | Prüfsatz: modell-flaechen-20261205-2345 .64/.83/.72/.38 | v8 .65/.83/.73/.39 | offen |
| 2026-12-20 | v9: Spezialist je Klasse (siehe oben), eine Datei 12,7 statt 8,4 MB. Sichtprüfung 8 Fotos (größte Gewinne und Verluste): Türen häufiger richtig, Schaufenster seltener als Tür; vereinzelt Fenster als Tür oder Tür schmaler | Prüfsatz, echte App: .59/.80/.67/.51; Tür unter 0,5 auf 50 % der Fotos | v8, echte App: .59/.80/.66/.38; 62 %. Unterschied Tür +.13 (90 %: .05 bis .21), Rest gleichauf. Modelle am selben Prüfsatz ausgewählt, kreuzvalidiert Tür .51 | ja (v9) |
| 2026-12-20 | Server lief durchgehend, konnte seit 2026-12-16 aber nicht hochladen (GitHub-Zugang abgelaufen oder ungültig, fragt nach Benutzernamen). Auftrag 028 ist dort beendet, Ergebnis noch nicht hochgeladen | – | – | offen |
| 2026-12-29 | Server lädt seit 2026-12-16 nichts mehr hoch (13 Tage), kein neues Modell; Lehrer-Workflows und Vercel in Ordnung. Nutzer an neuen GitHub-Zugang auf dem Server erinnert (nicht täglich wiederholen) | – | – | offen |
| 2026-12-31 | Server-Zugang erneuert (Nutzer, neuer GitHub-Schlüssel mit Schreibrecht), Ergebnis von Auftrag 028 hochgeladen. modell-flaechen-20261217-1914 (Encoder-Zweig n=6 wirklich nachtrainiert, 25 Durchgänge, 84 min) | Prüfsatz nur Modell .675/.826/.726/.415; echte App .61/.79/.65/.41, Tür unter 0,5 auf 53 % der Fotos | v8 nur Modell .65/.834/.726/.391; v9 echte App .59/.80/.67/.51, 50 % – Dach +.02, Tür −.10 gegen v9; Zweig ersetzt alle Spezialisten, darum keine Sichtprüfung nötig | nein |
| 2026-12-31 | Auftrag 029: Feinmodell 512 auf v9 (siehe oben), lokal mit 30 Fotos durchgetestet (Export, App-Lauf). App liest Feinmodelle jetzt mit, ändert ohne neues Modell nichts | – | – | offen |
| 2026-12-31 | modell-flaechen-20261231-1316 (Auftrag 030, Feinmodell 512 auf v9, 12 Durchgänge, 51 min ≈ 0,80 $; 029 scheiterte am leeren Runpod-Guthaben). In der App ohne Guided-Filter (Feinmodell setzt Kanten selbst; mit Filter war es schlechter: .577/.794/.672/.489). Sichtprüfung 8 Prüfsatz-Fotos: Fenster schärfer und eckiger, Bäume seltener als Wand; vereinzelt Himmelfleck als Wand | Prüfsatz, echte App: .621/.817/.733/.495; unter 0,5: Dach 31 %, Fenster 12 %, Tür 44 % | v9 echte App: .587/.801/.667/.51; Dach 29 %, Fenster 13 %, Tür 50 % – Fenster +.07, Dach +.03, Wand +.02, Tür −.02 (im Rauschen, Anteil schwacher Fotos besser) | ja (v10) |
| 2027-01-01 | App: Dachvorsprung-Regel strenger (EAVE_P .1 → .3, Nutzer: ja) und Fenster/Türen als Vierecke (`toBoxes`: zusammengewachsene Nachbarfenster an schmalen Brücken getrennt, gerade Kanten, perspektivisch schräg; nur Flächen bis 1 % des Bildes mit Füllgrad ≥ 0,8). Getestet und verworfen: Tür muss unten an der Wand stehen (Tür .495 → .42) | Prüfsatz, echte App: .640/.821/.725/.493; unter 0,5: Dach 24 %, Fenster 12 %, Tür 41 % | v10: .621/.817/.733/.495; Dach 31 %, Fenster 12 %, Tür 44 % – Dach +.02, Fenster −.008 (Vierecke kosten etwas Deckung, dafür gerade Kanten) | ja |
| 2027-01-01 | Prüfsatz 2 (139 Fotos) und 225 Lernfotos von Claude korrigiert (Prüfsatz 2: 73 von 139 Fotos geändert, im Mittel 3,5 % der Pixel; Lernfotos: 143 von 225 geändert, 4,8 %; häufigste Fehler: Markisen/Vordächer/rote Bäume/Himmel als Dach, rote Fassaden und Giebel als Dach statt Wand, Container/Tonnen/Gartentore als Tür, Schaufenster als Tür). Auftrag 031: Feinmodell mit Lernfotos (hand_x=4) | 199 Prüffotos, echte App (v10 + Vierecke): .588/.772/.665/.441; unter 0,5: Dach 31 %, Wand 5 %, Fenster 14 %, Tür 52 % (Prüfsatz 2 allein .554/.746/.631/.416 – schwerer als Prüfsatz 1) | – | offen |
| 2027-01-01 | modell-flaechen-20270101-0758 (Auftrag 032, Feinmodell 512 auf v9 mit 225 Lernfotos von Hand ×4; Auftrag 031 scheiterte, weil models/ seit v10 das Feinmodell enthält – jetzt v9 aus ml/start) | 199 Prüffotos, echte App: .601/.776/.667/.444; unter 0,5: Dach 30 %, Fenster 14 %, Tür 52 % | v10: .588/.772/.665/.441 – Dach +.013 (90 %: .005 bis .022), Rest +.002 bis +.004, nirgends schlechter | ja (v11) |
| 2027-01-01 | Lehrer-3-Probe (Workflow `lehrer3-probe`, Mask2Former Swin-L COCO-Panoptic, frei lizenziert) an 199 Prüffotos: .19/.64/.08/.08 – COCO kennt Dach/Fenster/Tür kaum, als Lehrer unbrauchbar, auch kombiniert mit Lehrer 1 schlechter. Befund: Lehrer 1 erreicht auf denselben Fotos .74/.93/.92/.69 (geschönt, weil die Handkorrektur von ihm ausging, misst aber genau, wie viel falsch war), das App-Modell nur .60/.78/.67/.44. Der Engpass ist das kleine App-Modell, nicht die Markierung | – | – | – |
