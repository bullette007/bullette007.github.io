# 4.1/4.2 · Lichttransportmatrix-Baukasten

[`index.html`](index.html) im Browser öffnen. Der Ordner ist eigenständig und läuft auch per Doppelklick offline. Beim Kopieren alle Begleitdateien im gleichen Ordner behalten. `index.html?view=probing` öffnet direkt die zweite Ansicht.

Englisch ist die Standardsprache. Über **Deutsch** im Kopfbereich oder mit [`?lang=de`](index.html?lang=de) lässt sich das Widget auf Deutsch öffnen. Die Optionen sind kombinierbar, z. B. [`?view=probing&lang=de`](index.html?view=probing&lang=de).

## 4.1 · Lichttransport

- Unter **Szene und Materialien ansehen** liegt ein hochaufgelöster [Referenzrender mit beschrifteten Materialgruppen](szene.svg), auch separat verwendbar.
- Im linken Projektorbild ein Muster malen oder eine Vorlage wählen. Das Kamerabild zeigt live `i = Tp`. Ziehen malt; rechte Maustaste löscht. Mit der Tastatur: Pfeiltasten bewegen den Pinsel, Leertaste malt, Entf löscht. Ein Pinselwert von null löscht auch mit der linken Maustaste oder auf dem Touchscreen.
- Im Kamerabild ein Pixel wählen oder die drei Beispielpixel anklicken. Die Beitragskarte zeigt die betreffende Zeile `T[m,:]` in Projektorkoordinaten, unabhängig vom aktuellen Muster. Optional liegt dieselbe Zeile als blaue Markierung über dem Projektormuster.
- Die Reziprozitätsansicht vergleicht `T` und `Tᵀ` als überlagerte Luminanzmatrizen. Dafür werden je vier aufeinanderfolgende Rasterindizes pro Achse zusammengefasst. Die zugrunde liegende RGB-Matrix ist unsymmetrisiert. Der Abstand auf dem Pixelraster ist eine Einteilung der Pixelpaare und keine Klassifikation der einzelnen Lichtpfade.

## 4.2 · Probing

Für jedes Kamerapixel und jeden Kanal wird `i[m,c] = Σ_n T[m,n,c] Π[m,n]` berechnet. Neben dem Ergebnis erscheint der tatsächlich benutzte 10×10-Ausschnitt von `Π` für zehn aufeinanderfolgende Pixel in der mittleren Rasterzeile. Die Kamerabelichtung bleibt zwischen den Ansichten gleich.

| Modus | Gewicht `Π[m,n]` |
| --- | --- |
| Alles eins | `1` |
| Diagonale | `1` für `m = n`, sonst `0` |
| Voll − Diagonale (RGB) | `0` für `m = n`, sonst `1`. Exakte Differenz pro Farbkanal, angezeigt als RGB-Bild. |
| Nebendiagonale | `1` für das Projektorpixel `w` Schritte rechts vom Kamerapixel, ohne Überlauf in die nächste Rasterzeile |
| Bernoulli direkt | `Σ_k p_k[m] p_k[n] / (Kp)`. Erwartet: `1` auf der Diagonale, `p` daneben. Relativer Diagonalkontrast: `1/p`. |
| Bernoulli Komplement | `Σ_k (1−p_k[m]) p_k[n] / (Kp(1−p))`. Diagonale genau null. |
| Differenz | `Π_A − Π_B`, mit zwei wählbaren Operanden und gemeinsamem Zufallsseed; vorzeichenbehaftete Luminanzanzeige |

Die Schwankungen in den Bernoulli-Modi entstehen aus endlich vielen projizierten Masken. „Neue Zufallsmuster“ wechselt den Seed bei unverändertem `p` und `K`.

## Datengrundlage

40 × 40 Kamera- und 40 × 40 Projektorpixel, koaxial registriert. In der Szene sitzt eine satinierte Glasscheibe vor der unteren Testtafel. Der Spiegel rechts ist ideal glatt; die Vorberechnung faltet die Pfade zum Projektor an seiner Ebene auf. Damit lassen sich auch spiegelvermittelte Beiträge in Gegenrichtung abtasten. [`transport-data.js`](transport-data.js) enthält die komprimierte Matrix und Metadaten aus [`local coding/data`](../../local%20coding/data). Das Skript bindet die Daten als Begleitdatei statt per `fetch` ein, damit auch ein lokaler Start über `file://` funktioniert. Zur Aktualisierung nach einer neuen Messung aus dem Repository-Stamm:

```powershell
python "widgets/4.1 Lichttransportmatrix-Baukasten/pack_transport.py"
```
