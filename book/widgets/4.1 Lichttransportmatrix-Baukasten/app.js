(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const number = (value, digits = 0) => value.toLocaleString('de-DE', {maximumFractionDigits: digits});
  const percent = value => `${number(100 * value, 1)}\u00a0%`;
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const modes = {
    all: 'Alles eins · Vollprojektion',
    diagonal: 'Diagonale',
    offDiagonal: 'Voll − Diagonale (RGB)',
    offset: 'Nebendiagonale bei Versatz w',
    bernoulli: 'Bernoulli · direkt betont',
    complement: 'Bernoulli · Komplement',
    difference: 'Differenz A − B',
  };
  const notes = {
    all: 'Π[m,n] = 1. Dasselbe Bild wie bei „Alles an“ im Relighting.',
    diagonal: 'Es bleibt T[m,m]: Direkttransport sowie Beiträge, die auf demselben Rasterpixel ankommen.',
    offDiagonal: 'Vollprojektion minus Diagonale, getrennt pro RGB-Kanal. Alle Beiträge zwischen unterschiedlichen Rasterpixeln bleiben erhalten.',
    offset: 'Je Kamerapixel bleibt nur das Projektorpixel w Schritte rechts auf derselben Zeile. Zwischen Rasterzeilen gibt es keinen Überlauf.',
    bernoulli: 'Beleuchtungs- und Kameramuster sind identisch. Kleineres p steigert den erwarteten Diagonalkontrast; bei festem K schwanken die gemessenen Gewichte stärker.',
    complement: 'In jeder Messung liest die Kamera die Pixel aus, an denen das Beleuchtungsmuster aus ist. Die Diagonale fällt exakt weg; der verbleibende Transport kann auch lokal sein.',
    difference: 'Das Ergebnis zeigt A minus B. Die Vorzeichen bleiben erhalten: Blau steht für positive und Orange für negative Luminanzdifferenzen.',
  };
  const arrows = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
  const srgb = linear => {
    const q = clamp(linear, 0, 1);
    return 255 * (q <= 0.0031308 ? 12.92 * q : 1.055 * q ** (1 / 2.4) - 0.055);
  };

  function draw(canvas, width, height, color) {
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const context = canvas.getContext('2d');
    const image = context.createImageData(width, height);
    for (let i = 0; i < width * height; i++) {
      const rgb = color(i);
      image.data[4 * i] = rgb[0];
      image.data[4 * i + 1] = rgb[1];
      image.data[4 * i + 2] = rgb[2];
      image.data[4 * i + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }

  function drawRGB(canvas, width, height, image, level) {
    draw(canvas, width, height, i => [srgb(image[3 * i] / level), srgb(image[3 * i + 1] / level), srgb(image[3 * i + 2] / level)]);
  }

  function signedColor(value, level) {
    const tint = value < 0 ? [255, 173, 87] : [117, 186, 255];
    const magnitude = srgb(Math.abs(value) / level) / 255;
    return tint.map(channel => channel * magnitude);
  }

  function applyTheme(dark) {
    document.documentElement.classList.toggle('dark', dark);
    $('theme').textContent = dark ? 'Helles Farbschema' : 'Dunkles Farbschema';
  }

  $('theme').addEventListener('click', () => applyTheme(!document.documentElement.classList.contains('dark')));

  function init(scene) {
    const {width, height, count, metadata} = scene;
    const level = metadata.examples.preview_white_level;
    const examples = metadata.examples.rows;
    const projector = $('projector');
    const camera = $('camera');
    const pattern = new Float32Array(count).fill(0.35);
    const exampleButtons = [];
    let selected = {...examples[0].pixel};
    let brush = {...selected};
    let stroke = null;
    let support;
    let relightFrame = 0;
    let probeFrame = 0;
    let seed = 42;
    let reciprocalDrawn = false;

    function setMarker(id, {x, y}, radius = 0) {
      const left = Math.max(0, x - radius);
      const top = Math.max(0, y - radius);
      const right = Math.min(width, x + radius + 1);
      const bottom = Math.min(height, y + radius + 1);
      Object.assign($(id).style, {
        left: `${100 * left / width}%`, top: `${100 * top / height}%`,
        width: `${100 * (right - left) / width}%`, height: `${100 * (bottom - top) / height}%`,
      });
    }

    function point(event, canvas) {
      const bounds = canvas.getBoundingClientRect();
      return {
        x: clamp(Math.floor((event.clientX - bounds.left) / bounds.width * width), 0, width - 1),
        y: clamp(Math.floor((event.clientY - bounds.top) / bounds.height * height), 0, height - 1),
      };
    }

    function move({x, y}, [dx, dy]) {
      return {x: clamp(x + dx, 0, width - 1), y: clamp(y + dy, 0, height - 1)};
    }

    function drawProjector() {
      draw(projector, width, height, i => {
        const base = srgb(pattern[i]);
        if (!$('overlay').checked || !support.peak) return [base, base, base];
        const heat = 0.86 * Math.sqrt(support.values[i] / support.peak);
        return [base * (1 - heat) + 64 * heat, base * (1 - heat) + 152 * heat, base * (1 - heat) + 255 * heat];
      });
    }

    function drawRelighting() {
      relightFrame = 0;
      drawProjector();
      drawRGB(camera, width, height, Transport.relight(scene, pattern), level);
      const active = pattern.reduce((sum, value) => sum + Number(value > 0), 0);
      $('pattern-info').textContent = `${number(active)} von ${number(count)} Projektorpixeln aktiv`;
    }

    function queueRelighting() {
      if (!relightFrame) relightFrame = requestAnimationFrame(drawRelighting);
    }

    function inspect(pixel) {
      selected = pixel;
      const m = pixel.y * width + pixel.x;
      support = Transport.row(scene, m);
      for (const id of ['camera-marker', 'support-marker']) setMarker(id, pixel);
      draw($('support'), width, height, i => {
        const intensity = support.peak ? srgb(support.values[i] / support.peak) : 0;
        return [intensity * 0.64, intensity * 0.81, intensity];
      });
      drawProjector();
      for (const {button, pixel: example} of exampleButtons) {
        button.setAttribute('aria-pressed', pixel.x === example.x && pixel.y === example.y);
      }
      $('camera-info').textContent = `Auswahl: (${pixel.x}, ${pixel.y}) · Matrixzeile ${number(m)}`;
      $('support-info').textContent = support.total ?
        `Diagonal ${percent(support.fractions[0])} · nah (≤ ${metadata.examples.local_radius_chebyshev_px} px) ${percent(support.fractions[1])} · fern ${percent(support.fractions[2])}` :
        'Dieses Kamerapixel hat keinen messbaren Beitrag.';
    }

    function showBrush(pixel) {
      brush = pixel;
      $('brush-marker').hidden = false;
      setMarker('brush-marker', brush, Number($('radius').value));
    }

    function dab({x, y}, value) {
      const radius = Number($('radius').value);
      const startX = Math.max(0, x - radius);
      const endX = Math.min(width, x + radius + 1);
      for (let row = Math.max(0, y - radius); row < Math.min(height, y + radius + 1); row++) {
        pattern.fill(value, row * width + startX, row * width + endX);
      }
    }

    function paintTo(pixel) {
      const previous = stroke.last;
      const dx = pixel.x - previous.x;
      const dy = pixel.y - previous.y;
      const steps = Math.max(Math.abs(dx), Math.abs(dy), 1);
      for (let i = 1; i <= steps; i++) {
        dab({x: Math.round(previous.x + dx * i / steps), y: Math.round(previous.y + dy * i / steps)}, stroke.value);
      }
      stroke.last = pixel;
      queueRelighting();
    }

    projector.addEventListener('contextmenu', event => event.preventDefault());
    projector.addEventListener('pointerdown', event => {
      if (stroke || ![0, 2].includes(event.button)) return;
      const pixel = point(event, projector);
      projector.focus();
      projector.setPointerCapture(event.pointerId);
      stroke = {id: event.pointerId, last: pixel, value: event.button === 2 ? 0 : Number($('ink').value)};
      showBrush(pixel);
      paintTo(pixel);
    });
    projector.addEventListener('pointermove', event => {
      if (stroke && event.pointerId !== stroke.id) return;
      const pixel = point(event, projector);
      showBrush(pixel);
      if (stroke) paintTo(pixel);
    });
    projector.addEventListener('lostpointercapture', event => {
      if (stroke?.id === event.pointerId) stroke = null;
    });
    projector.addEventListener('pointerleave', () => { $('brush-marker').hidden = true; });
    projector.addEventListener('focus', () => showBrush(brush));
    projector.addEventListener('blur', () => { $('brush-marker').hidden = true; });
    projector.addEventListener('keydown', event => {
      if (arrows[event.key]) showBrush(move(brush, arrows[event.key]));
      else if (event.key === ' ' || event.key === 'Delete' || event.key === 'Backspace') {
        dab(brush, event.key === ' ' ? Number($('ink').value) : 0);
        queueRelighting();
      } else return;
      event.preventDefault();
    });

    camera.addEventListener('click', event => inspect(point(event, camera)));
    camera.addEventListener('keydown', event => {
      if (!arrows[event.key]) return;
      event.preventDefault();
      inspect(move(selected, arrows[event.key]));
    });
    for (const example of examples) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = example.label;
      button.addEventListener('click', () => inspect({...example.pixel}));
      $('examples').append(button);
      exampleButtons.push({button, pixel: example.pixel});
    }
    for (const button of document.querySelectorAll('[data-pattern]')) {
      button.addEventListener('click', () => {
        const preset = button.dataset.pattern;
        for (let i = 0; i < count; i++) {
          const band = Math.floor((i % width) / 3);
          const row = Math.floor(Math.floor(i / width) / 3);
          pattern[i] = preset === 'white' ? 1 : preset === 'black' ? 0 : (band + (preset === 'checker' ? row : 0)) % 2;
        }
        queueRelighting();
      });
    }
    $('ink').addEventListener('input', () => { $('ink-value').textContent = number(Number($('ink').value), 2); });
    $('radius').addEventListener('input', () => {
      $('radius-value').textContent = `${$('radius').value} px`;
      setMarker('brush-marker', brush, Number($('radius').value));
    });
    $('overlay').addEventListener('change', drawProjector);
    $('reciprocity-toggle').addEventListener('change', () => {
      $('reciprocity').hidden = !$('reciprocity-toggle').checked;
      if ($('reciprocity').hidden || reciprocalDrawn) return;
      const {side, values, level} = Transport.reciprocity(scene, metadata.examples.matrix_view_bin_width);
      draw($('matrix-view'), side, side, i => {
        const t = values[i];
        const transposed = values[(i % side) * side + Math.floor(i / side)];
        const peak = Math.max(t, transposed);
        if (!peak) return [0, 0, 0];
        const whiteness = Math.min(t, transposed) / peak;
        const brightness = Math.min(1, Math.log1p(peak / (0.03 * level)) / Math.log1p(1 / 0.03));
        const tint = t >= transposed ? [117, 186, 255] : [255, 173, 87];
        return [187, 154, 255].map((common, c) => brightness * (common * whiteness + tint[c] * (1 - whiteness)));
      });
      reciprocalDrawn = true;
    });

    $('exposures').textContent = number(metadata.measurement.exposures);
    $('elements').textContent = number(count * count);
    $('capture-time').textContent = `${number(metadata.measurement.exposures / 30, 1)} s`;
    $('reciprocity-info').textContent = `Relative L²-Abweichung ohne Diagonale: ${percent(metadata.checks.transpose_relative_l2_off_diagonal)} bei Einzelkoeffizienten, ${percent(metadata.examples.matrix_view_off_diagonal_transpose_relative_l2)} nach Gruppierung. Die koaxiale Anordnung registriert dieselben Kanäle. Endliche Pfadstichproben hinterlassen sichtbare Abweichungen; T bleibt unverändert.`;

    for (const id of ['probe-mode', 'probe-a', 'probe-b']) {
      for (const [key, label] of Object.entries(modes)) {
        if (key !== 'difference' || id === 'probe-mode') $(id).add(new Option(label, key));
      }
    }
    $('probe-a').value = 'diagonal';
    $('probe-b').value = 'offset';

    function settings() {
      return {
        mode: $('probe-mode').value, a: $('probe-a').value, b: $('probe-b').value,
        p: Number($('probability').value), samples: Number($('samples').value),
        offset: Number($('offset').value), seed,
      };
    }

    function drawProbe() {
      probeFrame = 0;
      const options = settings();
      const difference = options.mode === 'difference';
      const {image, excerpt} = Transport.probe(scene, options);
      const magnitude = Math.max(...excerpt.map(Math.abs));
      const scale = magnitude || 1;
      draw($('probe-matrix'), 10, 10, i => difference ? signedColor(excerpt[i], scale) : [srgb(excerpt[i] / scale) * .72, srgb(excerpt[i] / scale) * .62, srgb(excerpt[i] / scale)]);
      const result = $('probe-result');
      if (difference) {
        draw(result, width, height, i => signedColor(Transport.luminance(image[3 * i], image[3 * i + 1], image[3 * i + 2]), level));
      } else {
        drawRGB(result, width, height, image, level);
      }
      $('probe-scale').textContent = magnitude === 0 ? 'Alle Gewichte im Ausschnitt sind null.' :
        `Gewichtsskala: ${difference ? `±${number(magnitude, 3)}` : `0 bis ${number(magnitude, 3)}`}`;
      $('result-caption').textContent = difference ? `${modes[options.a]} − ${modes[options.b]}` : modes[options.mode];
      $('probe-reference').textContent = difference ? 'Blau: A > B · Orange: B > A · feste Belichtung' : 'Gleiche Belichtung wie beim Relighting, keine automatische Normierung.';
    }

    function updateProbe() {
      const {mode, a, b, p, samples, offset} = settings();
      const active = mode === 'difference' ? [a, b] : [mode];
      $('operands').hidden = mode !== 'difference';
      $('offset-control').hidden = !active.includes('offset');
      $('random-controls').hidden = !active.some(key => key === 'bernoulli' || key === 'complement');
      $('offset-value').textContent = `${offset} px`;
      $('probability-value').textContent = percent(p);
      $('samples-value').textContent = number(samples);
      $('gain').textContent = active.includes('bernoulli') ? `Diagonalkontrast 1/p = ${number(1 / p, 2)}×` : 'Diagonale: Gewicht 0';
      $('probe-description').textContent = notes[mode];
      if (!probeFrame) probeFrame = requestAnimationFrame(drawProbe);
    }

    for (const id of ['probe-mode', 'probe-a', 'probe-b', 'offset', 'probability', 'samples']) {
      $(id).addEventListener('input', updateProbe);
    }
    $('reseed').addEventListener('click', () => { seed = (seed + 1) >>> 0; updateProbe(); });

    function showView(view) {
      for (const button of document.querySelectorAll('[data-view]')) {
        const active = button.dataset.view === view;
        button.setAttribute('aria-pressed', active);
        $(button.dataset.view).hidden = !active;
      }
      if (view === 'probing') updateProbe();
    }

    for (const button of document.querySelectorAll('[data-view]')) {
      button.addEventListener('click', () => showView(button.dataset.view));
    }

    inspect(selected);
    drawRelighting();
    showView(new URLSearchParams(location.search).get('view') === 'probing' ? 'probing' : 'relighting');
  }

  async function start() {
    try {
      if (!window.transportDataset) throw new Error('Die Datei transport-data.js fehlt.');
      if (typeof DecompressionStream !== 'function') throw new Error('Dieser Browser unterstützt das Entpacken von Gzip nicht.');
      const scene = await Transport.load(window.transportDataset);
      delete window.transportDataset;
      init(scene);
      $('loading').hidden = true;
      $('widget').hidden = false;
    } catch (error) {
      $('loading').textContent = `Das Widget konnte nicht geladen werden: ${error.message}`;
      console.error(error);
    }
  }

  start();
})();
