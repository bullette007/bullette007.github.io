(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  let lang = params.get('lang') === 'de' ? 'de' : 'en';
  const t = (en, de) => lang === 'de' ? de : en;
  const number = (value, digits = 0) => value.toLocaleString(t('en-US', 'de-DE'), {maximumFractionDigits: digits});
  const percent = value => new Intl.NumberFormat(t('en-US', 'de-DE'), {style: 'percent', maximumFractionDigits: 1}).format(value);
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const modes = {
    all: ['All ones · full projection', 'Alles eins · Vollprojektion'],
    diagonal: ['Diagonal', 'Diagonale'],
    offDiagonal: ['Full − diagonal (RGB)', 'Voll − Diagonale (RGB)'],
    offset: ['Offset diagonal at distance w', 'Nebendiagonale bei Versatz w'],
    bernoulli: ['Bernoulli · direct emphasis', 'Bernoulli · direkt betont'],
    complement: ['Bernoulli · complement', 'Bernoulli · Komplement'],
    difference: ['Difference A − B', 'Differenz A − B'],
  };
  const notes = {
    all: ['Π[m,n] = 1. This gives the same image as “All on” in the light transport view.',
      'Π[m,n] = 1. Dasselbe Bild wie bei „Alles an“ im Relighting.'],
    diagonal: ['Only T[m,m] remains: direct transport and contributions that reach the same grid position.',
      'Es bleibt T[m,m]: Direkttransport sowie Beiträge, die auf demselben Rasterpixel ankommen.'],
    offDiagonal: ['Full projection minus the diagonal, computed per RGB channel. All contributions between different grid positions remain.',
      'Vollprojektion minus Diagonale, getrennt pro RGB-Kanal. Alle Beiträge zwischen unterschiedlichen Rasterpixeln bleiben erhalten.'],
    offset: ['For each camera pixel, only the projector pixel w steps to the right on the same row contributes. There is no wraparound between rows.',
      'Je Kamerapixel bleibt nur das Projektorpixel w Schritte rechts auf derselben Zeile. Zwischen Rasterzeilen gibt es keinen Überlauf.'],
    bernoulli: ['The projector and camera patterns are identical. Lower p increases the expected diagonal contrast; at fixed K, the measured weights vary more.',
      'Beleuchtungs- und Kameramuster sind identisch. Kleineres p steigert den erwarteten Diagonalkontrast; bei festem K schwanken die gemessenen Gewichte stärker.'],
    complement: ['In each measurement, the camera reads the pixels that are off in the projector pattern. The diagonal is exactly zero; the remaining transport can still be local.',
      'In jeder Messung liest die Kamera die Pixel aus, an denen das Beleuchtungsmuster aus ist. Die Diagonale fällt exakt weg; der verbleibende Transport kann auch lokal sein.'],
    difference: ['The result shows A minus B. Blue indicates positive luminance differences and orange indicates negative differences.',
      'Das Ergebnis zeigt A minus B. Die Vorzeichen bleiben erhalten: Blau steht für positive und Orange für negative Luminanzdifferenzen.'],
  };
  const exampleLabels = {
    'Direkt: freie Wand': 'Direct: unobstructed wall',
    'Lokal: satiniertes Glas': 'Local: frosted glass',
    'Fern: glatter Spiegel': 'Distant: smooth mirror',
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
    $('theme').textContent = dark ? t('Light theme', 'Helles Farbschema') : t('Dark theme', 'Dunkles Farbschema');
  }

  $('theme').addEventListener('click', () => applyTheme(!document.documentElement.classList.contains('dark')));

  const translations = [];
  for (const [marker, property] of Object.entries({
    'data-de': 'textContent', 'data-de-html': 'innerHTML', 'data-de-label': 'ariaLabel', 'data-de-alt': 'alt',
  })) {
    for (const element of document.querySelectorAll(`[${marker}]`)) {
      translations.push({element, property, en: element[property], de: element.getAttribute(marker)});
    }
  }
  let loadMessage = ['Loading and decompressing the light transport matrix …', 'Lade und entpacke die Lichttransportmatrix …'];
  let refreshScene;

  function applyLanguage() {
    document.documentElement.lang = lang;
    for (const {element, property, en, de} of translations) element[property] = t(en, de);
    $('language').textContent = t('Deutsch', 'English');
    $('language').lang = t('de', 'en');
    const sceneUrl = t('szene.svg#en', 'szene.svg');
    $('scene-link').setAttribute('href', sceneUrl);
    $('scene-image').setAttribute('src', sceneUrl);
    applyTheme(document.documentElement.classList.contains('dark'));
    $('loading').textContent = t(...loadMessage);
    refreshScene?.();
  }

  $('language').addEventListener('click', () => {
    lang = t('de', 'en');
    applyLanguage();
  });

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
      updatePatternInfo();
    }

    function updatePatternInfo() {
      const active = pattern.reduce((sum, value) => sum + Number(value > 0), 0);
      $('pattern-info').textContent = t(`${number(active)} of ${number(count)} projector pixels active`,
        `${number(active)} von ${number(count)} Projektorpixeln aktiv`);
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
      updatePixelInfo();
    }

    function updatePixelInfo() {
      const {x, y} = selected;
      const row = number(y * width + x);
      $('camera-info').textContent = t(`Selected: (${x}, ${y}) · matrix row ${row}`, `Auswahl: (${x}, ${y}) · Matrixzeile ${row}`);
      const [diagonal, local, distant] = support.fractions.map(percent);
      const radius = metadata.examples.local_radius_chebyshev_px;
      $('support-info').textContent = support.total
        ? `Diagonal ${diagonal} · ${t('near', 'nah')} (≤ ${radius} px) ${local} · ${t('far', 'fern')} ${distant}`
        : t('No measurable contribution reaches this camera pixel.', 'Dieses Kamerapixel hat keinen messbaren Beitrag.');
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
      button.addEventListener('click', () => inspect({...example.pixel}));
      $('examples').append(button);
      exampleButtons.push({button, ...example});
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
    function updateInkValue() {
      $('ink-value').textContent = number(Number($('ink').value), 2);
    }
    $('ink').addEventListener('input', updateInkValue);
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

    for (const id of ['probe-mode', 'probe-a', 'probe-b']) {
      for (const key of Object.keys(modes)) {
        if (key !== 'difference' || id === 'probe-mode') $(id).add(new Option(t(...modes[key]), key));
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
      const bound = number(magnitude, 3);
      const range = difference ? `±${bound}` : t(`0 to ${bound}`, `0 bis ${bound}`);
      $('probe-scale').textContent = magnitude === 0
        ? t('All weights in the excerpt are zero.', 'Alle Gewichte im Ausschnitt sind null.')
        : t(`Weight scale: ${range}`, `Gewichtsskala: ${range}`);
      $('result-caption').textContent = difference ? `${t(...modes[options.a])} − ${t(...modes[options.b])}` : t(...modes[options.mode]);
      $('probe-reference').textContent = difference
        ? t('Blue: A > B · Orange: B > A · fixed exposure', 'Blau: A > B · Orange: B > A · feste Belichtung')
        : t('Same exposure as in the light transport view, with no automatic normalization.', 'Gleiche Belichtung wie beim Relighting, keine automatische Normierung.');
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
      const contrast = `${number(1 / p, 2)}×`;
      $('gain').textContent = active.includes('bernoulli')
        ? t(`Diagonal contrast 1/p = ${contrast}`, `Diagonalkontrast 1/p = ${contrast}`)
        : t('Diagonal: weight 0', 'Diagonale: Gewicht 0');
      $('probe-description').textContent = t(...notes[mode]);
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

    function updateSceneLanguage() {
      updateInkValue();
      updatePatternInfo();
      updatePixelInfo();
      for (const {button, label} of exampleButtons) button.textContent = t(exampleLabels[label] ?? label, label);
      $('exposures').textContent = number(metadata.measurement.exposures);
      $('elements').textContent = number(count * count);
      $('capture-time').textContent = `${number(metadata.measurement.exposures / 30, 1)} s`;
      const individual = percent(metadata.checks.transpose_relative_l2_off_diagonal);
      const grouped = percent(metadata.examples.matrix_view_off_diagonal_transpose_relative_l2);
      $('reciprocity-info').textContent = t(
        `Relative L² difference excluding the diagonal: ${individual} for individual coefficients, ${grouped} after binning. The coaxial layout aligns the same channels. Finite path sampling leaves visible differences; T is unchanged.`,
        `Relative L²-Abweichung ohne Diagonale: ${individual} bei Einzelkoeffizienten, ${grouped} nach Gruppierung. Die koaxiale Anordnung registriert dieselben Kanäle. Endliche Pfadstichproben hinterlassen sichtbare Abweichungen; T bleibt unverändert.`);
      for (const id of ['probe-mode', 'probe-a', 'probe-b']) {
        for (const option of $(id).options) option.textContent = t(...modes[option.value]);
      }
      if (!$('probing').hidden) updateProbe();
    }

    inspect(selected);
    drawRelighting();
    showView(params.get('view') === 'probing' ? 'probing' : 'relighting');
    updateSceneLanguage();
    return updateSceneLanguage;
  }

  async function start() {
    try {
      if (!window.transportDataset) {
        loadMessage = ['The file transport-data.js is missing.', 'Die Datei transport-data.js fehlt.'];
      } else if (typeof DecompressionStream !== 'function') {
        loadMessage = ['This browser does not support gzip decompression.', 'Dieser Browser unterstützt das Entpacken von Gzip nicht.'];
      } else {
        const scene = await Transport.load(window.transportDataset);
        delete window.transportDataset;
        refreshScene = init(scene);
        $('loading').hidden = true;
        $('widget').hidden = false;
        return;
      }
    } catch (error) {
      loadMessage = ['The light transport widget could not be loaded.', 'Das Lichttransport-Widget konnte nicht geladen werden.'];
      console.error(error);
    }
    $('loading').textContent = t(...loadMessage);
  }

  applyLanguage();
  start();
})();
