/* Linear transport and probing on the measured, camera-major RGB matrix. */
const Transport = (() => {
  const luminance = (r, g, b) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

  async function load(dataset) {
    const {metadata, gzip} = dataset;
    const {width, height} = metadata.camera;
    const count = width * height;
    const shape = metadata.transport.shape;
    if (metadata.version !== 1 || metadata.projector.width !== width || metadata.projector.height !== height ||
        shape[0] !== count || shape[1] !== count || shape[2] !== 3 || metadata.transport.dtype !== 'float16-le') {
      throw new Error('Unerwartetes Matrixformat.');
    }
    let compressed;
    if (typeof Uint8Array.fromBase64 === 'function') {
      compressed = Uint8Array.fromBase64(gzip);
    } else {
      const bytes = atob(gzip);
      compressed = Uint8Array.from(bytes, char => char.charCodeAt(0));
    }
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    const buffer = await new Response(stream).arrayBuffer();
    if (buffer.byteLength !== count * count * 3 * 2) throw new Error('Matrixdatei unvollständig.');

    let matrix;
    if (typeof Float16Array === 'function' && new Uint8Array(new Uint16Array([1]).buffer)[0] === 1) {
      matrix = new Float32Array(new Float16Array(buffer));
    } else {
      const data = new DataView(buffer);
      matrix = new Float32Array(buffer.byteLength / 2);
      for (let i = 0; i < matrix.length; i++) {
        // The archive contains finite, nonnegative half floats.
        const bits = data.getUint16(2 * i, true);
        const exponent = bits >> 10;
        const fraction = bits & 1023;
        if (exponent >= 31) throw new Error('Ungültiger Matrixkoeffizient.');
        matrix[i] = exponent === 0 ? fraction * 2 ** -24 : (1024 + fraction) * 2 ** (exponent - 25);
      }
    }
    return {width, height, count, matrix, metadata};
  }

  function relight(scene, pattern) {
    const {matrix, count} = scene;
    const image = new Float32Array(count * 3);
    for (let m = 0; m < count; m++) {
      let r = 0, g = 0, b = 0;
      for (let n = 0, index = m * count * 3; n < count; n++, index += 3) {
        const value = pattern[n];
        r += matrix[index] * value;
        g += matrix[index + 1] * value;
        b += matrix[index + 2] * value;
      }
      image[3 * m] = r;
      image[3 * m + 1] = g;
      image[3 * m + 2] = b;
    }
    return image;
  }

  function row(scene, m) {
    const {width, count, matrix, metadata} = scene;
    const row = matrix.subarray(m * count * 3, (m + 1) * count * 3);
    const values = new Float32Array(count);
    const sums = [0, 0, 0];
    const radius = metadata.examples.local_radius_chebyshev_px;
    let peak = 0;
    for (let n = 0; n < count; n++) {
      const value = luminance(row[3 * n], row[3 * n + 1], row[3 * n + 2]);
      const distance = Math.max(Math.abs(m % width - n % width), Math.abs(Math.floor(m / width) - Math.floor(n / width)));
      sums[distance === 0 ? 0 : distance <= radius ? 1 : 2] += value;
      values[n] = value;
      peak = Math.max(peak, value);
    }
    const total = sums[0] + sums[1] + sums[2];
    return {values, peak, total, fractions: sums.map(value => total ? value / total : 0)};
  }

  function reciprocity(scene, group) {
    const {matrix, count} = scene;
    const side = Math.ceil(count / group);
    const values = new Float64Array(side * side);
    for (let m = 0; m < count; m++) {
      for (let n = 0, index = m * count * 3; n < count; n++, index += 3) {
        values[Math.floor(m / group) * side + Math.floor(n / group)] +=
          luminance(matrix[index], matrix[index + 1], matrix[index + 2]);
      }
    }
    const offDiagonal = values.filter((_, i) => i % (side + 1) !== 0).sort();
    return {side, values, level: offDiagonal[Math.floor(0.99 * offDiagonal.length)] || 1};
  }

  function popcount(bits) {
    bits -= (bits >>> 1) & 0x55555555;
    bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333);
    return (Math.imul((bits + (bits >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24);
  }

  function randomMasks(count, p, samples, seed) {
    const words = Math.ceil(samples / 32);
    const bits = new Uint32Array(count * words);
    const active = new Uint16Array(count);
    // Each exposure uses one random binary pattern, shared by both probings.
    for (let k = 0; k < samples; k++) {
      for (let n = 0; n < count; n++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        if (seed / 4294967296 < p) {
          bits[n * words + (k >>> 5)] |= 1 << (k & 31);
          active[n]++;
        }
      }
    }
    return {words, bits, active};
  }

  function probe(scene, settings) {
    const {count, width, height, matrix} = scene;
    const {mode, a, b, p, samples, seed, offset} = settings;
    const first = mode === 'difference' ? a : mode;
    const second = mode === 'difference' ? b : null;
    const stochastic = [first, second].some(key => key === 'bernoulli' || key === 'complement');
    const masks = stochastic ? randomMasks(count, p, samples, seed) : null;
    const directScale = 1 / (samples * p);
    const complementScale = directScale / (1 - p);
    const image = new Float32Array(count * 3);
    const excerpt = new Float32Array(100);
    const start = Math.floor(height / 2) * width + Math.floor((width - 10) / 2);

    function weight(key, m, n, intersections) {
      switch (key) {
        case 'all': return 1;
        case 'diagonal': return Number(m === n);
        case 'offDiagonal': return Number(m !== n);
        case 'offset': return Number(n === m + offset && m % width + offset < width);
        case 'bernoulli': return intersections * directScale;
        case 'complement': return (masks.active[n] - intersections) * complementScale;
        default: return 0;
      }
    }

    for (let m = 0; m < count; m++) {
      let r = 0, g = 0, b = 0;
      for (let n = 0, index = m * count * 3; n < count; n++, index += 3) {
        let intersections = 0;
        if (masks) {
          const {bits, words} = masks;
          for (let w = 0; w < words; w++) {
            intersections += popcount(bits[m * words + w] & bits[n * words + w]);
          }
        }
        const factor = weight(first, m, n, intersections) - weight(second, m, n, intersections);
        if (n >= start && n < start + 10 && m >= start && m < start + 10) {
          excerpt[(m - start) * 10 + n - start] = factor;
        }
        r += matrix[index] * factor;
        g += matrix[index + 1] * factor;
        b += matrix[index + 2] * factor;
      }
      image[3 * m] = r;
      image[3 * m + 1] = g;
      image[3 * m + 2] = b;
    }
    return {image, excerpt};
  }

  return {load, luminance, relight, row, reciprocity, probe};
})();
