// A small MP4 writer for saved clips: one H.264 picture track, no sound. It takes the frames as the browser's
// video encoder gives them (Annex B: each unit after a 00 00 01 mark) and makes one ordinary file, its index
// first, so it plays and seeks everywhere. Written from the ISO base media file format (ISO/IEC 14496-12 and
// 14496-15); no library.

NV.mp4 = (() => {
  const SCALE = 90000; // time units in a second: 24, 25, 30, 50, 60 and 120 frames a second are whole numbers
  const u8 = (...v) => Uint8Array.from(v);
  const u16 = (v) => u8((v >> 8) & 255, v & 255);
  const u32 = (...values) => {
    const out = new DataView(new ArrayBuffer(4 * values.length));
    values.forEach((v, i) => out.setUint32(4 * i, v >>> 0));
    return new Uint8Array(out.buffer);
  };
  const text = (s) => Uint8Array.from(s, (c) => c.charCodeAt(0));
  const join = (parts) => {
    const out = new Uint8Array(parts.reduce((sum, p) => sum + p.length, 0));
    let at = 0;
    for (const p of parts) {
      out.set(p, at);
      at += p.length;
    }
    return out;
  };
  const box = (name, ...parts) => {
    const body = join(parts);
    return join([u32(body.length + 8), text(name), body]);
  };
  const MATRIX = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);

  // The units of one Annex B frame, without their marks.
  function units(data) {
    const found = [];
    let from = -1;
    for (let i = 0; i + 2 < data.length; i++) {
      if (data[i + 2] > 1) i += 2;
      else if (data[i] === 0 && data[i + 1] === 0 && data[i + 2] === 1) {
        if (from >= 0) found.push([from, i]);
        from = i + 3;
        i += 2;
      }
    }
    if (from >= 0) found.push([from, data.length]);
    return found.map(([a, b]) => {
      while (b > a && data[b - 1] === 0) b--; // the zeros before the next mark belong to nobody
      return data.subarray(a, b);
    });
  }

  // Collects the encoder's frames; `file()` gives the finished file as a list of parts for a Blob.
  function writer({ width, height, fps }) {
    const step = Math.round(SCALE / fps);
    const frames = []; // { parts, size, key, time (which frame of the clip it shows) }
    let sps = null, pps = null, colour = null;

    // One frame: its bytes, whether it stands alone, its time in microseconds and the encoder's colour note.
    function add(data, key, micros, colorSpace) {
      const parts = [];
      let size = 0;
      for (const unit of units(data)) {
        const kind = unit[0] & 31;
        if (kind === 7) sps ||= unit.slice();
        else if (kind === 8) pps ||= unit.slice();
        else if (kind !== 9) {
          parts.push(u32(unit.length), unit);
          size += unit.length + 4;
        }
      }
      frames.push({ parts, size, key, time: Math.round((micros / 1e6) * fps) });
      if (colorSpace && colorSpace.primaries) colour = colorSpace;
    }

    function header(first) {
      const n = frames.length, length = n * step;
      const high = [100, 110, 122, 144].includes(sps[1]);
      const avcC = box("avcC", u8(1, sps[1], sps[2], sps[3], 0xff, 0xe1), u16(sps.length), sps, u8(1), u16(pps.length),
        pps, high ? u8(0xfd, 0xf8, 0xf8, 0) : u8());
      // What the colours mean, as the encoder said it, or a player guesses and shifts them.
      const PRIMARIES = { bt709: 1, bt470bg: 5, smpte170m: 6 }, TRANSFER = { bt709: 1, smpte170m: 6, "iec61966-2-1": 13 };
      const MATRICES = { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6 };
      const colr = colour ? box("colr", text("nclx"), u16(PRIMARIES[colour.primaries] || 2),
        u16(TRANSFER[colour.transfer] || 2), u16(MATRICES[colour.matrix] ?? 2), u8(colour.fullRange ? 128 : 0)) : u8();
      const avc1 = box("avc1", u32(0), u16(0), u16(1), new Uint8Array(16), u16(width), u16(height), u32(0x480000, 0x480000, 0),
        u16(1), new Uint8Array(32), u16(24), u16(0xffff), avcC, colr);
      // Frames an encoder hands over out of order carry how much later each one is shown.
      const late = Math.max(0, ...frames.map((f, i) => i - f.time));
      const shifts = frames.map((f, i) => f.time - i + late);
      const ctts = shifts.some((s) => s) ? box("ctts", u32(0, n, ...shifts.flatMap((s) => [1, s * step]))) : u8();
      const edts = late ? box("edts", box("elst", u32(0, 1, Math.round((length / SCALE) * 1000), late * step, 0x10000))) : u8();
      const keys = frames.flatMap((f, i) => (f.key ? [i + 1] : []));
      let at = first;
      const places = frames.map((f) => (at += f.size) - f.size);
      const stbl = box("stbl", box("stsd", u32(0, 1), avc1), box("stts", u32(0, 1, n, step)), ctts,
        box("stss", u32(0, keys.length, ...keys)), box("stsc", u32(0, 1, 1, 1, 1)),
        box("stsz", u32(0, 0, n, ...frames.map((f) => f.size))), box("stco", u32(0, n, ...places)));
      const minf = box("minf", box("vmhd", u32(1, 0, 0)), box("dinf", box("dref", u32(0, 1), box("url ", u32(1)))), stbl);
      const mdia = box("mdia", box("mdhd", u32(0, 0, 0, SCALE, length), u16(0x55c4), u16(0)),
        box("hdlr", u32(0, 0), text("vide"), u32(0, 0, 0), text("Video\0")), minf);
      const ms = Math.round((length / SCALE) * 1000);
      const trak = box("trak", box("tkhd", u32(3, 0, 0, 1, 0, ms, 0, 0, 0, 0), MATRIX, u32(width << 16, height << 16)), edts, mdia);
      const moov = box("moov", box("mvhd", u32(0, 0, 0, 1000, ms, 0x10000, 0x01000000, 0, 0), MATRIX, u32(0, 0, 0, 0, 0, 0, 2)), trak);
      return join([box("ftyp", text("isom"), u32(512), text("isomiso2avc1mp41")), moov]);
    }

    return {
      add,
      get count() {
        return frames.length;
      },
      get bytes() {
        return frames.reduce((sum, f) => sum + f.size, 0);
      },
      file() {
        if (!frames.length || !sps || !pps) throw new Error("the video encoder gave no picture");
        const size = this.bytes, room = header(0).length + 8; // the index has the same length wherever the frames begin
        return [header(room), u32(size + 8), text("mdat"), ...frames.flatMap((f) => f.parts)];
      },
    };
  }

  return { writer, units };
})();
