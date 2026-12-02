import 'dart:typed_data';
import 'package:flutter/services.dart' show rootBundle;
import 'package:onnxruntime/onnxruntime.dart';

/// Переносимый «слой логики»: предобработка кадра, инференс, NMS, счётчик.
/// Никакого Flutter-видеокода здесь нет — только числа.

const classNames = [
  'white_on', 'white_off', // 0, 1
  'red_on', 'red_off',     // 2, 3
  'green_on', 'green_off', 'yellow_on', 'yellow_off',
];
const inputSize = 640;

class Box {
  final double x1, y1, x2, y2; // координаты в пикселях кадра (landscape)
  final int cls;
  final double score;
  Box(this.x1, this.y1, this.x2, this.y2, this.cls, this.score);
}

class LampDetector {
  OrtSession? _session;

  Future<void> load() async {
    OrtEnv.instance.init();
    final data = await rootBundle.load('assets/model.onnx');
    _session = OrtSession.fromBuffer(
      data.buffer.asUint8List(),
      OrtSessionOptions(),
    );
  }

  void dispose() {
    _session?.release();
    _session = null;
    OrtEnv.instance.release();
  }

  /// Кадр NV21 (Y + чередованные VU) -> список рамок.
  List<Box> detectNv21(Uint8List nv21, int w, int h) {
    final input = _preprocess(nv21, w, h);
    final memInfo = _session!.inputs.first.memoryInfo;
    final tensor = OrtTensor(memInfo, [1, 3, inputSize, inputSize]);
    tensor.data = input;
    final outputs = _session!.run(OrtSession.SessionInputs([tensor]));
    final out = outputs.first;
    final data = out.data as Float32List;
    tensor.release();
    return _postprocess(data, out.memoryInfo.shape, w, h);
  }

  /// NV21 -> letterbox(640) -> float CHW 0..1
  Float32List _preprocess(Uint8List nv21, int w, int h) {
    final rgb = Uint8List(w * h * 3);
    final ySize = w * h;
    for (var j = 0; j < h; j++) {
      for (var i = 0; i < w; i += 2) {
        final uv = ySize + (j >> 1) * w + (i & ~1);
        final v0 = (nv21[uv] & 0xFF) - 128;
        final u0 = (nv21[uv + 1] & 0xFF) - 128;
        for (var k = 0; k < 2 && i + k < w; k++) {
          final p = j * w + i + k;
          final y = (nv21[p] & 0xFF) - 16;
          final c = 1.164 * y;
          rgb[p * 3] = _clamp(c + 1.596 * v0);
          rgb[p * 3 + 1] = _clamp(c - 0.813 * v0 - 0.391 * u0);
          rgb[p * 3 + 2] = _clamp(c + 2.017 * u0);
        }
      }
    }
    final out = Float32List(3 * inputSize * inputSize);
    const plane = inputSize * inputSize;
    for (var dy = 0; dy < inputSize; dy++) {
      final sy = dy * h ~/ inputSize;
      for (var dx = 0; dx < inputSize; dx++) {
        final sx = dx * w ~/ inputSize;
        final sp = (sy * w + sx) * 3;
        out[dy * inputSize + dx] = rgb[sp] / 255.0;
        out[plane + dy * inputSize + dx] = rgb[sp + 1] / 255.0;
        out[2 * plane + dy * inputSize + dx] = rgb[sp + 2] / 255.0;
      }
    }
    return out;
  }

  /// Выход YOLOv8 [1, 4+nc, anchors] -> рамки кадра после NMS.
  List<Box> _postprocess(Float32List d, List<int> shape, int w, int h) {
    final nc = shape[1] - 4;
    final n = shape[2];
    const conf = 0.35;
    final cand = <Box>[];
    for (var a = 0; a < n; a++) {
      var best = -1.0, bestC = 0;
      for (var c = 0; c < nc; c++) {
        final s = d[(4 + c) * n + a];
        if (s > best) { best = s; bestC = c; }
      }
      if (best < conf) continue;
      final cx = d[a], cy = d[4 * n + a], bw = d[2 * n + a], bh = d[3 * n + a];
      cand.add(Box((cx - bw / 2) * w / inputSize, (cy - bh / 2) * h / inputSize,
          (cx + bw / 2) * w / inputSize, (cy + bh / 2) * h / inputSize,
          bestC, best));
    }
    return _nms(cand);
  }

  List<Box> _nms(List<Box> boxes, {double iouThr = 0.45}) {
    boxes.sort((a, b) => b.score.compareTo(a.score));
    final kept = <Box>[];
    final used = List<bool>.filled(boxes.length, false);
    for (var i = 0; i < boxes.length; i++) {
      if (used[i]) continue;
      kept.add(boxes[i]);
      for (var j = i + 1; j < boxes.length; j++) {
        if (used[j] || boxes[j].cls != boxes[i].cls) continue;
        if (_iou(boxes[i], boxes[j]) > iouThr) used[j] = true;
      }
    }
    return kept;
  }

  double _iou(Box a, Box b) {
    final ix = (a.x2 < b.x2 ? a.x2 : b.x2) - (a.x1 > b.x1 ? a.x1 : b.x1);
    final iy = (a.y2 < b.y2 ? a.y2 : b.y2) - (a.y1 > b.y1 ? a.y1 : b.y1);
    if (ix <= 0 || iy <= 0) return 0;
    final inter = ix * iy;
    final union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return union <= 0 ? 0 : inter / union;
  }
}

int _clamp(double v) => v < 0 ? 0 : (v > 255 ? 255 : v.toInt());

/// Счётчик событий: переход «не горит -> горит» с защитой от дрожания.
class LampCounter {
  final int onFrames;   // сколько подряд кадров с лампой, чтобы засчитать
  final int offFrames;  // сколько подряд без неё, чтобы разрешить следующий счёт
  LampCounter({this.onFrames = 3, this.offFrames = 5});

  int _streakOn = 0, _streakOff = 0;
  bool _armed = true;
  int count = 0;

  void update(bool present) {
    if (present) {
      _streakOff = 0;
      if (_armed && ++_streakOn >= onFrames) {
        count++;
        _armed = false;
        _streakOn = 0;
      }
    } else {
      _streakOn = 0;
      if (!_armed && ++_streakOff >= offFrames) {
        _armed = true;
        _streakOff = 0;
      }
    }
  }
}
