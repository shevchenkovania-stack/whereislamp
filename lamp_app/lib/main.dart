import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'detector.dart';

void main() => runApp(const LampApp());

class LampApp extends StatelessWidget {
  const LampApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'Lamp counter',
        theme: ThemeData(useMaterial3: true, brightness: Brightness.dark),
        home: const CameraScreen(),
      );
}

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});
  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _controller;
  final _detector = LampDetector();
  final _white = LampCounter();
  final _red = LampCounter();
  List<Box> _boxes = [];
  Size _frameSize = Size.zero;
  double _rotation = 90; // ориентация сенсора, градусов
  DateTime _lastProcess = DateTime.fromMillisecondsSinceEpoch(0);
  bool _busy = false;
  String _status = 'загрузка модели...';

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    await _detector.load();
    final cameras = await availableCameras();
    final back = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    final controller = CameraController(
      back,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );
    await controller.initialize();
    _rotation = controller.description.sensorsOrientation.toDouble();
    await controller.startImageStream(_onFrame);
    if (!mounted) return;
    setState(() {
      _controller = controller;
      _status = 'вижу лампы';
    });
  }

  void _onFrame(CameraImage image) {
    final now = DateTime.now();
    if (_busy || now.difference(_lastProcess).inMilliseconds < 120) return;
    _busy = true;
    _lastProcess = now;
    try {
      // NV21: плоскость Y + чередованные VU одной плоскостью
      final y = image.planes[0].bytes;
      final vu = image.planes[1].bytes;
      final w = image.width, h = image.height;
      final nv21 = Uint8List(y.length + vu.length)..setRange(0, y.length, y)
        ..setRange(y.length, y.length + vu.length, vu);
      final boxes = _detector.detectNv21(nv21, w, h);
      _white.update(boxes.any((b) => b.cls == 0));
      _red.update(boxes.any((b) => b.cls == 2));
      if (mounted) {
        setState(() {
          _boxes = boxes;
          _frameSize = Size(w.toDouble(), h.toDouble());
        });
      }
    } catch (e) {
      if (mounted) setState(() => _status = 'ошибка: $e');
    } finally {
      _busy = false;
    }
  }

  @override
  void dispose() {
    _controller?.dispose();
    _detector.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return Scaffold(body: Center(child: Text(_status)));
    }
    return Scaffold(
      body: Stack(
        fit: StackFit.expand,
        children: [
          CameraPreview(controller),
          CustomPaint(painter: _BoxPainter(_boxes, _frameSize, _rotation)),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                children: [
                  _chip('БЕЛАЯ', _white.count, Colors.white),
                  _chip('КРАСНАЯ', _red.count, Colors.redAccent),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _chip(String label, int count, Color color) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
        decoration: BoxDecoration(
          color: Colors.black54,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: color, width: 2),
        ),
        child: Text('$label: $count',
            style: TextStyle(color: color, fontSize: 20)),
      );
}

class _BoxPainter extends CustomPainter {
  final List<Box> boxes;
  final Size frame;
  final double rotation;
  _BoxPainter(this.boxes, this.frame, this.rotation);

  @override
  void paint(Canvas canvas, Size size) {
    if (frame.isEmpty) return;
    // Масштабирование кадров в виджет с учётом поворота сенсора.
    final rad = rotation * 3.14159 / 180;
    final cos = _normCos(rad), sin = _normSin(rad);
    // Отображаемая область (предпросмотр заполняет экран, crop) — упрощённо
    // вписываем кадр в виджет.
    final sx = size.width / frame.width;
    final sy = size.height / frame.height;
    for (final b in boxes) {
      final pts = [
        Offset(b.x1 * sx, b.y1 * sy),
        Offset(b.x2 * sx, b.y1 * sy),
        Offset(b.x2 * sx, b.y2 * sy),
        Offset(b.x1 * sx, b.y2 * sy),
      ];
      final rotated = pts
          .map((p) => Offset(
                size.width / 2 + (p.dx - size.width / 2) * cos - (p.dy - size.height / 2) * sin,
                size.height / 2 + (p.dx - size.width / 2) * sin + (p.dy - size.height / 2) * cos,
              ))
          .toList();
      double minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
      for (final p in rotated) {
        minX = p.dx < minX ? p.dx : minX;
        minY = p.dy < minY ? p.dy : minY;
        maxX = p.dx > maxX ? p.dx : maxX;
        maxY = p.dy > maxY ? p.dy : maxY;
      }
      final color = const [Colors.white, Colors.grey, Colors.red, Colors.red,
          Colors.green, Colors.green, Colors.yellow, Colors.yellow][b.cls];
      canvas.drawRect(
        Rect.fromLTRB(minX, minY, maxX, maxY),
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 3,
      );
      final tp = TextPainter(
        text: TextSpan(
          text: classNames[b.cls],
          style: TextStyle(color: color, fontSize: 14, fontWeight: FontWeight.bold),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, Offset(minX, minY - 20));
    }
  }

  double _normCos(double r) {
    final c = (rotation % 360).abs();
    if (c == 90 || c == 270) return 0;
    return c == 180 ? -1 : 1;
  }

  double _normSin(double r) =>
      (rotation % 360) == 90 ? 1 : ((rotation % 360) == 270 ? -1 : 0);

  @override
  bool shouldRepaint(_BoxPainter old) =>
      old.boxes != boxes || old.frame != frame;
}
