import 'package:flutter/material.dart';

import '../core/theme/cosmo_theme.dart';

class BeforeAfterSlider extends StatefulWidget {
  final ImageProvider beforeImage;
  final ImageProvider afterImage;
  final String beforeLabel;
  final String afterLabel;

  const BeforeAfterSlider({
    super.key,
    required this.beforeImage,
    required this.afterImage,
    this.beforeLabel = 'Before',
    this.afterLabel = 'After',
  });

  @override
  State<BeforeAfterSlider> createState() => _BeforeAfterSliderState();
}

class _BeforeAfterSliderState extends State<BeforeAfterSlider> {
  double _split = 0.5;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth;
        final height = constraints.maxHeight;
        final dividerX = width * _split;

        return GestureDetector(
          onHorizontalDragUpdate: (details) {
            setState(() {
              _split = ((details.localPosition.dx) / width).clamp(0.02, 0.98);
            });
          },
          onTapDown: (details) {
            setState(() {
              _split = ((details.localPosition.dx) / width).clamp(0.02, 0.98);
            });
          },
          child: Stack(
            fit: StackFit.expand,
            children: [
              // After image (full base)
              Image(image: widget.afterImage, fit: BoxFit.contain),
              // Before image clipped to left side
              ClipRect(
                clipper: _LeftClipper(dividerX),
                child: Image(image: widget.beforeImage, fit: BoxFit.contain),
              ),
              // Vertical divider line & handle
              Positioned(
                left: dividerX - 1.5,
                top: 0,
                bottom: 0,
                child: Container(width: 3, color: CosmoColors.cyanAccent),
              ),
              Positioned(
                left: dividerX - 16,
                top: (height / 2) - 16,
                child: Container(
                  width: 32,
                  height: 32,
                  decoration: BoxDecoration(
                    color: CosmoColors.surface,
                    shape: BoxShape.circle,
                    border: Border.all(color: CosmoColors.cyanAccent, width: 2),
                  ),
                  child: const Icon(
                    Icons.compare_arrows_rounded,
                    size: 18,
                    color: CosmoColors.textPrimary,
                  ),
                ),
              ),
              Positioned(
                left: 12,
                top: 12,
                child: _Badge(label: widget.beforeLabel),
              ),
              Positioned(
                right: 12,
                top: 12,
                child: _Badge(label: widget.afterLabel),
              ),
            ],
          ),
        );
      },
    );
  }
}

class _LeftClipper extends CustomClipper<Rect> {
  final double width;
  _LeftClipper(this.width);

  @override
  Rect getClip(Size size) => Rect.fromLTWH(0, 0, width, size.height);

  @override
  bool shouldReclip(_LeftClipper oldClipper) => oldClipper.width != width;
}

class _Badge extends StatelessWidget {
  final String label;
  const _Badge({required this.label});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: CosmoColors.background.withValues(alpha: 0.8),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: CosmoColors.border),
      ),
      child: Text(
        label,
        style: const TextStyle(
          fontSize: 11,
          fontWeight: FontWeight.w600,
          color: CosmoColors.textPrimary,
        ),
      ),
    );
  }
}
