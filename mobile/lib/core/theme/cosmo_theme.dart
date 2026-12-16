import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

class CosmoColors {
  static const background = Color(0xFF0E0D1B);
  static const surface = Color(0xFF191827);
  static const surfaceElevated = Color(0xFF212035);
  static const border = Color(0xFF2E2C47);
  static const primaryPurple = Color(0xFF935CCB);
  static const lightPurple = Color(0xFFB89AF4);
  static const cyanAccent = Color(0xFF38BDF8);
  static const success = Color(0xFF34D399);
  static const warning = Color(0xFFFBBF24);
  static const danger = Color(0xFFF87171);
  static const textPrimary = Color(0xFFF5F5F7);
  static const textSecondary = Color(0xFFB8B8CA);
}

ThemeData buildCosmoTheme() {
  final base = ThemeData.dark(useMaterial3: true);
  final textTheme = GoogleFonts.poppinsTextTheme(base.textTheme).apply(
    bodyColor: CosmoColors.textPrimary,
    displayColor: CosmoColors.textPrimary,
  );

  return base.copyWith(
    scaffoldBackgroundColor: CosmoColors.background,
    colorScheme: const ColorScheme.dark(
      surface: CosmoColors.surface,
      primary: CosmoColors.primaryPurple,
      secondary: CosmoColors.cyanAccent,
      tertiary: CosmoColors.lightPurple,
      error: CosmoColors.danger,
      onSurface: CosmoColors.textPrimary,
      onPrimary: CosmoColors.textPrimary,
    ),
    textTheme: textTheme,
    appBarTheme: AppBarTheme(
      backgroundColor: CosmoColors.background,
      elevation: 0,
      centerTitle: false,
      titleTextStyle: textTheme.titleLarge?.copyWith(
        fontWeight: FontWeight.w600,
        color: CosmoColors.textPrimary,
      ),
    ),
    cardTheme: CardThemeData(
      color: CosmoColors.surface,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: const BorderSide(color: CosmoColors.border, width: 1),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: CosmoColors.surface,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: CosmoColors.border),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: CosmoColors.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: const BorderSide(color: CosmoColors.primaryPurple, width: 1.5),
      ),
      labelStyle: const TextStyle(color: CosmoColors.textSecondary),
      hintStyle: const TextStyle(color: CosmoColors.textSecondary),
    ),
    elevatedButtonTheme: ElevatedButtonThemeData(
      style: ElevatedButton.styleFrom(
        backgroundColor: CosmoColors.primaryPurple,
        foregroundColor: CosmoColors.textPrimary,
        padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
        textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 15),
      ),
    ),
    navigationBarTheme: NavigationBarThemeData(
      backgroundColor: CosmoColors.surface,
      indicatorColor: CosmoColors.primaryPurple.withValues(alpha: 0.25),
      labelTextStyle: WidgetStateProperty.all(
        const TextStyle(fontSize: 12, fontWeight: FontWeight.w500),
      ),
    ),
  );
}
