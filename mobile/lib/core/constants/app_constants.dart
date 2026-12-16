import 'dart:io';

import 'package:flutter/foundation.dart';

class AppConstants {
  static const _envBackendUrl = String.fromEnvironment('COSMOLENS_API_URL', defaultValue: '');

  static String get defaultBackendUrl {
    if (_envBackendUrl.isNotEmpty) return _envBackendUrl;
    if (!kIsWeb && Platform.isAndroid) {
      return 'http://10.0.2.2:8000';
    }
    return 'http://127.0.0.1:8000';
  }

  static const supportedSingleExtensions = ['jpg', 'jpeg', 'png', 'fit', 'fits', 'fts'];
  static const supportedFolderExtensions = ['jpg', 'jpeg', 'png', 'fit', 'fits', 'fts'];

  static const prefBackendUrl = 'cosmolens_backend_url';
  static const prefDefaultMode = 'cosmolens_default_mode';
  static const prefPlateSolvingConsent = 'cosmolens_plate_solving_consent';
  static const prefDownloadFormat = 'cosmolens_download_format';
  static const prefProjectCache = 'cosmolens_project_cache';

  static const pipelineStages = <MapEntry<String, String>>[
    MapEntry('analysing_files', 'Analysing files'),
    MapEntry('matching_calibration', 'Matching calibration data'),
    MapEntry('calibrating', 'Calibrating exposures'),
    MapEntry('aligning_and_stacking', 'Aligning and stacking'),
    MapEntry('identifying_objects', 'Identifying celestial objects'),
    MapEntry('characterising_image', 'Analysing image characteristics'),
    MapEntry('applying_restoration', 'Applying AI restoration'),
    MapEntry('validating_details', 'Validating astronomical details'),
    MapEntry('preparing_final_image', 'Preparing final image'),
  ];
}

String formatBytes(int bytes) {
  if (bytes < 1024) return '$bytes B';
  if (bytes < 1024 * 1024) return '${(bytes / 1024).toStringAsFixed(1)} KB';
  if (bytes < 1024 * 1024 * 1024) return '${(bytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  return '${(bytes / (1024 * 1024 * 1024)).toStringAsFixed(2)} GB';
}
