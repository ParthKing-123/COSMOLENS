import 'dart:io';

import 'package:dio/dio.dart';

import '../models/cosmo_models.dart';
import 'api_service.dart';
import 'file_picker_service.dart';

class UploadProgressState {
  final int currentFileIndex;
  final int totalFiles;
  final String currentFileName;
  final double currentFileFraction;

  const UploadProgressState({
    required this.currentFileIndex,
    required this.totalFiles,
    required this.currentFileName,
    required this.currentFileFraction,
  });

  double get overallFraction {
    if (totalFiles <= 0) return 0.0;
    return ((currentFileIndex + currentFileFraction) / totalFiles).clamp(0.0, 1.0);
  }
}

class UploadService {
  final ApiService api;
  final FilePickerService picker;

  UploadService(this.api, this.picker);

  /// Streams files sequentially to avoid loading an entire astronomical folder into RAM.
  Future<void> uploadFiles({
    required String projectId,
    required List<LocalSelectedFile> files,
    required void Function(UploadProgressState state) onProgress,
  }) async {
    for (var i = 0; i < files.length; i++) {
      final f = files[i];
      String? tempStagedPath;
      String uploadPath;

      if (f.localPath != null && f.localPath!.isNotEmpty) {
        uploadPath = f.localPath!;
      } else if (f.contentUri != null && f.contentUri!.isNotEmpty) {
        tempStagedPath = await picker.materializeContentUriToCache(f.contentUri!, f.name);
        uploadPath = tempStagedPath;
      } else {
        continue;
      }

      try {
        final form = FormData.fromMap({
          'relative_path': f.relativePath,
          'role': f.role,
          'file': await MultipartFile.fromFile(uploadPath, filename: f.name),
        });

        await api.dio.post(
          '/api/v1/projects/$projectId/files',
          data: form,
          onSendProgress: (sent, total) {
            final frac = total > 0 ? sent / total : 0.0;
            onProgress(
              UploadProgressState(
                currentFileIndex: i,
                totalFiles: files.length,
                currentFileName: f.name,
                currentFileFraction: frac,
              ),
            );
          },
        );
      } finally {
        if (tempStagedPath != null) {
          final tmp = File(tempStagedPath);
          if (await tmp.exists()) {
            await tmp.delete();
          }
        }
      }
    }
  }
}
