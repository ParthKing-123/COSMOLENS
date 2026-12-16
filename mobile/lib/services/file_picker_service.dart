import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../core/constants/app_constants.dart';
import '../models/cosmo_models.dart';

class FolderSelectionResult {
  final String folderName;
  final List<LocalSelectedFile> supportedFiles;
  final List<LocalSelectedFile> unsupportedFiles;

  const FolderSelectionResult({
    required this.folderName,
    required this.supportedFiles,
    required this.unsupportedFiles,
  });

  int get totalSupportedBytes =>
      supportedFiles.fold<int>(0, (sum, item) => sum + item.sizeBytes);
}

class FilePickerService {
  static const MethodChannel _safChannel = MethodChannel('com.cosmolens.cosmolens_mobile/saf');

  static bool isSupportedExt(String fileName, {bool allowZip = false}) {
    final idx = fileName.lastIndexOf('.');
    if (idx < 0) return false;
    final ext = fileName.substring(idx + 1).toLowerCase();
    if (allowZip && ext == 'zip') return true;
    return AppConstants.supportedSingleExtensions.contains(ext);
  }

  Future<LocalSelectedFile?> pickSingleImage({String role = 'auto'}) async {
    // Use FileType.any because Android/iOS media pickers hide .fits/.fit/.fts
    final f = await FilePicker.pickFile(
      type: FileType.any,
    );
    if (f == null) return null;
    final path = f.path;
    if (path == null) return null;

    final supported = isSupportedExt(f.name);
    final size = await f.length() ?? 0;
    return LocalSelectedFile(
      name: f.name,
      relativePath: f.name,
      sizeBytes: size,
      localPath: path,
      role: role,
      supported: supported,
    );
  }

  Future<FolderSelectionResult?> pickFolder({String role = 'auto'}) async {
    if (!kIsWeb && Platform.isAndroid) {
      final raw = await _safChannel.invokeMethod<Map<dynamic, dynamic>>('pickDirectoryTree');
      if (raw == null) return null;

      final folderName = (raw['folderName'] as String?) ?? 'Selected Folder';
      final rawFiles = (raw['files'] as List<dynamic>? ?? []);
      final supported = <LocalSelectedFile>[];
      final unsupported = <LocalSelectedFile>[];

      for (final item in rawFiles) {
        final m = Map<String, dynamic>.from(item as Map);
        final name = m['name'] as String;
        final rel = m['relativePath'] as String;
        final size = (m['sizeBytes'] as num?)?.toInt() ?? 0;
        final uri = m['uri'] as String;
        final ok = isSupportedExt(name);
        final entry = LocalSelectedFile(
          name: name,
          relativePath: rel,
          sizeBytes: size,
          contentUri: uri,
          role: role,
          supported: ok,
        );
        if (ok) {
          supported.add(entry);
        } else {
          unsupported.add(entry);
        }
      }

      return FolderSelectionResult(
        folderName: folderName,
        supportedFiles: supported,
        unsupportedFiles: unsupported,
      );
    }

    // iOS / Desktop directory picker
    final dirPath = await FilePicker.getDirectoryPath();
    if (dirPath == null) return null;
    final rootDir = Directory(dirPath);
    if (!await rootDir.exists()) return null;

    final supported = <LocalSelectedFile>[];
    final unsupported = <LocalSelectedFile>[];
    await for (final entity in rootDir.list(recursive: true, followLinks: false)) {
      if (entity is! File) continue;
      final rel = entity.path.substring(rootDir.path.length).replaceAll('\\', '/').replaceFirst(RegExp(r'^/'), '');
      final name = entity.uri.pathSegments.last;
      final size = await entity.length();
      final ok = isSupportedExt(name);
      final entry = LocalSelectedFile(
        name: name,
        relativePath: rel,
        sizeBytes: size,
        localPath: entity.path,
        role: role,
        supported: ok,
      );
      if (ok) {
        supported.add(entry);
      } else {
        unsupported.add(entry);
      }
    }

    return FolderSelectionResult(
      folderName: rootDir.uri.pathSegments.where((e) => e.isNotEmpty).lastOrNull ?? 'Selected Folder',
      supportedFiles: supported,
      unsupportedFiles: unsupported,
    );
  }

  Future<FolderSelectionResult?> pickMultipleFilesFallback({String role = 'auto'}) async {
    final files = await FilePicker.pickFiles(
      type: FileType.any,
    );
    if (files.isEmpty) return null;

    final supported = <LocalSelectedFile>[];
    final unsupported = <LocalSelectedFile>[];
    for (final f in files) {
      if (f.path == null) continue;
      final ok = isSupportedExt(f.name);
      final size = await f.length() ?? 0;
      final entry = LocalSelectedFile(
        name: f.name,
        relativePath: f.name,
        sizeBytes: size,
        localPath: f.path,
        role: role,
        supported: ok,
      );
      if (ok) {
        supported.add(entry);
      } else {
        unsupported.add(entry);
      }
    }
    return FolderSelectionResult(
      folderName: '${supported.length} selected files',
      supportedFiles: supported,
      unsupportedFiles: unsupported,
    );
  }

  Future<LocalSelectedFile?> pickZipFallback({String role = 'auto'}) async {
    final f = await FilePicker.pickFile(
      type: FileType.custom,
      allowedExtensions: ['zip'],
    );
    if (f == null) return null;
    if (f.path == null) return null;
    final size = await f.length() ?? 0;
    return LocalSelectedFile(
      name: f.name,
      relativePath: f.name,
      sizeBytes: size,
      localPath: f.path,
      role: role,
      supported: true,
    );
  }

  Future<String> materializeContentUriToCache(String contentUri, String fileName) async {
    final path = await _safChannel.invokeMethod<String>(
      'copyUriToCache',
      {'uri': contentUri, 'fileName': fileName},
    );
    if (path == null || path.isEmpty) {
      throw Exception('Failed to stream SAF content URI: $fileName');
    }
    return path;
  }
}
