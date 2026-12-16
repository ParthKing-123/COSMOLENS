import 'dart:io';

import 'package:path_provider/path_provider.dart';

import 'api_service.dart';

class DownloadService {
  final ApiService api;
  DownloadService(this.api);

  Future<File> downloadArtifact(String relativeUrl, String filename) async {
    final dir = await getApplicationDocumentsDirectory();
    final exportDir = Directory('${dir.path}/cosmolens_exports');
    if (!await exportDir.exists()) {
      await exportDir.create(recursive: true);
    }
    final outPath = '${exportDir.path}/$filename';
    await api.dio.download(api.artifactUrl(relativeUrl), outPath);
    return File(outPath);
  }

  Future<int> computeLocalExportUsageBytes() async {
    final dir = await getApplicationDocumentsDirectory();
    final exportDir = Directory('${dir.path}/cosmolens_exports');
    if (!await exportDir.exists()) return 0;
    var total = 0;
    await for (final entity in exportDir.list(recursive: true)) {
      if (entity is File) {
        total += await entity.length();
      }
    }
    return total;
  }

  Future<void> clearLocalExports() async {
    final dir = await getApplicationDocumentsDirectory();
    final exportDir = Directory('${dir.path}/cosmolens_exports');
    if (await exportDir.exists()) {
      await exportDir.delete(recursive: true);
    }
  }
}
