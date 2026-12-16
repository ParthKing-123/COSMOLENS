import 'package:dio/dio.dart';

import '../models/cosmo_models.dart';

class ApiService {
  Dio _dio;
  String _baseUrl;

  ApiService(String baseUrl)
      : _baseUrl = _normalizeUrl(baseUrl),
        _dio = Dio(
          BaseOptions(
            baseUrl: _normalizeUrl(baseUrl),
            connectTimeout: const Duration(seconds: 15),
            receiveTimeout: const Duration(seconds: 120),
            sendTimeout: const Duration(minutes: 10),
          ),
        );

  static String _normalizeUrl(String url) => url.trim().replaceAll(RegExp(r'/+$'), '');

  String get baseUrl => _baseUrl;

  void updateBaseUrl(String newUrl) {
    _baseUrl = _normalizeUrl(newUrl);
    _dio = Dio(
      BaseOptions(
        baseUrl: _baseUrl,
        connectTimeout: const Duration(seconds: 15),
        receiveTimeout: const Duration(seconds: 120),
        sendTimeout: const Duration(minutes: 10),
      ),
    );
  }

  Dio get dio => _dio;

  String artifactUrl(String relativeOrFullUrl) {
    if (relativeOrFullUrl.startsWith('http')) return relativeOrFullUrl;
    return '$_baseUrl$relativeOrFullUrl';
  }

  Future<Map<String, dynamic>> getHealth() async {
    final resp = await _dio.get('/api/v1/health');
    return Map<String, dynamic>.from(resp.data as Map);
  }

  Future<Map<String, dynamic>> getCapabilities() async {
    final resp = await _dio.get('/api/v1/capabilities');
    return Map<String, dynamic>.from(resp.data as Map);
  }

  Future<ProjectSummary> createProject({
    required String name,
    required String inputMode,
    String? targetHint,
    required String processingPreference,
  }) async {
    final resp = await _dio.post(
      '/api/v1/projects',
      data: {
        'name': name,
        'input_mode': inputMode,
        'target_hint': (targetHint != null && targetHint.trim().isNotEmpty) ? targetHint.trim() : null,
        'processing_preference': processingPreference,
      },
    );
    return ProjectSummary.fromJson(Map<String, dynamic>.from(resp.data as Map));
  }

  Future<List<ProjectSummary>> listProjects() async {
    final resp = await _dio.get('/api/v1/projects');
    final list = resp.data as List<dynamic>;
    return list
        .map((e) => ProjectSummary.fromJson(Map<String, dynamic>.from(e as Map)))
        .toList();
  }

  Future<void> deleteProject(String projectId) async {
    await _dio.delete('/api/v1/projects/$projectId');
  }

  Future<Map<String, dynamic>> analyzeProject(String projectId, {String? selectedGroupId}) async {
    final resp = await _dio.post(
      '/api/v1/projects/$projectId/analyze',
      queryParameters: selectedGroupId != null ? {'selected_group_id': selectedGroupId} : null,
    );
    return Map<String, dynamic>.from(resp.data as Map);
  }

  Future<Map<String, dynamic>> getAnalysis(String projectId) async {
    final resp = await _dio.get('/api/v1/projects/$projectId/analysis');
    return Map<String, dynamic>.from(resp.data as Map);
  }

  Future<void> updateFileRole(String projectId, String fileId, String role) async {
    await _dio.patch(
      '/api/v1/projects/$projectId/files/$fileId',
      data: {'user_role': role},
    );
  }

  Future<JobStatusModel> startProcessing(
    String projectId, {
    required String processingPreference,
    required String denoisingModel,
    required bool plateSolvingEnabled,
    required bool plateSolvingConsent,
    required bool preserveLinearFits,
    bool exportTiff = false,
    String? selectedGroupId,
    double? denoisingStrength,
    double? backgroundStrength,
  }) async {
    final resp = await _dio.post(
      '/api/v1/projects/$projectId/process',
      data: {
        'processing_preference': processingPreference,
        'denoising_model': denoisingModel,
        'plate_solving': plateSolvingEnabled ? 'enabled' : 'disabled',
        'plate_solving_consent': plateSolvingConsent,
        'preserve_linear_fits': preserveLinearFits,
        'export_tiff': exportTiff,
        'selected_group_id': selectedGroupId,
        'denoising_strength': denoisingStrength,
        'background_strength': backgroundStrength,
      },
    );
    return JobStatusModel.fromJson(Map<String, dynamic>.from(resp.data as Map));
  }

  Future<JobStatusModel> getJobStatus(String jobId) async {
    final resp = await _dio.get('/api/v1/jobs/$jobId');
    return JobStatusModel.fromJson(Map<String, dynamic>.from(resp.data as Map));
  }

  Future<JobStatusModel> cancelJob(String jobId) async {
    final resp = await _dio.post('/api/v1/jobs/$jobId/cancel');
    return JobStatusModel.fromJson(Map<String, dynamic>.from(resp.data as Map));
  }

  Future<Map<String, dynamic>> getResults(String projectId) async {
    final resp = await _dio.get('/api/v1/projects/$projectId/results');
    return Map<String, dynamic>.from(resp.data as Map);
  }

  Future<Map<String, dynamic>> getReport(String projectId) async {
    final resp = await _dio.get('/api/v1/projects/$projectId/report');
    return Map<String, dynamic>.from(resp.data as Map);
  }
}
