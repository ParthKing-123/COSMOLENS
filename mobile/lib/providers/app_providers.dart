import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../core/constants/app_constants.dart';
import '../models/cosmo_models.dart';
import '../services/api_service.dart';
import '../services/download_service.dart';
import '../services/file_picker_service.dart';
import '../services/upload_service.dart';

class AppSettingsState {
  final String backendUrl;
  final String defaultMode;
  final bool plateSolvingConsent;
  final String downloadFormat;

  const AppSettingsState({
    required this.backendUrl,
    required this.defaultMode,
    required this.plateSolvingConsent,
    required this.downloadFormat,
  });

  AppSettingsState copyWith({
    String? backendUrl,
    String? defaultMode,
    bool? plateSolvingConsent,
    String? downloadFormat,
  }) =>
      AppSettingsState(
        backendUrl: backendUrl ?? this.backendUrl,
        defaultMode: defaultMode ?? this.defaultMode,
        plateSolvingConsent: plateSolvingConsent ?? this.plateSolvingConsent,
        downloadFormat: downloadFormat ?? this.downloadFormat,
      );
}

class AppSettingsNotifier extends StateNotifier<AppSettingsState> {
  AppSettingsNotifier(this._api)
      : super(
          const AppSettingsState(
            backendUrl: AppConstants.defaultBackendUrl,
            defaultMode: 'auto',
            plateSolvingConsent: false,
            downloadFormat: 'png',
          ),
        ) {
    _load();
  }

  final ApiService _api;

  Future<void> _load() async {
    final prefs = await SharedPreferences.getInstance();
    final url = prefs.getString(AppConstants.prefBackendUrl) ?? AppConstants.defaultBackendUrl;
    final mode = prefs.getString(AppConstants.prefDefaultMode) ?? 'auto';
    final consent = prefs.getBool(AppConstants.prefPlateSolvingConsent) ?? false;
    final fmt = prefs.getString(AppConstants.prefDownloadFormat) ?? 'png';
    _api.updateBaseUrl(url);
    state = AppSettingsState(
      backendUrl: url,
      defaultMode: mode,
      plateSolvingConsent: consent,
      downloadFormat: fmt,
    );
  }

  Future<void> setBackendUrl(String url) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(AppConstants.prefBackendUrl, url.trim());
    _api.updateBaseUrl(url.trim());
    state = state.copyWith(backendUrl: url.trim());
  }

  Future<void> setDefaultMode(String mode) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(AppConstants.prefDefaultMode, mode);
    state = state.copyWith(defaultMode: mode);
  }

  Future<void> setPlateSolvingConsent(bool value) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(AppConstants.prefPlateSolvingConsent, value);
    state = state.copyWith(plateSolvingConsent: value);
  }

  Future<void> setDownloadFormat(String fmt) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(AppConstants.prefDownloadFormat, fmt);
    state = state.copyWith(downloadFormat: fmt);
  }
}

class ProjectsNotifier extends StateNotifier<AsyncValue<List<ProjectSummary>>> {
  ProjectsNotifier(this._api) : super(const AsyncValue.loading()) {
    refresh();
  }

  final ApiService _api;

  Future<void> refresh() async {
    try {
      final list = await _api.listProjects();
      state = AsyncValue.data(list);
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(
        AppConstants.prefProjectCache,
        jsonEncode(list.map((e) => e.toJson()).toList()),
      );
    } catch (e, st) {
      // Load cached history on offline startup so project history persists across restarts
      final prefs = await SharedPreferences.getInstance();
      final cachedStr = prefs.getString(AppConstants.prefProjectCache);
      if (cachedStr != null) {
        final raw = jsonDecode(cachedStr) as List<dynamic>;
        final cached = raw
            .map((e) => ProjectSummary.fromJson(Map<String, dynamic>.from(e as Map)))
            .toList();
        state = AsyncValue.data(cached);
      } else {
        state = AsyncValue.error(e, st);
      }
    }
  }

  Future<void> deleteProject(String projectId) async {
    await _api.deleteProject(projectId);
    await refresh();
  }
}

final apiServiceProvider = Provider<ApiService>((ref) {
  return ApiService(AppConstants.defaultBackendUrl);
});

final filePickerServiceProvider = Provider<FilePickerService>((ref) => FilePickerService());

final uploadServiceProvider = Provider<UploadService>((ref) {
  return UploadService(ref.watch(apiServiceProvider), ref.watch(filePickerServiceProvider));
});

final downloadServiceProvider = Provider<DownloadService>((ref) {
  return DownloadService(ref.watch(apiServiceProvider));
});

final appSettingsProvider = StateNotifierProvider<AppSettingsNotifier, AppSettingsState>((ref) {
  return AppSettingsNotifier(ref.watch(apiServiceProvider));
});

final projectsProvider =
    StateNotifierProvider<ProjectsNotifier, AsyncValue<List<ProjectSummary>>>((ref) {
  return ProjectsNotifier(ref.watch(apiServiceProvider));
});
