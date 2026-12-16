class LocalSelectedFile {
  final String name;
  final String relativePath;
  final int sizeBytes;
  final String? localPath;
  final String? contentUri;
  final String role;
  final bool supported;

  const LocalSelectedFile({
    required this.name,
    required this.relativePath,
    required this.sizeBytes,
    this.localPath,
    this.contentUri,
    this.role = 'auto',
    this.supported = true,
  });

  String get extension {
    final idx = name.lastIndexOf('.');
    return idx >= 0 ? name.substring(idx + 1).toLowerCase() : '';
  }

  bool get isFits => const {'fit', 'fits', 'fts'}.contains(extension);

  LocalSelectedFile copyWith({String? role}) => LocalSelectedFile(
        name: name,
        relativePath: relativePath,
        sizeBytes: sizeBytes,
        localPath: localPath,
        contentUri: contentUri,
        role: role ?? this.role,
        supported: supported,
      );
}

class ProjectSummary {
  final String projectId;
  final String name;
  final String inputMode;
  final String? targetHint;
  final String processingPreference;
  final String status;
  final String? identifiedTarget;
  final int fileCount;
  final String? latestJobId;
  final String? thumbnailArtifactId;
  final DateTime createdAt;

  const ProjectSummary({
    required this.projectId,
    required this.name,
    required this.inputMode,
    this.targetHint,
    required this.processingPreference,
    required this.status,
    this.identifiedTarget,
    required this.fileCount,
    this.latestJobId,
    this.thumbnailArtifactId,
    required this.createdAt,
  });

  factory ProjectSummary.fromJson(Map<String, dynamic> json) => ProjectSummary(
        projectId: json['project_id'] as String,
        name: json['name'] as String,
        inputMode: (json['input_mode'] as String?) ?? 'single',
        targetHint: json['target_hint'] as String?,
        processingPreference: (json['processing_preference'] as String?) ?? 'auto',
        status: (json['status'] as String?) ?? 'created',
        identifiedTarget: json['identified_target'] as String?,
        fileCount: (json['file_count'] as num?)?.toInt() ?? 0,
        latestJobId: json['latest_job_id'] as String?,
        thumbnailArtifactId: json['thumbnail_artifact_id'] as String?,
        createdAt: DateTime.tryParse(json['created_at']?.toString() ?? '') ?? DateTime.now(),
      );

  Map<String, dynamic> toJson() => {
        'project_id': projectId,
        'name': name,
        'input_mode': inputMode,
        'target_hint': targetHint,
        'processing_preference': processingPreference,
        'status': status,
        'identified_target': identifiedTarget,
        'file_count': fileCount,
        'latest_job_id': latestJobId,
        'thumbnail_artifact_id': thumbnailArtifactId,
        'created_at': createdAt.toIso8601String(),
      };
}

class JobStatusModel {
  final String jobId;
  final String projectId;
  final String status;
  final String stage;
  final double? progress;
  final int? completedFrames;
  final int? totalFrames;
  final String message;
  final List<String> warnings;
  final List<String> completedStages;
  final String? error;
  final double? elapsedSeconds;

  const JobStatusModel({
    required this.jobId,
    required this.projectId,
    required this.status,
    required this.stage,
    this.progress,
    this.completedFrames,
    this.totalFrames,
    required this.message,
    this.warnings = const [],
    this.completedStages = const [],
    this.error,
    this.elapsedSeconds,
  });

  bool get isTerminal => status == 'completed' || status == 'failed' || status == 'cancelled';

  factory JobStatusModel.fromJson(Map<String, dynamic> json) => JobStatusModel(
        jobId: json['job_id'] as String,
        projectId: json['project_id'] as String,
        status: json['status'] as String,
        stage: json['stage'] as String,
        progress: (json['progress'] as num?)?.toDouble(),
        completedFrames: (json['completed_frames'] as num?)?.toInt(),
        totalFrames: (json['total_frames'] as num?)?.toInt(),
        message: (json['message'] as String?) ?? '',
        warnings: (json['warnings'] as List<dynamic>? ?? []).map((e) => e.toString()).toList(),
        completedStages:
            (json['completed_stages'] as List<dynamic>? ?? []).map((e) => e.toString()).toList(),
        error: json['error'] as String?,
        elapsedSeconds: (json['elapsed_seconds'] as num?)?.toDouble(),
      );
}

class ArtifactModel {
  final String artifactId;
  final String kind;
  final String filename;
  final String mimeType;
  final int sizeBytes;
  final String url;

  const ArtifactModel({
    required this.artifactId,
    required this.kind,
    required this.filename,
    required this.mimeType,
    required this.sizeBytes,
    required this.url,
  });

  factory ArtifactModel.fromJson(Map<String, dynamic> json) => ArtifactModel(
        artifactId: json['artifact_id'] as String,
        kind: json['kind'] as String,
        filename: json['filename'] as String,
        mimeType: json['mime_type'] as String,
        sizeBytes: (json['size_bytes'] as num?)?.toInt() ?? 0,
        url: json['url'] as String,
      );
}
