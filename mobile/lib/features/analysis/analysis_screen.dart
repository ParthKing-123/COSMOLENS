import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../../core/theme/cosmo_theme.dart';
import '../../providers/app_providers.dart';

class AnalysisScreen extends ConsumerStatefulWidget {
  final String projectId;
  final Map<String, dynamic>? initialOptions;

  const AnalysisScreen({
    super.key,
    required this.projectId,
    this.initialOptions,
  });

  @override
  ConsumerState<AnalysisScreen> createState() => _AnalysisScreenState();
}

class _AnalysisScreenState extends ConsumerState<AnalysisScreen> {
  Map<String, dynamic>? _analysis;
  bool _loading = true;
  bool _starting = false;
  String? _selectedGroupId;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadAnalysis();
  }

  Future<void> _loadAnalysis() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final api = ref.read(apiServiceProvider);
      final data = await api.getAnalysis(widget.projectId);
      setState(() {
        _analysis = data;
        _selectedGroupId = data['selected_group_id'] as String?;
        _loading = false;
      });
    } catch (e) {
      setState(() {
        _error = 'Failed to load analysis: $e';
        _loading = false;
      });
    }
  }

  Future<void> _changeFileRole(String fileId, String newRole) async {
    final api = ref.read(apiServiceProvider);
    await api.updateFileRole(widget.projectId, fileId, newRole);
    await api.analyzeProject(widget.projectId, selectedGroupId: _selectedGroupId);
    await _loadAnalysis();
  }

  Future<void> _startProcessing() async {
    setState(() => _starting = true);
    try {
      final api = ref.read(apiServiceProvider);
      final settings = ref.read(appSettingsProvider);
      final opts = widget.initialOptions ?? {};

      final job = await api.startProcessing(
        widget.projectId,
        processingPreference: (opts['preference'] as String?) ?? settings.defaultMode,
        denoisingModel: (opts['denoising_model'] as String?) ?? 'auto',
        plateSolvingEnabled: (opts['plate_solving'] as bool?) ?? true,
        plateSolvingConsent: settings.plateSolvingConsent,
        preserveLinearFits: (opts['preserve_linear_fits'] as bool?) ?? true,
        selectedGroupId: _selectedGroupId,
        denoisingStrength: opts['denoising_strength'] as double?,
        backgroundStrength: opts['background_strength'] as double?,
      );
      ref.read(projectsProvider.notifier).refresh();
      if (mounted) {
        context.go('/processing/${widget.projectId}/${job.jobId}');
      }
    } catch (e) {
      setState(() {
        _error = 'Failed to start processing: $e';
        _starting = false;
      });
    }
  }

  String _readinessLabel(String raw) {
    switch (raw) {
      case 'ready_for_full_calibration':
        return 'Ready for full calibration';
      case 'partial_calibration_available':
        return 'Partial calibration available';
      case 'image_restoration_only':
        return 'Image restoration only';
      default:
        return 'Additional information required';
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        leading: IconButton(
          icon: const Icon(Icons.arrow_back),
          onPressed: () => context.canPop() ? context.pop() : context.go('/'),
        ),
        title: const Text('Dataset Analysis'),
        actions: [
          IconButton(
            icon: const Icon(Icons.home_outlined),
            tooltip: 'Home',
            onPressed: () => context.go('/'),
          ),
        ],
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : _error != null
              ? Center(child: Text(_error!, style: const TextStyle(color: CosmoColors.danger)))
              : _buildBody(),
    );
  }

  Widget _buildBody() {
    final a = _analysis!;
    final inv = Map<String, dynamic>.from(a['file_inventory'] as Map);
    final warnings = (a['compatibility_warnings'] as List<dynamic>? ?? []).cast<String>();
    final previews = (a['preview_artifact_ids'] as List<dynamic>? ?? []).cast<String>();
    final groups = (a['camera_and_acquisition_groups'] as List<dynamic>? ?? []);
    final files = (a['file_classification'] as List<dynamic>? ?? []);
    final readiness = (a['readiness'] as String?) ?? 'image_restoration_only';
    final api = ref.read(apiServiceProvider);

    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        if (previews.isNotEmpty)
          ClipRRect(
            borderRadius: BorderRadius.circular(16),
            child: Container(
              height: 190,
              color: CosmoColors.surface,
              child: Image.network(
                api.artifactUrl('/api/v1/artifacts/${previews.first}'),
                fit: BoxFit.contain,
                errorBuilder: (_, _, _) => const Center(child: Icon(Icons.broken_image_outlined)),
              ),
            ),
          ),
        const SizedBox(height: 16),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(_readinessLabel(readiness),
                    style: const TextStyle(
                        fontSize: 16, fontWeight: FontWeight.w700, color: CosmoColors.cyanAccent)),
                const SizedBox(height: 10),
                _SummaryRow('Input format', '${a['detected_input_format']}'.toUpperCase()),
                _SummaryRow('Light frames', '${inv['light_frame_count']}'),
                _SummaryRow('Calibration files', '${inv['calibration_frame_count']}'),
                _SummaryRow('Resolution', '${a['image_resolution'] ?? "Unavailable"}'),
                _SummaryRow('Detected camera', '${a['detected_camera'] ?? "Not recorded"}'),
                _SummaryRow('Estimated target', '${a['estimated_target_name'] ?? "Unknown"}'),
                _SummaryRow('Selected route', '${a['selected_processing_route']}'),
              ],
            ),
          ),
        ),
        if (groups.length > 1) ...[
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Select Target Group', style: TextStyle(fontWeight: FontWeight.w600)),
                  const SizedBox(height: 8),
                  DropdownButtonFormField<String>(
                    initialValue: _selectedGroupId,
                    items: groups.map((g) {
                      final gm = Map<String, dynamic>.from(g as Map);
                      final gid = gm['group_id'] as String;
                      final cnt = (gm['frame_ids'] as List).length;
                      return DropdownMenuItem(
                        value: gid,
                        child: Text('$gid ($cnt frames • ${gm['instrument'] ?? gm['source_format']})'),
                      );
                    }).toList(),
                    onChanged: (gid) async {
                      if (gid == null) return;
                      await api.analyzeProject(widget.projectId, selectedGroupId: gid);
                      await _loadAnalysis();
                    },
                  ),
                ],
              ),
            ),
          ),
        ],
        if (warnings.isNotEmpty) ...[
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Important Warnings',
                      style: TextStyle(fontWeight: FontWeight.w600, color: CosmoColors.warning)),
                  const SizedBox(height: 6),
                  ...warnings.map(
                    (w) => Padding(
                      padding: const EdgeInsets.only(bottom: 4),
                      child: Text('• $w', style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary)),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
        const SizedBox(height: 14),
        Card(
          child: ExpansionTile(
            title: Text('Inspect / Correct Classified Files (${files.length})'),
            children: files.take(50).map((raw) {
              final f = Map<String, dynamic>.from(raw as Map);
              return ListTile(
                dense: true,
                title: Text(f['relative_path'] as String, overflow: TextOverflow.ellipsis),
                subtitle: Text('Role: ${f['role']} (conf: ${f['confidence']})'),
                trailing: DropdownButton<String>(
                  value: const {
                    'raw_light',
                    'master_dark',
                    'master_flat',
                    'master_bias',
                    'raw_dark',
                    'raw_flat',
                    'raw_bias',
                  }.contains(f['role'])
                      ? f['role'] as String
                      : null,
                  hint: const Text('Override', style: TextStyle(fontSize: 11)),
                  items: const [
                    DropdownMenuItem(value: 'raw_light', child: Text('Light')),
                    DropdownMenuItem(value: 'master_dark', child: Text('Master Dark')),
                    DropdownMenuItem(value: 'master_flat', child: Text('Master Flat')),
                    DropdownMenuItem(value: 'master_bias', child: Text('Master Bias')),
                    DropdownMenuItem(value: 'raw_dark', child: Text('Raw Dark')),
                    DropdownMenuItem(value: 'raw_flat', child: Text('Raw Flat')),
                    DropdownMenuItem(value: 'raw_bias', child: Text('Raw Bias')),
                  ],
                  onChanged: (r) {
                    if (r != null) _changeFileRole(f['file_id'] as String, r);
                  },
                ),
              );
            }).toList(),
          ),
        ),
        const SizedBox(height: 20),
        ElevatedButton(
          onPressed: _starting ? null : _startProcessing,
          child: Text(_starting ? 'Starting Worker...' : 'Start Processing'),
        ),
      ],
    );
  }
}

class _SummaryRow extends StatelessWidget {
  final String label;
  final String value;
  const _SummaryRow(this.label, this.value);

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(fontSize: 13, color: CosmoColors.textSecondary)),
          Flexible(
            child: Text(value,
                textAlign: TextAlign.end,
                style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w500)),
          ),
        ],
      ),
    );
  }
}
