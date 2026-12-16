import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../../core/constants/app_constants.dart';
import '../../core/theme/cosmo_theme.dart';
import '../../models/cosmo_models.dart';
import '../../providers/app_providers.dart';
import '../../widgets/before_after_slider.dart';

class ResultsScreen extends ConsumerStatefulWidget {
  final String projectId;
  const ResultsScreen({super.key, required this.projectId});

  @override
  ConsumerState<ResultsScreen> createState() => _ResultsScreenState();
}

class _ResultsScreenState extends ConsumerState<ResultsScreen> {
  Map<String, dynamic>? _results;
  Map<String, dynamic>? _report;
  bool _loading = true;
  String? _error;
  bool _comparePreAiStack = false;
  bool _downloading = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final api = ref.read(apiServiceProvider);
      final res = await api.getResults(widget.projectId);
      Map<String, dynamic>? rep;
      try {
        rep = await api.getReport(widget.projectId);
      } catch (_) {}
      if (!mounted) return;
      setState(() {
        _results = res;
        _report = rep;
        final comps = Map<String, dynamic>.from(res['comparisons'] as Map? ?? {});
        _comparePreAiStack = comps['pre_ai_stack_preview'] != null;
        _loading = false;
      });
    } catch (e) {
      if (mounted) {
        setState(() {
          _error = 'Failed to load results: $e';
          _loading = false;
        });
      }
    }
  }

  Future<void> _downloadOrShare(ArtifactModel art, {required bool share}) async {
    setState(() => _downloading = true);
    try {
      final file = await ref.read(downloadServiceProvider).downloadArtifact(art.url, art.filename);
      if (share) {
        const channel = MethodChannel('com.cosmolens.cosmolens_mobile/saf');
        try {
          await channel.invokeMethod('shareFile', {
            'path': file.path,
            'mimeType': art.mimeType,
          });
        } on MissingPluginException {
          if (mounted) {
            ScaffoldMessenger.of(context).showSnackBar(
              SnackBar(content: Text('Export ready to share at ${file.path}')),
            );
          }
        }
      } else if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Saved to ${file.path}')),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Export error: $e')),
        );
      }
    } finally {
      if (mounted) setState(() => _downloading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        leading: IconButton(
          icon: const Icon(Icons.arrow_back),
          tooltip: 'Back to Home',
          onPressed: () {
            if (context.canPop()) {
              context.pop();
            } else {
              context.go('/');
            }
          },
        ),
        title: const Text('CosmoLens Results'),
        actions: [
          TextButton.icon(
            onPressed: () => context.go('/upload?mode=single'),
            icon: const Icon(Icons.add_photo_alternate_outlined, size: 18),
            label: const Text('New'),
          ),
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
    final res = _results!;
    final api = ref.read(apiServiceProvider);
    final comps = Map<String, dynamic>.from(res['comparisons'] as Map? ?? {});
    final orig = comps['original_preview'] as Map<String, dynamic>?;
    final preAi = comps['pre_ai_stack_preview'] as Map<String, dynamic>?;
    final fin = comps['final_preview'] as Map<String, dynamic>?;

    final artifacts = (res['artifacts'] as List<dynamic>? ?? [])
        .map((e) => ArtifactModel.fromJson(Map<String, dynamic>.from(e as Map)))
        .toList();

    final beforeEntry = (_comparePreAiStack && preAi != null) ? preAi : orig;
    final beforeLabel = (_comparePreAiStack && preAi != null) ? 'Pre-AI Stack' : 'Original';

    final rep = _report;
    final idObj = rep != null ? Map<String, dynamic>.from(rep['identified_objects'] as Map? ?? {}) : {};
    final metrics = rep != null && rep['before_after_metrics'] is Map
        ? Map<String, dynamic>.from(rep['before_after_metrics'] as Map)
        : null;
    final validation = rep != null ? Map<String, dynamic>.from(rep['validation_outcome'] as Map? ?? {}) : {};
    final warnings = (rep?['warnings'] as List<dynamic>? ?? []).cast<String>();
    final skipped = (rep?['skipped_operations'] as List<dynamic>? ?? []).cast<String>();

    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        if (fin != null) ...[
          Container(
            height: 300,
            decoration: BoxDecoration(
              color: Colors.black,
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: CosmoColors.border),
            ),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(16),
              child: InteractiveViewer(
                minScale: 1.0,
                maxScale: 6.0,
                child: beforeEntry != null
                    ? BeforeAfterSlider(
                        beforeImage: NetworkImage(api.artifactUrl(beforeEntry['url'] as String)),
                        afterImage: NetworkImage(api.artifactUrl(fin['url'] as String)),
                        beforeLabel: beforeLabel,
                        afterLabel: 'Final',
                      )
                    : Image.network(
                        api.artifactUrl(fin['url'] as String),
                        fit: BoxFit.contain,
                      ),
              ),
            ),
          ),
          const SizedBox(height: 10),
          if (orig != null && preAi != null)
            SegmentedButton<bool>(
              segments: const [
                ButtonSegment(value: false, label: Text('Original vs Final')),
                ButtonSegment(value: true, label: Text('Pre-AI Stack vs AI')),
              ],
              selected: {_comparePreAiStack},
              onSelectionChanged: (s) => setState(() => _comparePreAiStack = s.first),
            ),
        ],

        const SizedBox(height: 16),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  idObj['primary_target'] != null
                      ? '${idObj['primary_target']} (${idObj['primary_type'] ?? 'Celestial Object'})'
                      : (res['identified_target'] as String? ?? 'Target Unverified'),
                  style: const TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
                ),
                if (rep != null) ...[
                  const SizedBox(height: 8),
                  Text(
                    (rep['beginner_summary'] as String?) ?? '',
                    style: const TextStyle(fontSize: 13, color: CosmoColors.textSecondary, height: 1.4),
                  ),
                ],
              ],
            ),
          ),
        ),

        if (metrics != null) ...[
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text('Scientific Quality Gate',
                          style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                      Text(
                        validation['rolled_back'] == true
                            ? 'Rolled Back'
                            : (validation['accepted'] == true ? 'Passed' : 'Checked'),
                        style: TextStyle(
                          fontWeight: FontWeight.w700,
                          color: validation['rolled_back'] == true
                              ? CosmoColors.warning
                              : CosmoColors.success,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  _MetricRow('Background RMS change',
                      '${metrics['background_rms_change_pct'] ?? "unavailable"}%'),
                  _MetricRow('SNR (before -> after)',
                      '${metrics['snr_before'] ?? "-"} -> ${metrics['snr_after'] ?? "-"}'),
                  if (metrics['photometry'] is Map) ...[
                    _MetricRow(
                      'Matched stars',
                      '${metrics['photometry']['matched_stars']} / ${metrics['photometry']['stars_original']}',
                    ),
                    _MetricRow(
                      'Median centroid shift',
                      '${metrics['photometry']['median_centroid_shift_px'] ?? "unavailable"} px',
                    ),
                    _MetricRow(
                      'Median flux deviation',
                      '${metrics['photometry']['median_flux_deviation_pct'] ?? "unavailable"}%',
                    ),
                  ],
                ],
              ),
            ),
          ),
        ],

        if (warnings.isNotEmpty || skipped.isNotEmpty) ...[
          const SizedBox(height: 14),
          Card(
            child: ExpansionTile(
              title: const Text('Warnings & Skipped Operations'),
              childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
              children: [
                ...warnings.map((w) => Align(
                      alignment: Alignment.centerLeft,
                      child: Padding(
                        padding: const EdgeInsets.only(bottom: 4),
                        child: Text('• $w',
                            style: const TextStyle(fontSize: 12, color: CosmoColors.warning)),
                      ),
                    )),
                if (skipped.isNotEmpty)
                  Align(
                    alignment: Alignment.centerLeft,
                    child: Text('Skipped: ${skipped.join(", ")}',
                        style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary)),
                  ),
              ],
            ),
          ),
        ],

        const SizedBox(height: 14),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Download & Share Exports',
                    style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                const SizedBox(height: 10),
                ...artifacts
                    .where((a) => const {
                          'final_png',
                          'final_jpeg',
                          'final_tiff',
                          'restored_linear_fits',
                          'pre_ai_stack_fits',
                          'report_json',
                        }.contains(a.kind))
                    .map(
                      (art) => ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: Text(art.filename),
                        subtitle: Text('${art.kind} • ${formatBytes(art.sizeBytes)}'),
                        trailing: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            IconButton(
                              icon: const Icon(Icons.download_outlined),
                              onPressed: _downloading ? null : () => _downloadOrShare(art, share: false),
                            ),
                            IconButton(
                              icon: const Icon(Icons.share_outlined),
                              onPressed: _downloading ? null : () => _downloadOrShare(art, share: true),
                            ),
                          ],
                        ),
                      ),
                    ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _MetricRow extends StatelessWidget {
  final String label;
  final String value;
  const _MetricRow(this.label, this.value);

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary)),
          Text(value, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
        ],
      ),
    );
  }
}
