import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../../core/constants/app_constants.dart';
import '../../core/theme/cosmo_theme.dart';
import '../../models/cosmo_models.dart';
import '../../providers/app_providers.dart';

class ProcessingScreen extends ConsumerStatefulWidget {
  final String projectId;
  final String jobId;

  const ProcessingScreen({
    super.key,
    required this.projectId,
    required this.jobId,
  });

  @override
  ConsumerState<ProcessingScreen> createState() => _ProcessingScreenState();
}

class _ProcessingScreenState extends ConsumerState<ProcessingScreen> {
  Timer? _pollTimer;
  Timer? _clockTimer;
  JobStatusModel? _job;
  String? _error;
  int _localElapsed = 0;

  @override
  void initState() {
    super.initState();
    _fetchStatus();
    _pollTimer = Timer.periodic(const Duration(seconds: 2), (_) => _fetchStatus());
    _clockTimer = Timer.periodic(const Duration(seconds: 1), (_) {
      if (mounted && (_job == null || !_job!.isTerminal)) {
        setState(() => _localElapsed += 1);
      }
    });
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    _clockTimer?.cancel();
    super.dispose();
  }

  Future<void> _fetchStatus() async {
    try {
      final job = await ref.read(apiServiceProvider).getJobStatus(widget.jobId);
      if (!mounted) return;
      setState(() {
        _job = job;
        _error = null;
      });
      if (job.isTerminal) {
        _pollTimer?.cancel();
        ref.read(projectsProvider.notifier).refresh();
        if (job.status == 'completed' && mounted) {
          context.go('/results/${widget.projectId}');
        }
      }
    } catch (e) {
      if (mounted) setState(() => _error = 'Polling error: $e');
    }
  }

  Future<void> _cancelJob() async {
    try {
      final job = await ref.read(apiServiceProvider).cancelJob(widget.jobId);
      if (mounted) setState(() => _job = job);
      ref.read(projectsProvider.notifier).refresh();
    } catch (e) {
      if (mounted) setState(() => _error = 'Cancel failed: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    final job = _job;
    final elapsed = job?.elapsedSeconds?.round() ?? _localElapsed;
    final completedSet = (job?.completedStages ?? []).toSet();

    return Scaffold(
      appBar: AppBar(
        leading: IconButton(
          icon: const Icon(Icons.arrow_back),
          onPressed: () => context.canPop() ? context.pop() : context.go('/'),
        ),
        title: const Text('Processing Progress'),
        actions: [
          IconButton(
            icon: const Icon(Icons.home_outlined),
            tooltip: 'Home',
            onPressed: () => context.go('/'),
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Text(
                        job?.status.toUpperCase() ?? 'LOADING',
                        style: const TextStyle(
                          fontWeight: FontWeight.w700,
                          color: CosmoColors.cyanAccent,
                        ),
                      ),
                      Text(
                        'Elapsed: ${elapsed}s',
                        style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  // Never fabricate a fake percentage when progress is unknown
                  if (job != null && job.progress != null)
                    LinearProgressIndicator(value: job.progress!.clamp(0.0, 1.0))
                  else if (job == null || !job.isTerminal)
                    const LinearProgressIndicator(),
                  const SizedBox(height: 10),
                  Text(
                    job?.message ?? 'Connecting to persistent backend worker...',
                    style: const TextStyle(fontSize: 14),
                  ),
                  if (job?.totalFrames != null) ...[
                    const SizedBox(height: 6),
                    Text(
                      'Frames: ${job?.completedFrames ?? 0} / ${job?.totalFrames}',
                      style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                    ),
                  ],
                  if (job?.error != null) ...[
                    const SizedBox(height: 8),
                    Text(job!.error!, style: const TextStyle(color: CosmoColors.danger, fontSize: 12)),
                  ],
                  if (_error != null) ...[
                    const SizedBox(height: 8),
                    Text(_error!, style: const TextStyle(color: CosmoColors.warning, fontSize: 12)),
                  ],
                ],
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
                  const Text('Pipeline Stages', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                  const SizedBox(height: 10),
                  ...AppConstants.pipelineStages.map((stage) {
                    final isCurrent = job?.stage == stage.key;
                    final isDone = completedSet.contains(stage.key) || job?.status == 'completed';
                    IconData icon = Icons.radio_button_unchecked;
                    Color color = CosmoColors.textSecondary;
                    if (isDone) {
                      icon = Icons.check_circle_outline;
                      color = CosmoColors.success;
                    } else if (isCurrent) {
                      icon = Icons.autorenew;
                      color = CosmoColors.cyanAccent;
                    }
                    return Padding(
                      padding: const EdgeInsets.symmetric(vertical: 6),
                      child: Row(
                        children: [
                          Icon(icon, size: 18, color: color),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              stage.value,
                              style: TextStyle(
                                fontSize: 13,
                                fontWeight: isCurrent ? FontWeight.w600 : FontWeight.w400,
                                color: isCurrent || isDone ? CosmoColors.textPrimary : CosmoColors.textSecondary,
                              ),
                            ),
                          ),
                        ],
                      ),
                    );
                  }),
                ],
              ),
            ),
          ),
          const SizedBox(height: 18),
          const Text(
            'You can leave this screen and return from Project History anytime while the backend worker continues.',
            style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
          ),
          const SizedBox(height: 14),
          if (job == null || !job.isTerminal)
            OutlinedButton.icon(
              onPressed: _cancelJob,
              icon: const Icon(Icons.stop_circle_outlined, color: CosmoColors.danger),
              label: const Text('Cancel Processing', style: TextStyle(color: CosmoColors.danger)),
            )
          else if (job.status == 'completed')
            ElevatedButton(
              onPressed: () => context.go('/results/${widget.projectId}'),
              child: const Text('View Results'),
            ),
        ],
      ),
    );
  }
}
