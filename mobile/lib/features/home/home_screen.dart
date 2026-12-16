import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../../core/theme/cosmo_theme.dart';
import '../../providers/app_providers.dart';

class HomeScreen extends ConsumerWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final projectsAsync = ref.watch(projectsProvider);
    final backendUrl = ref.watch(appSettingsProvider).backendUrl;

    return Scaffold(
      body: SafeArea(
        child: RefreshIndicator(
          onRefresh: () => ref.read(projectsProvider.notifier).refresh(),
          child: ListView(
            padding: const EdgeInsets.all(20),
            children: [
              Row(
                children: [
                  Container(
                    width: 44,
                    height: 44,
                    decoration: BoxDecoration(
                      color: CosmoColors.primaryPurple.withValues(alpha: 0.2),
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(color: CosmoColors.primaryPurple),
                    ),
                    child: const Icon(Icons.auto_awesome, color: CosmoColors.lightPurple),
                  ),
                  const SizedBox(width: 12),
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'CosmoLens',
                          style: TextStyle(fontSize: 22, fontWeight: FontWeight.w700),
                        ),
                        Text(
                          'Refine the Signal. Reveal the Cosmos.',
                          style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 20),
              ElevatedButton.icon(
                onPressed: () => context.push('/upload?mode=single'),
                icon: const Icon(Icons.rocket_launch_outlined),
                label: const Text('New Processing'),
                style: ElevatedButton.styleFrom(
                  minimumSize: const Size.fromHeight(52),
                ),
              ),
              const SizedBox(height: 16),
              Row(
                children: [
                  Expanded(
                    child: _UploadModeCard(
                      icon: Icons.image_outlined,
                      title: 'Single Image',
                      subtitle: 'FITS, JPEG, or PNG',
                      onTap: () => context.push('/upload?mode=single'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: _UploadModeCard(
                      icon: Icons.folder_copy_outlined,
                      title: 'Entire Folder',
                      subtitle: 'Multiple exposures',
                      onTap: () => context.push('/upload?mode=folder'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 16),
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: CosmoColors.surface,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: CosmoColors.border),
                ),
                child: const Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.verified_outlined, color: CosmoColors.cyanAccent, size: 20),
                    SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Enhance, Not Invent: CosmoLens calibrates, stacks, and reduces noise while preserving genuine astronomical structures.',
                        style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary, height: 1.4),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    'Recent Projects',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                  ),
                  TextButton(
                    onPressed: () => context.go('/projects'),
                    child: const Text('View all'),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              projectsAsync.when(
                data: (projects) {
                  if (projects.isEmpty) {
                    return Card(
                      child: Padding(
                        padding: const EdgeInsets.all(20),
                        child: Column(
                          children: const [
                            Icon(Icons.nights_stay_outlined, size: 36, color: CosmoColors.lightPurple),
                            SizedBox(height: 8),
                            Text('No processed projects yet',
                                style: TextStyle(fontWeight: FontWeight.w600)),
                            SizedBox(height: 4),
                            Text(
                              'Upload a single exposure or an astrophotography folder to begin.',
                              textAlign: TextAlign.center,
                              style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                            ),
                          ],
                        ),
                      ),
                    );
                  }
                  final recent = projects.take(4).toList();
                  return Column(
                    children: recent
                        .map(
                          (p) => Padding(
                            padding: const EdgeInsets.only(bottom: 10),
                            child: Card(
                              child: ListTile(
                                title: Text(p.name, style: const TextStyle(fontWeight: FontWeight.w600)),
                                subtitle: Text(
                                  '${p.fileCount} file(s) • ${p.identifiedTarget ?? p.targetHint ?? "Target pending"}',
                                  style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                                ),
                                trailing: _StatusPill(status: p.status),
                                onTap: () {
                                  if (p.status == 'completed') {
                                    context.push('/results/${p.projectId}');
                                  } else if (p.latestJobId != null &&
                                      (p.status == 'queued' || p.status == 'processing')) {
                                    context.push('/processing/${p.projectId}/${p.latestJobId}');
                                  } else {
                                    context.push('/analysis/${p.projectId}');
                                  }
                                },
                              ),
                            ),
                          ),
                        )
                        .toList(),
                  );
                },
                loading: () => const Center(child: Padding(padding: EdgeInsets.all(20), child: CircularProgressIndicator())),
                error: (err, _) => Card(
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Text(
                      'Backend unreachable ($backendUrl). Check Settings or start the FastAPI server.',
                      style: const TextStyle(fontSize: 12, color: CosmoColors.warning),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _UploadModeCard extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback onTap;

  const _UploadModeCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      borderRadius: BorderRadius.circular(16),
      onTap: onTap,
      child: Card(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Icon(icon, color: CosmoColors.cyanAccent, size: 28),
              const SizedBox(height: 12),
              Text(title, style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
              const SizedBox(height: 4),
              Text(subtitle, style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary)),
            ],
          ),
        ),
      ),
    );
  }
}

class _StatusPill extends StatelessWidget {
  final String status;
  const _StatusPill({required this.status});

  @override
  Widget build(BuildContext context) {
    Color color = CosmoColors.textSecondary;
    if (status == 'completed') color = CosmoColors.success;
    if (status == 'processing' || status == 'queued') color = CosmoColors.cyanAccent;
    if (status == 'failed') color = CosmoColors.danger;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.15),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color.withValues(alpha: 0.5)),
      ),
      child: Text(
        status,
        style: TextStyle(fontSize: 11, color: color, fontWeight: FontWeight.w600),
      ),
    );
  }
}
